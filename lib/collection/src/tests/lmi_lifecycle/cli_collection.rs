//! Stage C: Jakubík's CLI at collection level (research/dli/cli; `collection_manager::cli_maintenance`).
//!
//! Through an ordinary `Collection` (client updates, WAL, collection search), with 2 local shards:
//! * the shard's appendable segment is an LMI shell; the first maintenance step builds the CLI over the points
//!   already written, later steps maintain it;
//! * at an exhaustive budget the CLI's answer equals Qdrant's exact search, after inserts and after deletes;
//! * a small budget scores fewer vectors than the collection holds, and the work is reported
//!   (`HwMetric::DliScored`, summed over shards);
//! * close and reopen restore the CLI from its persisted state: identical answers and work;
//! * the automatic cadence (`maintain_every_points`) runs maintenance without an explicit step;
//! * an unsupported configuration is refused at activation.

use std::collections::HashSet;

use common::ambient::hw::HwMetric;
use common::ambient::{AmbientContext, AmbientFutureExt};
use rand::{RngExt, SeedableRng};
use segment::index::lmi_index::cli::DriftSignal;
use segment::index::lmi_index::cli_core::{CliParams, RoutingKind};

use super::*;
use crate::config::CliExperimentalConfig;
use crate::operations::point_ops::WriteOrdering;
use crate::operations::types::Datatype;

const DIM: usize = 32;
const TOP: usize = 10;

fn cli_params() -> CliParams {
    let mut params = CliParams::thesis(64, RoutingKind::Centroid, DriftSignal::Entropy);
    params.hidden = 16;
    params.build_epochs = 2;
    params.finetune_epochs = 1;
    params.threads = 2;
    params
}

fn config(shards: u32, every: Option<usize>, threads: Option<usize>) -> CollectionConfigInternal {
    let vectors = VectorParamsBuilder::new(DIM as u64, Distance::Cosine)
        .with_on_disk(true)
        .with_datatype(Datatype::Float16)
        .build();
    let mut optimizer_config = OptimizersConfig::fixture();
    optimizer_config.default_segment_number = 1;
    optimizer_config.indexing_threshold = None;
    optimizer_config.max_optimization_threads = threads;
    CollectionConfigInternal {
        params: CollectionParams {
            vectors: VectorsConfig::Single(vectors),
            shard_number: NonZeroU32::new(shards).unwrap(),
            ..CollectionParams::empty()
        },
        hnsw_config: Default::default(),
        optimizer_config,
        wal_config: Default::default(),
        quantization_config: None,
        strict_mode_config: None,
        uuid: None,
        metadata: None,
        created_at: None,
        dli_experimental: None,
        cli_experimental: Some(CliExperimentalConfig { params: cli_params(), maintain_every_points: every }),
    }
}

async fn create(root: &Path, config: &CollectionConfigInternal) -> crate::operations::types::CollectionResult<Collection> {
    let shards = config.params.shard_number.get();
    std::fs::create_dir_all(root.join("storage")).unwrap();
    std::fs::create_dir_all(root.join("snapshots")).unwrap();
    let collection = Collection::new(
        "cli".to_owned(),
        1,
        &root.join("storage"),
        &root.join("snapshots"),
        config,
        Arc::new(SharedStorageConfig::default()),
        CollectionShardDistribution { shards: (0..shards).map(|s| (s, HashSet::from([1]))).collect() },
        None,
        ChannelService::default(),
        dummy_on_replica_failure(),
        dummy_request_shard_transfer(),
        dummy_abort_shard_transfer(),
        None,
        None,
        ResourceBudget::default(),
        None,
    )
    .await?;
    for s in 0..shards {
        collection.set_shard_replica_state(s, 1, ReplicaState::Active, None).await?;
    }
    Ok(collection)
}

async fn reopen(root: &Path) -> Collection {
    Collection::load(
        "cli".to_owned(),
        1,
        &root.join("storage"),
        &root.join("snapshots"),
        Arc::new(SharedStorageConfig::default()),
        ChannelService::default(),
        dummy_on_replica_failure(),
        dummy_request_shard_transfer(),
        dummy_abort_shard_transfer(),
        None,
        None,
        ResourceBudget::default(),
        None,
    )
    .await
}

fn rows(n: usize, seed: u64) -> Vec<Vec<f32>> {
    // Clustered data, so buckets differ in size and maintenance has something to do.
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let centres: Vec<Vec<f32>> = (0..8).map(|_| (0..DIM).map(|_| rng.random_range(-1.0..1.0)).collect()).collect();
    (0..n)
        .map(|i| centres[i % 8].iter().map(|c| c + 0.3 * rng.random_range(-1.0f32..1.0)).collect())
        .collect()
}

async fn upsert(collection: &Collection, first_id: u64, vectors: &[Vec<f32>]) {
    let points = vectors
        .iter()
        .enumerate()
        .map(|(i, v)| PointStructPersisted {
            id: (first_id + i as u64).into(),
            vector: VectorStructPersisted::Single(v.clone()),
            payload: None,
        })
        .collect();
    collection
        .update_from_client_simple(
            CollectionUpdateOperations::PointOperation(PointOperations::UpsertPoints(
                PointInsertOperationsInternal::PointsList(points),
            )),
            true,
            None,
            WriteOrdering::default(),
        )
        .measured(AmbientContext::new())
        .await
        .unwrap();
}

async fn delete(collection: &Collection, ids: &[u64]) {
    collection
        .update_from_client_simple(
            CollectionUpdateOperations::PointOperation(PointOperations::DeletePoints {
                ids: ids.iter().map(|&i| i.into()).collect(),
            }),
            true,
            None,
            WriteOrdering::default(),
        )
        .measured(AmbientContext::new())
        .await
        .unwrap();
}

/// Ids of the top `TOP` and the request's work (`DliScored`), at a CLI budget or by exact search.
async fn search(collection: &Collection, query: &[f32], budget: Option<usize>) -> (Vec<u64>, usize) {
    let params = match budget {
        Some(b) => SearchParams { dli_budget: Some(b), ..Default::default() },
        None => SearchParams { exact: true, ..Default::default() },
    };
    let request = CoreSearchRequest {
        query: QueryEnum::Nearest(NamedQuery::default_dense(query.to_vec())),
        filter: None,
        params: Some(params),
        limit: TOP,
        offset: 0,
        with_payload: None,
        with_vector: None,
        score_threshold: None,
    };
    let ctx = AmbientContext::new();
    let hits = collection
        .search(request, None, None, &ShardSelectorInternal::All, None)
        .measured(ctx.clone())
        .await
        .unwrap();
    let ids = hits
        .iter()
        .map(|p| match p.id {
            segment::types::ExtendedPointId::NumId(n) => n,
            other => panic!("unexpected id {other:?}"),
        })
        .collect();
    (ids, ctx.hw_data()[HwMetric::DliScored])
}

async fn step_all(collection: &Collection) -> usize {
    let replicas: Vec<_> = collection.shards_holder().read().await.all_shards().cloned().collect();
    let mut steps = 0;
    for replica in &replicas {
        if replica.local_cli_step_for_test().await.expect("CLI shard").unwrap().is_some() {
            steps += 1;
        }
    }
    steps
}

async fn diagnostics(collection: &Collection) -> Vec<crate::collection_manager::cli_maintenance::CliDiagnostics> {
    let replicas: Vec<_> = collection.shards_holder().read().await.all_shards().cloned().collect();
    let mut out = Vec::new();
    for replica in &replicas {
        out.push(replica.local_cli_diagnostics_for_test().await.expect("CLI shard"));
    }
    out
}

async fn lifecycle_body() {
    let root = tempfile::tempdir().unwrap();
    let config = config(2, None, Some(0));
    let collection = create(root.path(), &config).await.unwrap();
    let data = rows(3_000, 7);
    let queries = rows(12, 99);

    // Before the first step the shells answer by exact search; then the CLI is built from the points written.
    upsert(&collection, 1, &data[..2_000]).await;
    assert!(diagnostics(&collection).await.iter().all(|d| !d.attached));
    assert_eq!(step_all(&collection).await, 2, "both shards build their CLI");
    let diag = diagnostics(&collection).await;
    assert!(diag.iter().all(|d| d.attached && d.buckets.unwrap() > 1 && d.steps == 1), "{diag:?}");

    // Exhaustive budget = exact search; a small budget scores fewer vectors than the collection holds.
    for q in &queries {
        let (exact, _) = search(&collection, q, None).await;
        let (full, full_work) = search(&collection, q, Some(1_000_000)).await;
        assert_eq!(full, exact, "exhaustive CLI search equals exact search");
        assert_eq!(full_work, 2_000, "exhaustive work scores every live point once");
        let (small, small_work) = search(&collection, q, Some(100)).await;
        assert_eq!(small.len(), TOP);
        assert!(small_work > 0 && small_work < 2_000, "small budget work {small_work}");
    }

    // More writes and deletes, then maintenance: still exact at the exhaustive budget, deleted points never returned.
    upsert(&collection, 2_001, &data[2_000..]).await;
    let deleted: Vec<u64> = (1..=300).collect();
    delete(&collection, &deleted).await;
    step_all(&collection).await;
    for q in &queries {
        let (exact, _) = search(&collection, q, None).await;
        let (full, full_work) = search(&collection, q, Some(1_000_000)).await;
        assert_eq!(full, exact);
        assert_eq!(full_work, 2_700);
        assert!(full.iter().all(|id| *id > 300), "a deleted point was returned");
    }

    // Close and reopen: the persisted CLI state answers identically, with identical work.
    let mut before = Vec::new();
    for q in &queries {
        for b in [100, 400, 1_000_000] {
            before.push(search(&collection, q, Some(b)).await);
        }
    }
    collection.stop_gracefully().await;
    let reopened = reopen(root.path()).await;
    assert!(diagnostics(&reopened).await.iter().all(|d| d.attached), "CLI state reloaded on every shard");
    let mut after = Vec::new();
    for q in &queries {
        for b in [100, 400, 1_000_000] {
            after.push(search(&reopened, q, Some(b)).await);
        }
    }
    assert_eq!(before, after, "reopened CLI answers and work identically");

    // Writes after the reopen go through the reloaded CLI.
    upsert(&reopened, 5_001, &rows(200, 11)).await;
    let (exact, _) = search(&reopened, &queries[0], None).await;
    let (full, full_work) = search(&reopened, &queries[0], Some(1_000_000)).await;
    assert_eq!(full, exact);
    assert_eq!(full_work, 2_900);
    reopened.stop_gracefully().await;
}

async fn automatic_cadence_body() {
    let root = tempfile::tempdir().unwrap();
    let collection = create(root.path(), &config(1, Some(500), Some(0))).await.unwrap();
    let data = rows(1_500, 3);
    for chunk in 0..3 {
        upsert(&collection, 1 + 500 * chunk as u64, &data[500 * chunk..500 * (chunk + 1)]).await;
    }
    let diag = diagnostics(&collection).await;
    assert!(diag[0].attached && diag[0].steps >= 2, "automatic maintenance ran: {diag:?}");
    let q = &rows(1, 5)[0];
    let (exact, _) = search(&collection, q, None).await;
    assert_eq!(search(&collection, q, Some(1_000_000)).await.0, exact);
    collection.stop_gracefully().await;
}

async fn unsupported_body() {
    let root = tempfile::tempdir().unwrap();
    // Generic optimizer workers would rebuild the CLI's segment: refused at activation.
    let error = create(root.path(), &config(1, None, Some(1))).await.err().expect("refused").to_string();
    assert!(error.contains("Experimental CLI requires"), "{error}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cli_collection_lifecycle_exact_reopen() {
    lifecycle_body().in_ambient(common::ambient::Handoff::Unmeasured(None)).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cli_collection_automatic_cadence() {
    automatic_cadence_body().in_ambient(common::ambient::Handoff::Unmeasured(None)).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cli_collection_rejects_generic_optimizers() {
    unsupported_body().in_ambient(common::ambient::Handoff::Unmeasured(None)).await;
}
