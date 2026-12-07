//! Integration item 1 and 2: snapshot / restore and the receiving side of a snapshot shard transfer, for a DLI
//! collection (DLI-best style configuration) and a CLI collection.
//!
//! For each engine, after the learned index is built and maintained:
//! * full collection snapshot -> restore into a new directory -> load: the learned path is active (no exact
//!   fallback), and every answer and every work count equals the source collection's at small, medium and
//!   exhaustive budgets;
//! * shard snapshot -> `restore_shard_snapshot` into an empty collection with the same configuration (the step a
//!   snapshot shard transfer performs on the receiving peer): the same equalities;
//! * after either restore, writes and maintenance continue, and the exhaustive budget equals exact search;
//! * a snapshot taken while writes arrive: afterwards the source keeps its learned-index invariants (segment
//!   membership / one CLI segment), acknowledged writes are all present, and the exhaustive answer is exact.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};

use common::ambient::hw::HwMetric;
use common::ambient::{AmbientContext, AmbientFutureExt};
use rand::{RngExt, SeedableRng};
use segment::index::lmi_index::cli::DriftSignal;
use segment::index::lmi_index::cli_core::{CliParams, RoutingKind};
use shard::snapshots::snapshot_manifest::RecoveryType;

use super::*;
use crate::config::{CliExperimentalConfig, DliExperimentalConfig};
use crate::operations::point_ops::WriteOrdering;
use crate::operations::types::Datatype;

const DIM: usize = 32;
const TOP: usize = 10;
const BUDGETS: [usize; 3] = [64, 400, 1_000_000];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Engine {
    Dli,
    Cli,
}

fn base_config(shards: u32) -> CollectionConfigInternal {
    let vectors = VectorParamsBuilder::new(DIM as u64, Distance::Cosine)
        .with_on_disk(true)
        .with_datatype(Datatype::Float16)
        .build();
    let mut optimizer_config = OptimizersConfig::fixture();
    optimizer_config.default_segment_number = 1;
    optimizer_config.indexing_threshold = None;
    optimizer_config.max_optimization_threads = Some(0);
    optimizer_config.max_segment_size = Some(1_000_000);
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
        cli_experimental: None,
    }
}

fn config(engine: Engine) -> CollectionConfigInternal {
    let mut config = base_config(1);
    match engine {
        Engine::Dli => {
            config.dli_experimental = Some(DliExperimentalConfig {
                materialize_topk: true,
                quantized_shortlist: None,
                routing_policy: Default::default(),
                maintenance_policy: Default::default(),
                level_model: Default::default(),
                greedy_rebuild: false,
                vacuum_dead_permille: 0,
                buffer_capacity: 300,
                arity: 2,
                candidate_budget: 256,
                model: LmiConfig {
                    n_buckets: 8,
                    sample_size: 128,
                    hidden_dim: 16,
                    epochs: 1,
                    batch_size: 32,
                    routing_batch_size: 32,
                    kmeans_iterations: 3,
                    nprobe: 8,
                    seed: 17,
                    reuse_router: None,
                },
            })
        }
        Engine::Cli => {
            let mut params = CliParams::thesis(64, RoutingKind::Centroid, DriftSignal::Entropy);
            params.hidden = 16;
            params.build_epochs = 2;
            params.finetune_epochs = 1;
            params.threads = 2;
            config.cli_experimental = Some(CliExperimentalConfig { params, maintain_every_points: None });
        }
    }
    config
}

fn new_collection_args(root: &Path) -> (PathBuf, PathBuf) {
    let storage = root.join("storage");
    let snapshots = root.join("snapshots");
    std::fs::create_dir_all(&storage).unwrap();
    std::fs::create_dir_all(&snapshots).unwrap();
    (storage, snapshots)
}

async fn create(root: &Path, config: &CollectionConfigInternal) -> Collection {
    let (storage, snapshots) = new_collection_args(root);
    let shards = config.params.shard_number.get();
    let collection = Collection::new(
        "learned".to_owned(),
        1,
        &storage,
        &snapshots,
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
    .await
    .unwrap();
    for s in 0..shards {
        collection.set_shard_replica_state(s, 1, ReplicaState::Active, None).await.unwrap();
    }
    collection
}

async fn load(storage: &Path, snapshots: &Path) -> Collection {
    let collection = Collection::load(
        "learned".to_owned(),
        1,
        storage,
        snapshots,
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
    .await;
    collection.set_shard_replica_state(0, 1, ReplicaState::Active, None).await.unwrap();
    collection
}

fn rows(n: usize, seed: u64) -> Vec<Vec<f32>> {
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

/// (ids with scores as bits, work): budget `None` = Qdrant's exact search.
async fn search(collection: &Collection, query: &[f32], budget: Option<usize>) -> (Vec<(u64, u32)>, usize) {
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
            segment::types::ExtendedPointId::NumId(n) => (n, p.score.to_bits()),
            other => panic!("unexpected id {other:?}"),
        })
        .collect();
    (ids, ctx.hw_data()[HwMetric::DliScored])
}

async fn replica(c: &Collection) -> Arc<crate::shards::replica_set::ShardReplicaSet> {
    c.shards_holder().read().await.get_shard(0).unwrap().clone()
}

async fn segment_count(c: &Collection) -> usize {
    replica(c).await.local_segments_for_test().await.unwrap().read().iter().count()
}

async fn point_count(c: &Collection) -> usize {
    replica(c).await.info(true).await.unwrap().points_count.unwrap_or(0)
}

/// DLI: wait until `target` publications. CLI: one explicit maintenance step.
async fn maintain(engine: Engine, c: &Collection, dli_target: usize) {
    let r = replica(c).await;
    match engine {
        Engine::Dli => {
            tokio::time::timeout(Duration::from_secs(60), async {
                loop {
                    if r.local_dli_counts_for_test().await.is_some_and(|(p, _, _)| p >= dli_target) {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            })
            .await
            .expect("DLI publication did not complete");
        }
        Engine::Cli => {
            assert!(r.local_cli_step_for_test().await.expect("CLI shard").unwrap().is_some());
        }
    }
}

/// True when the learned index is installed and answering (not an exact fallback).
async fn learned_active(engine: Engine, c: &Collection) -> bool {
    let r = replica(c).await;
    match engine {
        Engine::Dli => r.local_dli_runtime_ready_for_test().await,
        Engine::Cli => r.local_cli_diagnostics_for_test().await.is_some_and(|d| d.attached),
    }
}

/// DLI learned-query and fallback counters (CLI: zeros).
async fn dli_counts(engine: Engine, c: &Collection) -> (u64, u64) {
    match engine {
        Engine::Dli => {
            let (_, learned, fallbacks) = replica(c).await.local_dli_counts_for_test().await.unwrap();
            (learned, fallbacks)
        }
        Engine::Cli => (0, 0),
    }
}

async fn answers(c: &Collection, queries: &[Vec<f32>]) -> Vec<(Vec<(u64, u32)>, usize)> {
    let mut out = Vec::new();
    for q in queries {
        for b in BUDGETS {
            out.push(search(c, q, Some(b)).await);
        }
    }
    out
}

/// Build and maintain the learned index on 1,500 points with 150 deletes; returns the live count.
async fn populate(engine: Engine, c: &Collection) -> usize {
    let data = rows(1_500, 7);
    for (i, chunk) in data.chunks(300).enumerate() {
        upsert(c, 1 + 300 * i as u64, chunk).await;
        maintain(engine, c, i + 1).await;
    }
    delete(c, &(1..=150).collect::<Vec<_>>()).await;
    if engine == Engine::Cli {
        maintain(engine, c, 0).await;
    }
    1_350
}

/// After a restore: the copy keeps working (writes, maintenance) and stays exact at the exhaustive budget.
async fn continues(engine: Engine, c: &Collection, live: usize, queries: &[Vec<f32>]) {
    let published = match engine {
        Engine::Dli => replica(c).await.local_dli_counts_for_test().await.unwrap().0,
        Engine::Cli => 0,
    };
    upsert(c, 10_001, &rows(300, 23)).await;
    maintain(engine, c, published + 1).await;
    assert_eq!(point_count(c).await, live + 300);
    for q in queries {
        let (exact, _) = search(c, q, None).await;
        let (full, _) = search(c, q, Some(1_000_000)).await;
        assert_eq!(
            full.iter().map(|h| h.0).collect::<Vec<_>>(),
            exact.iter().map(|h| h.0).collect::<Vec<_>>(),
            "exhaustive budget equals exact search after restore and further maintenance"
        );
        assert!(full.iter().all(|h| h.0 > 150), "a deleted point was returned");
    }
}

async fn snapshot_restore_body(engine: Engine) {
    let root = tempfile::tempdir().unwrap();
    let config = config(engine);
    let source = create(&root.path().join("source"), &config).await;
    let live = populate(engine, &source).await;
    let queries = rows(12, 99);
    assert!(learned_active(engine, &source).await);
    let before = answers(&source, &queries).await;
    let (learned_before, fallbacks_before) = dli_counts(engine, &source).await;
    if engine == Engine::Dli {
        assert!(learned_before > 0, "source answers through learned levels");
    }
    let segments_before = segment_count(&source).await;
    eprintln!("{engine:?} source: live={live} segments={segments_before} learned={learned_before} fallbacks={fallbacks_before}");

    // (a) Full collection snapshot -> restore -> load.
    let temp = tempfile::tempdir().unwrap();
    let description = source.create_snapshot(temp.path(), 1).await.unwrap();
    let snapshot_path = root.path().join("source/snapshots").join(&description.name);
    let restored_root = root.path().join("restored");
    let (restored_storage, restored_snapshots) = new_collection_args(&restored_root);
    Collection::restore_snapshot(
        SnapshotData::new_packed_persistent(snapshot_path),
        &restored_storage,
        1,
        false,
    )
    .unwrap();
    let restored = load(&restored_storage, &restored_snapshots).await;
    assert_eq!(point_count(&restored).await, live);
    assert_eq!(segment_count(&restored).await, segments_before, "restored topology");
    assert!(learned_active(engine, &restored).await, "restored learned index is installed");
    let (learned0, fallbacks0) = dli_counts(engine, &restored).await;
    let after = answers(&restored, &queries).await;
    let (learned1, fallbacks1) = dli_counts(engine, &restored).await;
    eprintln!("{engine:?} restored: learned {learned0}->{learned1} fallbacks {fallbacks0}->{fallbacks1}");
    if engine == Engine::Dli {
        assert!(learned1 > learned0, "restored DLI answers through learned levels");
        assert_eq!(fallbacks1, fallbacks0, "restored DLI never falls back to exact search");
    }
    assert_eq!(before, after, "restored collection: identical answers, scores and work at every budget");
    continues(engine, &restored, live, &queries).await;
    restored.stop_gracefully().await;

    // (b) Shard snapshot -> restore into an empty collection with the same configuration (the receiving side of a
    // snapshot shard transfer).
    let temp = tempfile::tempdir().unwrap();
    let shard_snapshot = source.create_shard_snapshot(0, temp.path()).await.unwrap();
    let shard_snapshot_path = root.path().join("source/snapshots/learned/shards/0").join(&shard_snapshot.name);
    let shard_snapshot_path = if shard_snapshot_path.exists() {
        shard_snapshot_path
    } else {
        root.path().join("source/snapshots/shards/0").join(&shard_snapshot.name)
    };
    let target = create(&root.path().join("target"), &config).await;
    let restore_temp = tempfile::tempdir().unwrap();
    target
        .restore_shard_snapshot(
            0,
            SnapshotData::new_packed_persistent(shard_snapshot_path),
            RecoveryType::Full,
            1,
            false,
            restore_temp.path(),
            None,
            cancel::CancellationToken::new(),
        )
        .await
        .unwrap()
        .await
        .unwrap();
    target.set_shard_replica_state(0, 1, ReplicaState::Active, None).await.unwrap();
    assert_eq!(point_count(&target).await, live);
    assert!(learned_active(engine, &target).await, "shard-restored learned index is installed");
    let (learned0, fallbacks0) = dli_counts(engine, &target).await;
    let transferred = answers(&target, &queries).await;
    let (learned1, fallbacks1) = dli_counts(engine, &target).await;
    eprintln!("{engine:?} shard-restored: learned {learned0}->{learned1} fallbacks {fallbacks0}->{fallbacks1}");
    if engine == Engine::Dli {
        assert!(learned1 > learned0, "shard-restored DLI answers through learned levels");
        assert_eq!(fallbacks1, fallbacks0, "shard-restored DLI never falls back to exact search");
    }
    assert_eq!(before, transferred, "shard-restored collection: identical answers, scores and work");
    continues(engine, &target, live, &queries).await;
    target.stop_gracefully().await;

    // The source is unchanged by being snapshotted.
    assert_eq!(answers(&source, &queries).await, before);
    source.stop_gracefully().await;
}

async fn snapshot_during_writes_body(engine: Engine) {
    let root = tempfile::tempdir().unwrap();
    let source = Arc::new(create(&root.path().join("source"), &config(engine)).await);
    let live = populate(engine, &source).await;
    let queries = rows(6, 99);
    let segments_before = segment_count(&source).await;

    // A writer runs while snapshots are taken, so some writes land in the snapshot's temporary segment.
    let stop = Arc::new(AtomicBool::new(false));
    let writer = {
        let source = source.clone();
        let stop = stop.clone();
        tokio::spawn(
            async move {
                let extra = rows(2_000, 31);
                let mut written = 0usize;
                while !stop.load(Ordering::Acquire) && written < extra.len() {
                    upsert(&source, 20_001 + written as u64, &extra[written..written + 10]).await;
                    written += 10;
                }
                written
            }
            .in_current_ambient(),
        )
    };
    for _ in 0..3 {
        let temp = tempfile::tempdir().unwrap();
        source.create_snapshot(temp.path(), 1).await.unwrap();
    }
    stop.store(true, Ordering::Release);
    let written = writer.await.unwrap();
    let segments_after = segment_count(&source).await;
    eprintln!("{engine:?} snapshot during writes: written={written} segments {segments_before}->{segments_after}");

    assert_eq!(point_count(&source).await, live + written, "every acknowledged write is present");
    assert_eq!(segments_after, segments_before, "the snapshot's temporary segment did not stay in the shard");
    assert!(learned_active(engine, &source).await);
    let published = match engine {
        Engine::Dli => replica(&source).await.local_dli_counts_for_test().await.unwrap().0,
        Engine::Cli => 0,
    };
    upsert(&source, 40_001, &rows(300, 41)).await;
    maintain(engine, &source, published + 1).await;
    // Exact oracle first: `exact: true` requests are counted as DLI fallbacks ("unsupported_query") by design.
    let mut exact = Vec::new();
    for q in &queries {
        exact.push(search(&source, q, None).await.0);
    }
    let (learned0, fallbacks0) = dli_counts(engine, &source).await;
    for (q, exact) in queries.iter().zip(&exact) {
        let (full, _) = search(&source, q, Some(1_000_000)).await;
        assert_eq!(full.iter().map(|h| h.0).collect::<Vec<_>>(), exact.iter().map(|h| h.0).collect::<Vec<_>>());
    }
    let (learned1, fallbacks1) = dli_counts(engine, &source).await;
    eprintln!("{engine:?} after snapshots during writes: learned {learned0}->{learned1} fallbacks {fallbacks0}->{fallbacks1}");
    if engine == Engine::Dli {
        assert!(learned1 > learned0, "learned levels answer after snapshots during writes");
        assert_eq!(fallbacks1, fallbacks0, "no exact fallback after snapshots during writes");
    }
    Arc::into_inner(source).unwrap().stop_gracefully().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn dli_collection_snapshot_and_shard_restore() {
    snapshot_restore_body(Engine::Dli).in_ambient(common::ambient::Handoff::Unmeasured(None)).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cli_collection_snapshot_and_shard_restore() {
    snapshot_restore_body(Engine::Cli).in_ambient(common::ambient::Handoff::Unmeasured(None)).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn dli_collection_snapshot_during_writes() {
    snapshot_during_writes_body(Engine::Dli).in_ambient(common::ambient::Handoff::Unmeasured(None)).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cli_collection_snapshot_during_writes() {
    snapshot_during_writes_body(Engine::Cli).in_ambient(common::ambient::Handoff::Unmeasured(None)).await;
}

/// Item 2 (cluster shard transfer): the REST create-collection bodies of this module's two configurations, for the
/// server driver (`research/dli/final_benchmark/a10/shard_transfer_check.py`). Writes
/// `$SNAPSHOT_RESTORE_CONFIG_DIR/{dli,cli}.json`.
#[test]
#[ignore = "writes REST configs; set SNAPSHOT_RESTORE_CONFIG_DIR"]
fn write_rest_configs() {
    let dir = PathBuf::from(std::env::var("SNAPSHOT_RESTORE_CONFIG_DIR").expect("SNAPSHOT_RESTORE_CONFIG_DIR"));
    std::fs::create_dir_all(&dir).unwrap();
    for (name, engine) in [("dli", Engine::Dli), ("cli", Engine::Cli)] {
        let config = config(engine);
        let body = serde_json::json!({
            "vectors": config.params.vectors,
            "hnsw_config": config.hnsw_config,
            "optimizers_config": config.optimizer_config,
            "wal_config": config.wal_config,
            "dli_experimental": config.dli_experimental.as_ref().map(|c| serde_json::to_string(c).unwrap()),
            "cli_experimental": config.cli_experimental.as_ref().map(|c| serde_json::to_string(c).unwrap()),
        });
        std::fs::write(dir.join(format!("{name}.json")), serde_json::to_vec_pretty(&body).unwrap()).unwrap();
    }
}
