#![cfg(feature = "lmi-training")]
//! Final-benchmark A9.7 step 5: the research-only Euclidean and inner-product LMI build.
//!
//! For each metric, one test (environment variables are process-wide, so the guard and the opt-in are
//! checked in order inside a single test):
//! * without `LMI_RESEARCH_METRICS=1`, building an LMI segment on the field fails with the production guard;
//! * with it, the build succeeds on Float16 storage; every live point is in exactly one bucket; and a search
//!   that probes every bucket returns exactly what Qdrant's own exact search of the source segment returns
//!   (ids and scores), which is the known-answer gate for the metric.

use std::sync::atomic::AtomicBool;

use common::flags::FeatureFlags;
use segment::data_types::query_context::VectorQueryContext;
use segment::data_types::vectors::{DEFAULT_VECTOR_NAME, QueryVector, only_default_vector};
use segment::entry::entry_point::{NonAppendableSegmentEntry, ReadSegmentEntry, SegmentEntry};
use segment::id_tracker::IdTrackerRead;
use segment::index::lmi_index::LmiConfig;
use segment::index::{VectorIndexEnum, VectorIndexRead};
use segment::segment::Segment;
use segment::segment_constructor::segment_builder::SegmentBuilder;
use segment::segment_constructor::simple_segment_constructor::build_simple_segment;
use segment::types::{Distance, HnswGlobalConfig, Indexes, SearchParams, VectorStorageDatatype};

const DIM: usize = 32;
const POINTS: usize = 600;
const BUCKETS: usize = 8;

fn rows(seed: u64) -> Vec<Vec<f32>> {
    let mut state = seed;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    };
    // Three offset blobs with varied norms, so Euclidean and inner product disagree with cosine.
    (0..POINTS)
        .map(|i| {
            let (off, scale) = [(-6.0, 1.0), (0.0, 2.5), (6.0, 0.5)][i % 3];
            (0..DIM).map(|_| off + scale * next()).collect()
        })
        .collect()
}

fn source(root: &std::path::Path, distance: Distance) -> Segment {
    let plain = build_simple_segment(root, DIM, distance).unwrap();
    let mut cfg = plain.config().clone();
    cfg.vector_data.get_mut(DEFAULT_VECTOR_NAME).unwrap().datatype = Some(VectorStorageDatatype::Float16);
    drop(plain);
    let mut seg = segment::segment_constructor::build_segment(root, &cfg, None, true).unwrap().0;
    for (i, v) in rows(0xA9A9_5EED).iter().enumerate() {
        seg.upsert_point(i as u64 + 1, (i as u64 + 1).into(), only_default_vector(v)).unwrap();
    }
    for id in [3u64, 50, 77] {
        seg.delete_point(1_000 + id, id.into()).unwrap();
    }
    seg
}

fn try_build(source: &Segment, out: &std::path::Path) -> std::thread::Result<Segment> {
    let staging = tempfile::tempdir().unwrap();
    let mut cfg = source.config().clone();
    cfg.vector_data.get_mut(DEFAULT_VECTOR_NAME).unwrap().index = Indexes::LmiTrained(LmiConfig {
        n_buckets: BUCKETS,
        sample_size: POINTS,
        hidden_dim: 16,
        epochs: 8,
        batch_size: 64,
        routing_batch_size: 64,
        kmeans_iterations: 15,
        nprobe: BUCKETS,
        seed: 7,
        reuse_router: None,
    });
    let mut builder =
        SegmentBuilder::new(staging.path(), &cfg, &HnswGlobalConfig::default(), FeatureFlags::default()).unwrap();
    builder.update(&[source], &AtomicBool::new(false)).unwrap();
    let out = out.to_path_buf();
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || builder.build_for_test(&out)))
}

fn top(segment: &Segment, query: &[f32], exact: bool) -> Vec<(u32, f32)> {
    let q: QueryVector = query.to_vec().into();
    let params = SearchParams { exact, ..Default::default() };
    segment.vector_data[DEFAULT_VECTOR_NAME]
        .vector_index
        .borrow()
        .search(&[&q], None, 20, Some(&params), &VectorQueryContext::default())
        .unwrap()[0]
        .iter()
        .map(|p| (p.idx, p.score))
        .collect()
}

fn check_metric(distance: Distance) {
    let root = tempfile::tempdir().unwrap();
    let src_dir = tempfile::tempdir().unwrap();
    let src = source(src_dir.path(), distance);
    // SAFETY: this test is the only code in its process reading or writing LMI_RESEARCH_METRICS.
    unsafe { std::env::remove_var("LMI_RESEARCH_METRICS") };
    assert!(try_build(&src, root.path()).is_err(), "{distance:?}: production guard must refuse");
    unsafe { std::env::set_var("LMI_RESEARCH_METRICS", "1") };
    let built = try_build(&src, root.path()).unwrap_or_else(|_| panic!("{distance:?}: research build failed"));
    unsafe { std::env::remove_var("LMI_RESEARCH_METRICS") };

    let index = built.vector_data[DEFAULT_VECTOR_NAME].vector_index.borrow();
    let VectorIndexEnum::Lmi(lmi) = &*index else { panic!("{distance:?}: expected a trained LMI") };
    let state = lmi.routing_state().expect("learned state");
    let mut offsets: Vec<_> = state.postings().iter().flatten().copied().collect();
    let total = offsets.len();
    offsets.sort_unstable();
    offsets.dedup();
    assert_eq!(offsets.len(), total, "{distance:?}: a point in two buckets");
    assert_eq!(total, POINTS - 3, "{distance:?}: live points in buckets");
    assert!(state.postings().iter().filter(|p| !p.is_empty()).count() > 1, "{distance:?}: degenerate partition");
    drop(index);

    let ext = |seg: &Segment, hits: Vec<(u32, f32)>| -> Vec<(u64, f32)> {
        let tracker = seg.id_tracker.borrow();
        hits.into_iter()
            .map(|(o, s)| match tracker.external_id(o) {
                Some(segment::types::ExtendedPointId::NumId(id)) => (id, s),
                other => panic!("{other:?}"),
            })
            .collect()
    };
    for (qi, query) in rows(0xA9A9_0FF5).iter().take(12).enumerate() {
        let learned = ext(&built, top(&built, query, false));
        let exact = ext(&src, top(&src, query, true));
        assert_eq!(learned.len(), 20);
        for ((a, sa), (b, sb)) in learned.iter().zip(&exact) {
            assert!(a == b || (sa - sb).abs() <= 1e-5 * sb.abs().max(1.0), "{distance:?} q{qi}: {a}/{sa} vs {b}/{sb}");
            assert!((sa - sb).abs() <= 1e-5 * sb.abs().max(1.0), "{distance:?} q{qi}: score {sa} vs {sb}");
        }
    }
}

#[test]
fn research_metrics_euclid_and_dot_build_and_answer_exactly_at_full_probe() {
    let _scope = common::ambient::test_guard();
    check_metric(Distance::Euclid);
    check_metric(Distance::Dot);
}
