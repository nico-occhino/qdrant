#![cfg(all(feature = "lmi-training", feature = "cli-research", feature = "testing"))]

//! A14.4 (research/dli/final_benchmark/PREREGISTRATION.md A14.4): the filtered CLI route.
//! * At full width it is exact filtered search: the top k equals brute force over the visible matching points, and
//!   the work is exactly the number of matching points (each scored once).
//! * At any width every hit satisfies the filter, and widening fills `min(k, matching points)` hits.
//! * Unfiltered CLI search is unchanged by the filtered route (it never runs without a filter).

use std::path::Path;
use std::str::FromStr;

use common::ambient;
use segment::data_types::vectors::{DEFAULT_VECTOR_NAME, only_default_vector};
use segment::entry::NonAppendableSegmentEntry;
use segment::entry::entry_point::{ReadSegmentEntry, SegmentEntry};
use segment::id_tracker::IdTrackerRead;
use segment::index::lmi_index::cli::DriftSignal;
use segment::index::lmi_index::cli_core::{CliParams, RoutingKind};
use segment::index::lmi_index::filtered::FilteredPlan;
use segment::index::{PayloadIndexRead, VectorIndexEnum};
use segment::json_path::JsonPath;
use segment::segment::Segment;
use segment::segment_constructor::simple_segment_constructor::build_simple_segment;
use segment::segment_constructor::{build_segment, get_vector_index_path};
use segment::types::{Condition, Distance, FieldCondition, Filter, Indexes, Payload, PayloadSchemaType, Range};

const DIM: usize = 16;
const N: u64 = 3_000;
const K: usize = 10;

fn vectors(n: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut x = seed;
    (0..=n)
        .map(|i| {
            let mut v: Vec<f32> = (0..DIM)
                .map(|j| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    (x % 2001) as f32 / 1000.0 - 1.0 + if j == i * 4 / (n + 1) { 1.2 } else { 0.0 }
                })
                .collect();
            let norm = v.iter().map(|a| a * a).sum::<f32>().sqrt();
            v.iter_mut().for_each(|a| *a /= norm);
            v
        })
        .collect()
}

fn shell_segment(root: &Path) -> Segment {
    let dir = root.join("s");
    std::fs::create_dir_all(&dir).unwrap();
    let plain = build_simple_segment(&dir, DIM, Distance::Cosine).unwrap();
    let mut cfg = plain.config().clone();
    cfg.vector_data.get_mut(DEFAULT_VECTOR_NAME).unwrap().index = Indexes::Lmi {};
    let stale = plain.segment_path.clone();
    drop(plain);
    std::fs::remove_dir_all(stale).unwrap();
    build_segment(&dir, &cfg, None, true).unwrap().0
}

/// r = id mod 100, so `r < 100·s` keeps a fraction s of the points, independently of the vectors.
fn r_below(limit: i64) -> Filter {
    Filter::new_must(Condition::Field(FieldCondition::new_range(
        JsonPath::new("r"),
        Range { lt: Some((limit as f64).into()), ..Default::default() },
    )))
}

fn route(seg: &Segment, q: &[f32], budget: usize, filter: &Filter) -> (usize, Vec<(u32, f32)>, Vec<FilteredPlan>) {
    let index = seg.vector_data[DEFAULT_VECTOR_NAME].vector_index.borrow();
    let VectorIndexEnum::Lmi(lmi) = &*index else { panic!("not an LMI shell") };
    let host = lmi.cli_host().expect("CLI attached");
    let tracker = seg.id_tracker.borrow();
    let storage = seg.vector_data[DEFAULT_VECTOR_NAME].vector_storage.borrow();
    let payload_index = seg.payload_index.borrow();
    payload_index
        .with_view(|view| {
            let checker = view.filter_context(filter)?;
            host.filtered_search(q, budget, K, filter, &view, &checker, &tracker, &storage)
        })
        .unwrap()
}

#[test]
fn cli_filtered_route_contract() {
    let _scope = ambient::test_guard();
    let vs = vectors(N as usize, 0x5EED_CAFE_F00D_1234);
    for routing in [RoutingKind::Mlp, RoutingKind::Centroid] {
        let root = tempfile::tempdir().unwrap();
        let mut seg = shell_segment(root.path());
        let mut op = 0u64;
        for id in 1..=N {
            op += 1;
            seg.upsert_point(op, id.into(), only_default_vector(&vs[id as usize])).unwrap();
            op += 1;
            let payload: Payload = serde_json::from_value(serde_json::json!({"r": (id % 100) as i64})).unwrap();
            seg.set_full_payload(op, id.into(), &payload).unwrap();
        }
        op += 1;
        seg.create_field_index(op, &JsonPath::from_str("r").unwrap(), Some(&PayloadSchemaType::Integer.into()))
            .unwrap();
        let mut params = CliParams::thesis(100, routing, DriftSignal::Entropy);
        params.build_epochs = 3;
        params.finetune_epochs = 2;
        params.threads = 2;
        let dir = get_vector_index_path(&seg.segment_path, DEFAULT_VECTOR_NAME).join("cli");
        {
            let mut index = seg.vector_data[DEFAULT_VECTOR_NAME].vector_index.borrow_mut();
            let VectorIndexEnum::Lmi(lmi) = &mut *index else { panic!() };
            lmi.cli_attach(dir, params, DIM).unwrap();
        }
        for id in (1..=N).filter(|i| i % 11 == 0) {
            op += 1;
            seg.delete_point(op, id.into()).unwrap();
        }

        // Visible points: offset -> (external id, vector).
        let visible: Vec<(u32, u64)> = {
            let tracker = seg.id_tracker.borrow();
            (0..tracker.total_point_count() as u32)
                .filter(|&o| !tracker.is_deleted_point(o))
                .map(|o| match tracker.external_id(o).unwrap() {
                    segment::types::ExtendedPointId::NumId(n) => (o, n),
                    other => panic!("{other:?}"),
                })
                .collect()
        };
        for (limit, q_id) in [(1i64, 7u64), (3, 123), (10, 2500), (30, 41), (100, 999)] {
            let filter = r_below(limit);
            let q = vs[q_id as usize].clone();
            let matching: Vec<u32> = visible.iter().filter(|(_, ext)| ((ext % 100) as i64) < limit).map(|p| p.0).collect();
            let mut brute: Vec<(u32, f32)> = matching
                .iter()
                .map(|&o| {
                    let ext = visible.iter().find(|p| p.0 == o).unwrap().1;
                    (o, q.iter().zip(&vs[ext as usize]).map(|(a, b)| a * b).sum())
                })
                .collect();
            brute.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            let want: Vec<u32> = brute.iter().take(K).map(|p| p.0).collect();

            // Full width: exact filtered search, every match scored once.
            let (scored, hits, plans) = route(&seg, &q, usize::MAX, &filter);
            assert_eq!(hits.iter().map(|h| h.0).collect::<Vec<_>>(), want, "{routing:?} r<{limit}: full width != brute force");
            assert_eq!(scored, matching.len(), "{routing:?} r<{limit}: full width scores each match once ({plans:?})");

            // Narrow widths: hits satisfy the filter and fill min(K, matches); work counts only matching points.
            for budget in [10usize, 50, 200, 1000] {
                let (scored, hits, plans) = route(&seg, &q, budget, &filter);
                assert_eq!(hits.len(), K.min(matching.len()), "{routing:?} r<{limit} budget {budget}: underfilled ({plans:?})");
                assert!(hits.iter().all(|h| matching.contains(&h.0)), "{routing:?} r<{limit}: a hit fails the filter");
                assert!(scored >= hits.len(), "{routing:?}: work below hits");
                // Each routed step scores at most the matching points; the exact plan scores them all, once.
                assert!(scored <= matching.len() * plans.len(), "{routing:?} r<{limit} budget {budget}: work {scored} > steps x matches");
                if plans.last() == Some(&FilteredPlan::ExactMatches) {
                    assert_eq!(hits.iter().map(|h| h.0).collect::<Vec<_>>(), want, "{routing:?}: the exact plan is exact");
                }
            }
        }
        // Unfiltered search is untouched: exhaustive CLI search still scores every visible point.
        let q = vs[7].clone();
        let index = seg.vector_data[DEFAULT_VECTOR_NAME].vector_index.borrow();
        let VectorIndexEnum::Lmi(lmi) = &*index else { panic!() };
        let got = lmi.cli_search(&q, &[usize::MAX], K).unwrap().pop().unwrap();
        assert_eq!(got.0, visible.len(), "{routing:?}: unfiltered exhaustive search changed");
    }
}
