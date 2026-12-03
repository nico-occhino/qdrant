#![cfg(all(feature = "lmi-training", feature = "cli-research", feature = "testing"))]

//! CLI Stage B gates at segment level (research/dli/cli/CLI_QDRANT_DESIGN.md §6), for MLP and centroid routing:
//! * **G2.** After writes, deletes, overwrites and maintenance, CLI's live set equals the segment's visible points, and
//!   exhaustive CLI search equals brute force over them.
//! * **G3.** A forced flush persists the state. Reopening reloads it byte-identically, and a never-reopened twin given
//!   the same later operations stays byte-identical. A crash before the flush (drop without flush) reloads the last
//!   persisted generation. A torn state file makes the segment fail to open.

use std::path::Path;
use std::sync::atomic::AtomicBool;

use common::ambient;
use segment::data_types::vectors::{DEFAULT_VECTOR_NAME, only_default_vector};
use segment::entry::ReadSegmentEntry;
use segment::entry::entry_point::{NonAppendableSegmentEntry, SegmentEntry, StorageSegmentEntry};
use segment::id_tracker::IdTrackerRead;
use segment::index::VectorIndexEnum;
use segment::index::lmi_index::cli::DriftSignal;
use segment::index::lmi_index::cli_core::{CliParams, RoutingKind};
use segment::segment::Segment;
use segment::segment_constructor::simple_segment_constructor::build_simple_segment;
use segment::segment_constructor::{build_segment, get_vector_index_path, load_segment};
use segment::types::{Distance, Indexes};

const DIM: usize = 16;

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

fn shell_segment(root: &Path, name: &str) -> Segment {
    let dir = root.join(name);
    std::fs::create_dir_all(&dir).unwrap();
    let plain = build_simple_segment(&dir, DIM, Distance::Cosine).unwrap();
    let mut cfg = plain.config().clone();
    cfg.vector_data.get_mut(DEFAULT_VECTOR_NAME).unwrap().index = Indexes::Lmi {};
    let stale = plain.segment_path.clone();
    drop(plain);
    std::fs::remove_dir_all(stale).unwrap();
    build_segment(&dir, &cfg, None, true).unwrap().0
}

fn with_lmi<R>(segment: &Segment, f: impl FnOnce(&mut segment::index::lmi_index::LmiIndex) -> R) -> R {
    let mut index = segment.vector_data[DEFAULT_VECTOR_NAME].vector_index.borrow_mut();
    let VectorIndexEnum::Lmi(lmi) = &mut *index else { panic!("not an LMI shell") };
    f(lmi)
}

/// Read-only access, as Qdrant's search path takes it (shared borrow; concurrent readers are fine).
fn with_lmi_ref<R>(segment: &Segment, f: impl FnOnce(&segment::index::lmi_index::LmiIndex) -> R) -> R {
    let index = segment.vector_data[DEFAULT_VECTOR_NAME].vector_index.borrow();
    let VectorIndexEnum::Lmi(lmi) = &*index else { panic!("not an LMI shell") };
    f(lmi)
}

fn state(segment: &Segment) -> Vec<u8> {
    with_lmi(segment, |l| l.cli_host().expect("CLI attached").core().snapshot().to_bytes().unwrap())
}

/// The ops after attach, applied identically to every copy: inserts, deletes, overwrites, maintenance.
fn churn(segment: &mut Segment, vs: &[Vec<f32>], op: &mut u64, from: u64, to: u64) {
    for id in from..=to {
        *op += 1;
        segment.upsert_point(*op, id.into(), only_default_vector(&vs[id as usize])).unwrap();
    }
    for id in (1..=to).filter(|i| i % 13 == 0) {
        *op += 1;
        let _ = segment.delete_point(*op, id.into());
    }
    for id in (1..=to).filter(|i| i % 17 == 0) {
        *op += 1;
        // Overwrite with another point's vector (a real update that may move buckets).
        segment.upsert_point(*op, id.into(), only_default_vector(&vs[(to - id + 1) as usize])).unwrap();
    }
}

fn maintain(segment: &Segment) -> String {
    let rec = with_lmi(segment, |l| l.cli_maintain().unwrap());
    segment.flush(true).unwrap();
    rec.path
}

fn visible_offsets(segment: &Segment) -> Vec<u32> {
    let tracker = segment.id_tracker.borrow();
    let mut ids: Vec<u32> = (0..tracker.total_point_count() as u32).filter(|&o| !tracker.is_deleted_point(o)).collect();
    ids.sort_unstable();
    ids
}

#[test]
fn cli_stage_b_segment_gates() {
    let _scope = ambient::test_guard();
    let n = 3_000usize;
    let vs = vectors(n, 0xA5A5_1234_5678_9ABC);
    for routing in [RoutingKind::Mlp, RoutingKind::Centroid] {
        let root = tempfile::tempdir().unwrap();
        let mut params = CliParams::thesis(100, routing, DriftSignal::Entropy);
        params.build_epochs = 3;
        params.finetune_epochs = 2;
        params.threads = 2;
        let mut a = shell_segment(root.path(), "a");
        let mut b = shell_segment(root.path(), "b");
        let (mut op_a, mut op_b) = (0u64, 0u64);
        for (seg, op) in [(&mut a, &mut op_a), (&mut b, &mut op_b)] {
            for id in 1..=1_000u64 {
                *op += 1;
                seg.upsert_point(*op, id.into(), only_default_vector(&vs[id as usize])).unwrap();
            }
            let dir = get_vector_index_path(&seg.segment_path, DEFAULT_VECTOR_NAME).join("cli");
            with_lmi(seg, |l| l.cli_attach(dir, params.clone(), DIM).unwrap());
            churn(seg, &vs, op, 1_001, 2_000);
            let path = maintain(seg);
            assert!(path == "split" || path == "recluster", "{routing:?}: maintenance must restructure, got {path}");
        }
        // G2: CLI's live set is exactly the segment's visible points.
        let live = with_lmi(&a, |l| l.cli_host().unwrap().core().live_ids());
        assert_eq!(live, visible_offsets(&a), "{routing:?}: CLI live set != visible points");
        with_lmi(&a, |l| l.cli_host().unwrap().core().check_membership().unwrap());
        // Exhaustive CLI search equals brute force over visible points.
        let q = vs[7].clone();
        let got = with_lmi(&a, |l| l.cli_search(&q, &[usize::MAX], 10).unwrap()).pop().unwrap();
        assert_eq!(got.0, live.len(), "exhaustive search scores every visible point once");
        let storage_rows: Vec<(u32, f32)> = {
            let tracker = a.id_tracker.borrow();
            live.iter()
                .map(|&o| {
                    let ext = tracker.external_id(o).unwrap();
                    let segment::types::ExtendedPointId::NumId(id) = ext else { panic!() };
                    let vec = a.vector(DEFAULT_VECTOR_NAME, ext).unwrap().unwrap();
                    let segment::data_types::vectors::VectorInternal::Dense(v) = vec else { panic!() };
                    let _ = id;
                    (o, q.iter().zip(&v).map(|(x, y)| x * y).sum())
                })
                .collect()
        };
        let mut brute = storage_rows;
        brute.sort_by(|x, y| y.1.total_cmp(&x.1).then(x.0.cmp(&y.0)));
        let want: Vec<u32> = brute.iter().take(10).map(|p| p.0).collect();
        assert_eq!(got.1.iter().map(|p| p.0).collect::<Vec<_>>(), want, "{routing:?}: exhaustive != brute force");
        // G3: reopen reloads the flushed state byte-identically.
        let flushed = state(&a);
        assert_eq!(flushed, state(&b), "{routing:?}: twins differ before reopen");
        let (path, uuid) = (a.segment_path.clone(), a.uuid);
        drop(a);
        let mut a = load_segment(&path, uuid, None, &AtomicBool::new(false), true).unwrap();
        assert_eq!(state(&a), flushed, "{routing:?}: reopened state differs");
        // The reopened segment and its never-reopened twin stay identical under the same later operations.
        churn(&mut a, &vs, &mut op_a, 2_001, 3_000);
        churn(&mut b, &vs, &mut op_b, 2_001, 3_000);
        maintain(&a);
        maintain(&b);
        assert_eq!(state(&a), state(&b), "{routing:?}: reopened segment diverged from its twin");
        // Crash before flush: maintenance without a flush, then drop. The last persisted generation reloads.
        let persisted = state(&a);
        with_lmi(&a, |l| l.cli_maintain().unwrap());
        drop(a);
        let a = load_segment(&path, uuid, None, &AtomicBool::new(false), true).unwrap();
        assert_eq!(state(&a), persisted, "{routing:?}: an unflushed maintenance must not be visible after reload");
        // A torn state makes the open fail.
        let cli_dir = get_vector_index_path(&path, DEFAULT_VECTOR_NAME).join("cli");
        drop(a);
        let current = std::fs::read_to_string(cli_dir.join("CURRENT")).unwrap();
        let file = cli_dir.join(current.trim());
        let mut bytes = std::fs::read(&file).unwrap();
        let mid = bytes.len() / 2;
        bytes[mid] ^= 0x01;
        std::fs::write(&file, &bytes).unwrap();
        assert!(load_segment(&path, uuid, None, &AtomicBool::new(false), true).is_err(), "{routing:?}: torn state opened");
    }
}

/// G4 (CLI_QDRANT_DESIGN.md §4): searches concurrent with a maintenance commit see either the whole pre-maintenance
/// or the whole post-maintenance state. The segment is held behind an `RwLock`, as Qdrant's `LockedSegment` holds
/// it; maintenance plus forced flush runs under the write lock.
#[test]
fn cli_stage_b_concurrent_search_sees_one_generation() {
    let _scope = ambient::test_guard();
    let n = 2_000usize;
    let vs = vectors(n, 0x0BAD_F00D_1234_5678);
    for routing in [RoutingKind::Mlp, RoutingKind::Centroid] {
        let root = tempfile::tempdir().unwrap();
        let mut params = CliParams::thesis(100, routing, DriftSignal::Entropy);
        params.build_epochs = 3;
        params.finetune_epochs = 2;
        params.threads = 1;
        let mut seg = shell_segment(root.path(), "g4");
        let mut op = 0u64;
        for id in 1..=1_000u64 {
            op += 1;
            seg.upsert_point(op, id.into(), only_default_vector(&vs[id as usize])).unwrap();
        }
        let dir = get_vector_index_path(&seg.segment_path, DEFAULT_VECTOR_NAME).join("cli");
        with_lmi(&seg, |l| l.cli_attach(dir, params.clone(), DIM).unwrap());
        for id in 1_001..=2_000u64 {
            op += 1;
            seg.upsert_point(op, id.into(), only_default_vector(&vs[id as usize])).unwrap();
        }
        let queries: Vec<Vec<f32>> = (0..8).map(|i| vs[37 + i * 211].clone()).collect();
        let budgets = [200usize, 600];
        let answer = |seg: &Segment| -> Vec<Vec<(usize, Vec<u32>)>> {
            queries
                .iter()
                .map(|q| {
                    with_lmi_ref(seg, |l| l.cli_search(q, &budgets, 10).unwrap())
                        .into_iter()
                        .map(|(c, hits)| (c, hits.into_iter().map(|h| h.0).collect()))
                        .collect()
                })
                .collect()
        };
        let pre = answer(&seg);
        let lock = parking_lot::RwLock::new(seg);
        let stop = AtomicBool::new(false);
        let (post, seen) = std::thread::scope(|scope| {
            let readers: Vec<_> = (0..3)
                .map(|_| {
                    scope.spawn(|| {
                        let mut seen = Vec::new();
                        while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                            seen.push(answer(&lock.read()));
                        }
                        seen.push(answer(&lock.read()));
                        seen
                    })
                })
                .collect();
            std::thread::sleep(std::time::Duration::from_millis(50));
            {
                let seg = lock.write();
                let path = maintain(&seg);
                assert!(path == "split" || path == "recluster", "{routing:?}: maintenance must restructure, got {path}");
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
            let post = answer(&lock.read());
            let seen: Vec<_> = readers.into_iter().flat_map(|r| r.join().unwrap()).collect();
            (post, seen)
        });
        assert_ne!(pre, post, "{routing:?}: maintenance should change some answers for the test to bite");
        let mut counts = (0usize, 0usize);
        for got in seen {
            if got == pre {
                counts.0 += 1;
            } else if got == post {
                counts.1 += 1;
            } else {
                panic!("{routing:?}: a concurrent search saw a mixed state");
            }
        }
        assert!(counts.0 > 0 && counts.1 > 0, "{routing:?}: readers saw only one side ({counts:?})");
    }
}
