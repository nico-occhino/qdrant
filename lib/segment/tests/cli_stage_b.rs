#![cfg(all(feature = "lmi-training", feature = "cli-research", feature = "testing"))]

//! CLI Stage B plan replay (CLI_PILOT_PREREGISTRATION.md §10). The plan is replayed into one Qdrant appendable segment:
//! Float16, Cosine, with the LMI shell hosting CLI. Points are written with `upsert_point` and `delete_point`,
//! normalized by Qdrant's own Cosine preprocessing. After every batch: CLI maintenance under the segment, then a
//! forced flush. At batches 1, 10 and 20, the segment is dropped and reopened from disk, and the reloaded CLI state
//! must be byte-identical to the live one; the run continues on the reopened segment.
//!
//! The output format is that of `cli_stage_a_plan` (rows.jsonl, batches.jsonl). Ids in the rows are the plan's
//! (external) ids. The environment variables are as in Stage A: `CLI_PLAN`, `CLI_CORPUS`, `CLI_SET`, `CLI_OUT`,
//! `CLI_ROUTING`, `CLI_SIGNAL`, `CLI_BMAX`, `CLI_MAX_BATCHES` and `CLI_THREADS`, plus `CLI_WORK` (the segment's working
//! directory, must not exist).

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use common::ambient;
use half::f16;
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
use segment::types::{Distance, ExtendedPointId, Indexes, VectorStorageDatatype};

const K: usize = 30;
const BUDGETS: [usize; 18] = [
    1000, 2000, 3500, 5000, 7000, 10000, 14000, 20000, 28000, 40000, 50000, 56000, 80000, 113000, 160000, 226000, 320000,
    2_000_000,
];
const RELOAD_AT: [usize; 3] = [1, 10, 20];

fn normalize(v: &mut [f32]) {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        v.iter_mut().for_each(|x| *x /= n);
    }
}

fn u32s(path: &Path) -> Vec<u32> {
    std::fs::read(path).unwrap().chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect()
}

fn shell_segment(dir: &Path, dim: usize) -> Segment {
    std::fs::create_dir_all(dir).unwrap();
    let plain = build_simple_segment(dir, dim, Distance::Cosine).unwrap();
    let mut cfg = plain.config().clone();
    let v = cfg.vector_data.get_mut(DEFAULT_VECTOR_NAME).unwrap();
    v.index = Indexes::Lmi {};
    v.datatype = Some(VectorStorageDatatype::Float16);
    let stale = plain.segment_path.clone();
    drop(plain);
    std::fs::remove_dir_all(stale).unwrap();
    build_segment(dir, &cfg, None, true).unwrap().0
}

fn lmi_mut<R>(segment: &Segment, f: impl FnOnce(&mut segment::index::lmi_index::LmiIndex) -> R) -> R {
    let mut index = segment.vector_data[DEFAULT_VECTOR_NAME].vector_index.borrow_mut();
    let VectorIndexEnum::Lmi(lmi) = &mut *index else { panic!("not an LMI shell") };
    f(lmi)
}

fn lmi<R>(segment: &Segment, f: impl FnOnce(&segment::index::lmi_index::LmiIndex) -> R) -> R {
    let index = segment.vector_data[DEFAULT_VECTOR_NAME].vector_index.borrow();
    let VectorIndexEnum::Lmi(lmi) = &*index else { panic!("not an LMI shell") };
    f(lmi)
}

fn state(segment: &Segment) -> Vec<u8> {
    lmi(segment, |l| l.cli_host().expect("CLI").core().snapshot().to_bytes().unwrap())
}

#[test]
#[ignore = "Stage B plan replay; needs CLI_PLAN, CLI_CORPUS, CLI_SET, CLI_OUT, CLI_WORK"]
fn cli_stage_b_plan() {
    let _scope = ambient::test_guard();
    let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k} is required"));
    let plan_dir = PathBuf::from(var("CLI_PLAN"));
    let out = PathBuf::from(var("CLI_OUT"));
    std::fs::create_dir(&out).expect("CLI_OUT must not exist");
    let work = PathBuf::from(var("CLI_WORK"));
    assert!(!work.exists(), "CLI_WORK must not exist");
    let sets: Vec<String> = var("CLI_SET").split(',').map(str::to_owned).collect();
    let routing = match var("CLI_ROUTING").as_str() {
        "mlp" => RoutingKind::Mlp,
        "centroid" => RoutingKind::Centroid,
        r => panic!("CLI_ROUTING {r}"),
    };
    let signal = match std::env::var("CLI_SIGNAL").as_deref().unwrap_or("entropy") {
        "entropy" => DriftSignal::Entropy,
        "imbalance" => DriftSignal::Imbalance,
        s => panic!("CLI_SIGNAL {s}"),
    };
    let b_max: usize = std::env::var("CLI_BMAX").map_or(500, |v| v.parse().unwrap());
    let plan: serde_json::Value = serde_json::from_slice(&std::fs::read(plan_dir.join("plan.json")).unwrap()).unwrap();
    // Final-benchmark A9 plans (a9_plan.py) carry their dimension and metric; CLI is cosine only (A9.4).
    let dim = plan["dim"].as_u64().map_or(768, |d| d as usize);
    assert_eq!(plan["metric"].as_str().unwrap_or("cosine"), "cosine", "CLI runs on cosine plans only");
    let batches = plan["batches"].as_array().unwrap();
    let max_batches: usize = std::env::var("CLI_MAX_BATCHES").map_or(batches.len(), |v| v.parse().unwrap());
    let streams: Vec<(Vec<u32>, Vec<u32>)> = batches
        .iter()
        .take(max_batches)
        .map(|b| {
            let d = plan_dir.join(format!("batch_{:02}", b["index"].as_u64().unwrap()));
            (u32s(&d.join("insert.u32")), u32s(&d.join("delete.u32")))
        })
        .collect();
    let max_id = streams.iter().flat_map(|(i, _)| i.iter()).copied().max().unwrap() as usize;
    let mut corpus = vec![0u8; max_id * dim * 2];
    std::fs::File::open(var("CLI_CORPUS")).unwrap().read_exact(&mut corpus).expect("corpus shorter than the plan's ids");
    let row = |id: u32| -> Vec<f32> {
        let src = &corpus[(id as usize - 1) * dim * 2..id as usize * dim * 2];
        // Qdrant's own Cosine preprocessing (the stored representation), not the harness's.
        Distance::Cosine.preprocess_vector::<f32>(src.chunks_exact(2).map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32()).collect())
    };
    let mut params = CliParams::thesis(b_max, routing, signal);
    params.threads = std::env::var("CLI_THREADS").map_or(8, |v| v.parse().unwrap());
    // CLI_SEED (default 42, spec §6): only for descriptive seed-variability diagnostics.
    params.seed = std::env::var("CLI_SEED").map_or(42, |v| v.parse().unwrap());
    let seg_dir = work.join("segment");
    let mut seg = shell_segment(&seg_dir, dim);
    let mut op = 0u64;
    let mut rows = std::fs::File::create(out.join("rows.jsonl")).unwrap();
    let mut log = std::fs::File::create(out.join("batches.jsonl")).unwrap();
    for (t, (ins, del)) in streams.iter().enumerate() {
        let started = std::time::Instant::now();
        for &id in ins {
            op += 1;
            seg.upsert_point(op, u64::from(id).into(), only_default_vector(&row(id))).unwrap();
        }
        for &id in del {
            op += 1;
            seg.delete_point(op, u64::from(id).into()).unwrap();
        }
        let rec = if t == 0 {
            let dir = get_vector_index_path(&seg.segment_path, DEFAULT_VECTOR_NAME).join("cli");
            lmi_mut(&seg, |l| l.cli_attach(dir, params.clone(), dim).unwrap())
        } else {
            lmi_mut(&seg, |l| l.cli_maintain().unwrap())
        };
        seg.flush(true).unwrap();
        let mut reload_ok = serde_json::Value::Null;
        if RELOAD_AT.contains(&t) {
            let live = state(&seg);
            let (path, uuid) = (seg.segment_path.clone(), seg.uuid);
            drop(seg);
            seg = load_segment(&path, uuid, None, &AtomicBool::new(false), true).unwrap();
            let same = state(&seg) == live;
            assert!(same, "batch {t}: reloaded CLI state differs from the live one");
            reload_ok = same.into();
        }
        let eval_started = std::time::Instant::now();
        let read_u64 = |p: &str| -> Vec<u64> {
            std::fs::read(plan_dir.join(p)).unwrap().chunks_exact(8).map(|b| u64::from_le_bytes(b.try_into().unwrap())).collect()
        };
        let tracker = seg.id_tracker.borrow();
        let ext = |o: u32| -> u64 {
            match tracker.external_id(o) {
                Some(ExtendedPointId::NumId(id)) => id,
                other => panic!("offset {o}: {other:?}"),
            }
        };
        for set in &sets {
            let spec = &batches[t]["sets"][set];
            let qn = spec["n"].as_u64().unwrap() as usize;
            let qbytes = std::fs::read(plan_dir.join(spec["queries"].as_str().unwrap())).unwrap();
            let gold = read_u64(spec["gold"].as_str().unwrap());
            let ties: Option<Vec<std::collections::HashSet<u64>>> = spec["tie"].as_str().map(|tie| {
                let (ids, off) = (read_u64(tie), read_u64(spec["tie_offsets"].as_str().unwrap()));
                off.windows(2).map(|w| ids[w[0] as usize..w[1] as usize].iter().copied().collect()).collect()
            });
            for q in 0..qn {
                let mut query: Vec<f32> = qbytes[q * dim * 4..(q + 1) * dim * 4]
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                    .collect();
                normalize(&mut query);
                let g: std::collections::HashSet<u64> = gold[q * K..(q + 1) * K].iter().copied().collect();
                let res = lmi(&seg, |l| l.cli_search(&query, &BUDGETS, K).unwrap());
                for ((scored, top), budget) in res.into_iter().zip(BUDGETS) {
                    let top: Vec<u64> = top.into_iter().map(|(o, _)| ext(o)).collect();
                    let hit = top.iter().filter(|id| g.contains(id)).count();
                    let g1 = ties.as_ref().map(|t| {
                        let mut seen = std::collections::HashSet::new();
                        top.iter().take(K).filter(|&&id| t[q].contains(&id) && seen.insert(id)).count().min(K)
                    });
                    writeln!(rows, "{}", serde_json::json!({"batch": t, "set": set, "query": q, "budget": budget,
                        "scored": scored, "recall30": hit, "recall30_g1": g1})).unwrap();
                }
            }
        }
        drop(tracker);
        let buckets = lmi(&seg, |l| l.cli_host().unwrap().core().buckets());
        let record = serde_json::json!({"batch": t, "stage": "B", "routing": format!("{routing:?}"),
            "signal": format!("{signal:?}"), "b_max": b_max, "maintenance": rec, "buckets": buckets,
            "reload_identical": reload_ok, "batch_seconds": started.elapsed().as_secs_f64(),
            "eval_seconds": eval_started.elapsed().as_secs_f64()});
        writeln!(log, "{record}").unwrap();
        println!("CLI_B_BATCH {record}");
    }
}
