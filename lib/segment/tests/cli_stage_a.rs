#![cfg(all(feature = "lmi-training", feature = "cli-research", feature = "testing"))]

//! CLI Stage A (research/dli/cli/CLI_QDRANT_DESIGN.md §6b). Two tests:
//! * `cli_core_synthetic_loop`: a small synthetic stream through build, inserts, deletes and maintenance, for MLP and
//!   centroid routing. G2 runs inside every maintenance (`check_membership`), and exhaustive search must equal brute
//!   force.
//! * `cli_stage_a_plan` (ignored): replays a Phase 3 plan and records, after every batch, recall and vectors scored
//!   on one validation panel, plus the maintenance record. It is driven by environment variables:
//!   `CLI_PLAN`, `CLI_CORPUS` (Float16, 768-d, row = id − 1), `CLI_SET`, `CLI_OUT` (must not exist),
//!   `CLI_ROUTING` (mlp | centroid), `CLI_SIGNAL` (entropy | imbalance), `CLI_BMAX` (default 1000),
//!   `CLI_MAX_BATCHES` (optional), `CLI_THREADS` (default 8), `CLI_REPLAY` (v3 | v2) and `CLI_STORED_F16`
//!   (1: round each normalized row through Float16, Qdrant's stored Cosine representation, which final-benchmark G1
//!   gold assumes). `CLI_SET` may list several panels, comma-separated. When a panel carries tie sets (final-benchmark
//!   plans), rows also record `recall30_g1`: distinct returned top-30 ids in the tie set, capped at 30 (final-benchmark
//!   §2.3). Only the corpus prefix the plan needs is read.

use std::io::Write;
use std::path::{Path, PathBuf};

use common::ambient;
use half::f16;
use segment::index::lmi_index::cli::DriftSignal;
use segment::index::lmi_index::cli_core::{CliCore, CliParams, CliSnapshot, RoutingKind, SliceVectors};

const DIM: usize = 768;
const K: usize = 30;
/// The Phase 3 / final-benchmark grid, plus 2,000,000: a gate-only exhaustive budget (the known answer, G1 = 1).
const BUDGETS: [usize; 18] = [
    1000, 2000, 3500, 5000, 7000, 10000, 14000, 20000, 28000, 40000, 50000, 56000, 80000, 113000, 160000, 226000, 320000,
    2_000_000,
];

fn normalize(v: &mut [f32]) {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        v.iter_mut().for_each(|x| *x /= n);
    }
}

fn u32s(path: &Path) -> Vec<u32> {
    std::fs::read(path).unwrap().chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect()
}

#[test]
fn cli_core_synthetic_loop() {
    let _scope = ambient::test_guard();
    let dim = 8;
    let n = 6_000usize;
    let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut vectors = vec![0f32; (n + 1) * dim];
    for id in 1..=n {
        // A slow drift: later ids lean toward a second direction.
        let drift = id as f32 / n as f32;
        for j in 0..dim {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let noise = (x % 2001) as f32 / 1000.0 - 1.0;
            vectors[id * dim + j] = noise + if j == 0 { 2.0 * (1.0 - drift) } else if j == 1 { 2.0 * drift } else { 0.0 };
        }
        normalize(&mut vectors[id * dim..(id + 1) * dim]);
    }
    for routing in [RoutingKind::Mlp, RoutingKind::Centroid] {
        let mut params = CliParams::thesis(200, routing, DriftSignal::Entropy);
        params.build_epochs = 5;
        params.finetune_epochs = 3;
        params.threads = 2;
        let init: Vec<u32> = (1..=1_000).collect();
        let (mut core, rec) = CliCore::build(params, dim, SliceVectors { data: &vectors, dim }, n + 1, &init).unwrap();
        assert_eq!(rec.buckets_after, 10, "eq. 2.1: 2 * 1000 / 200");
        let mut live: Vec<u32> = init.clone();
        let (mut splits, mut created, mut removed) = (0, 0, 0);
        for batch in 0..5u32 {
            let ids: Vec<u32> = (1_001 + batch * 1_000..=2_000 + batch * 1_000).collect();
            core.insert(&ids);
            live.extend(&ids);
            if batch == 2 {
                let gone: Vec<u32> = live.iter().copied().filter(|id| id % 7 == 0).collect();
                core.delete(&gone);
                live.retain(|id| id % 7 != 0);
            }
            let rec = core.maintain().unwrap(); // G2 runs inside
            println!("{routing:?} batch {batch}: {}", serde_json::to_string(&rec).unwrap());
            assert_eq!(rec.live, live.len());
            splits += rec.split_buckets + rec.reclustered_buckets;
            created += rec.created;
            removed += rec.removed;
            core.check_membership().unwrap();
        }
        assert!(splits > 0 && created > 0, "{routing:?}: maintenance never restructured ({splits}, {created}, {removed})");
        // Exhaustive search equals brute force over live points.
        let q: Vec<f32> = vectors[17 * dim..18 * dim].to_vec();
        let got = core.search(&q, &[usize::MAX], K).pop().unwrap();
        assert_eq!(got.0, live.len(), "exhaustive search scores every live point once");
        let mut brute: Vec<(f32, u32)> =
            live.iter().map(|&id| (q.iter().zip(&vectors[id as usize * dim..]).map(|(a, b)| a * b).sum(), id)).collect();
        brute.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let want: Vec<u32> = brute.iter().take(K).map(|p| p.1).collect();
        assert_eq!(got.1, want, "{routing:?}");
    }
}

/// G3 at core level (CLI_QDRANT_DESIGN.md §6): a snapshot survives encode/decode and restore, and a restored core
/// continues byte-identically to a never-restored twin under the same operations and maintenance. Torn or altered
/// state bytes are rejected.
#[test]
fn cli_core_snapshot_restore_twin() {
    let _scope = ambient::test_guard();
    let dim = 8;
    let n = 4_000usize;
    let mut x: u64 = 0x1234_5678_9ABC_DEF1;
    let mut vectors = vec![0f32; (n + 1) * dim];
    for id in 1..=n {
        for j in 0..dim {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            vectors[id * dim + j] = (x % 2001) as f32 / 1000.0 - 1.0 + if j == (id * 3 / n) { 1.5 } else { 0.0 };
        }
        normalize(&mut vectors[id * dim..(id + 1) * dim]);
    }
    for routing in [RoutingKind::Mlp, RoutingKind::Centroid] {
        let mut params = CliParams::thesis(150, routing, DriftSignal::Entropy);
        params.build_epochs = 3;
        params.finetune_epochs = 2;
        params.threads = 2;
        let src = || SliceVectors { data: &vectors, dim };
        let init: Vec<u32> = (1..=1_000).collect();
        let (mut a, _) = CliCore::build(params, dim, src(), 1_001, &init).unwrap();
        let ins: Vec<u32> = (1_001..=2_000).collect();
        a.insert(&ins);
        a.maintain().unwrap();
        a.insert(&(2_001..=2_500).collect::<Vec<u32>>()); // a half batch, not yet maintained
        let bytes = a.snapshot().to_bytes().unwrap();
        let mut b = CliCore::restore(CliSnapshot::from_bytes(&bytes).unwrap(), src()).unwrap();
        assert_eq!(b.snapshot().to_bytes().unwrap(), bytes, "{routing:?}: restore round trip");
        for core in [&mut a, &mut b] {
            core.insert(&(2_501..=3_000).collect::<Vec<u32>>());
            core.delete(&(1..=3_000).filter(|i| i % 11 == 0).collect::<Vec<u32>>());
            core.upsert(5, true);
            core.maintain().unwrap();
            core.insert(&(3_001..=4_000).collect::<Vec<u32>>());
            core.maintain().unwrap();
        }
        assert_eq!(a.snapshot().to_bytes().unwrap(), b.snapshot().to_bytes().unwrap(), "{routing:?}: twin diverged");
        // Torn-state rejection.
        let mut torn = bytes.clone();
        torn.truncate(bytes.len() - 7);
        assert!(CliSnapshot::from_bytes(&torn).is_err(), "truncated");
        let mut flipped = bytes.clone();
        let last = flipped.len() - 1;
        flipped[last] ^= 0x40;
        assert!(CliSnapshot::from_bytes(&flipped).is_err(), "bit flip");
        assert!(CliSnapshot::from_bytes(b"QCLISTA0........................").is_err(), "magic");
    }
}

#[test]
#[ignore = "Stage A plan replay; needs CLI_PLAN, CLI_CORPUS, CLI_SET, CLI_OUT"]
fn cli_stage_a_plan() {
    let _scope = ambient::test_guard();
    let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k} is required"));
    let plan_dir = PathBuf::from(var("CLI_PLAN"));
    let out = PathBuf::from(var("CLI_OUT"));
    std::fs::create_dir(&out).expect("CLI_OUT must not exist");
    let sets: Vec<String> = var("CLI_SET").split(',').map(str::to_owned).collect();
    let stored_f16 = std::env::var("CLI_STORED_F16").as_deref() == Ok("1");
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
    let b_max: usize = std::env::var("CLI_BMAX").map_or(1000, |v| v.parse().unwrap());
    let plan: serde_json::Value = serde_json::from_slice(&std::fs::read(plan_dir.join("plan.json")).unwrap()).unwrap();
    let batches = plan["batches"].as_array().unwrap();
    let max_batches: usize = std::env::var("CLI_MAX_BATCHES").map_or(batches.len(), |v| v.parse().unwrap());
    // Every id the plan can insert, then the corpus rows (row = id - 1), widened, normalized; row 0 is unused.
    let streams: Vec<(Vec<u32>, Vec<u32>)> = batches
        .iter()
        .take(max_batches)
        .map(|b| {
            let d = plan_dir.join(format!("batch_{:02}", b["index"].as_u64().unwrap()));
            (u32s(&d.join("insert.u32")), u32s(&d.join("delete.u32")))
        })
        .collect();
    let max_id = streams.iter().flat_map(|(i, _)| i.iter()).copied().max().unwrap() as usize;
    let mut bytes = vec![0u8; max_id * DIM * 2];
    {
        use std::io::Read;
        std::fs::File::open(var("CLI_CORPUS")).unwrap().read_exact(&mut bytes).expect("corpus shorter than the plan's ids");
    }
    let mut vectors = vec![0f32; (max_id + 1) * DIM];
    for id in 1..=max_id {
        let src = &bytes[(id - 1) * DIM * 2..id * DIM * 2];
        let dst = &mut vectors[id * DIM..(id + 1) * DIM];
        for (d, b) in dst.iter_mut().zip(src.chunks_exact(2)) {
            *d = f16::from_le_bytes([b[0], b[1]]).to_f32();
        }
        normalize(dst);
        if stored_f16 {
            dst.iter_mut().for_each(|x| *x = f16::from_f32(*x).to_f32());
        }
    }
    drop(bytes);
    let mut params = CliParams::thesis(b_max, routing, signal);
    params.threads = std::env::var("CLI_THREADS").map_or(8, |v| v.parse().unwrap());
    // CLI_SEED (default 42, spec §6): only for descriptive seed-variability diagnostics.
    params.seed = std::env::var("CLI_SEED").map_or(42, |v| v.parse().unwrap());
    // CLI_REPLAY: "v3" (default, 2% of live) or "v2" (⌊n_init / 20⌋, the rule of the first centroid control).
    params.replay_permille = match std::env::var("CLI_REPLAY").as_deref().unwrap_or("v3") {
        "v3" => Some(20),
        "v2" => None,
        r => panic!("CLI_REPLAY {r}"),
    };
    let mut rows = std::fs::File::create(out.join("rows.jsonl")).unwrap();
    let mut log = std::fs::File::create(out.join("batches.jsonl")).unwrap();
    let mut core: Option<CliCore<SliceVectors>> = None;
    for (t, (ins, del)) in streams.iter().enumerate() {
        let started = std::time::Instant::now();
        let rec = match core.as_mut() {
            None => {
                assert!(del.is_empty(), "batch 0 has no deletes");
                let (c, rec) = CliCore::build(params.clone(), DIM, SliceVectors { data: &vectors, dim: DIM }, max_id + 1, ins).unwrap();
                core = Some(c);
                rec
            }
            Some(c) => {
                c.insert(ins);
                c.delete(del);
                c.maintain().unwrap()
            }
        };
        let c = core.as_ref().unwrap();
        let eval_started = std::time::Instant::now();
        let read_u64 = |p: &str| -> Vec<u64> {
            std::fs::read(plan_dir.join(p)).unwrap().chunks_exact(8).map(|b| u64::from_le_bytes(b.try_into().unwrap())).collect()
        };
        for set in &sets {
            let spec = &batches[t]["sets"][set];
            let qn = spec["n"].as_u64().unwrap() as usize;
            let qbytes = std::fs::read(plan_dir.join(spec["queries"].as_str().unwrap())).unwrap();
            let gold = read_u64(spec["gold"].as_str().unwrap());
            let ties: Option<Vec<std::collections::HashSet<u64>>> = spec["tie"].as_str().map(|tie| {
                let (ids, off) = (read_u64(tie), read_u64(spec["tie_offsets"].as_str().unwrap()));
                assert_eq!(off.len(), qn + 1, "{set}: tie offsets");
                off.windows(2).map(|w| ids[w[0] as usize..w[1] as usize].iter().copied().collect()).collect()
            });
            for q in 0..qn {
                let mut query: Vec<f32> = qbytes[q * DIM * 4..(q + 1) * DIM * 4]
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                    .collect();
                normalize(&mut query);
                let g: std::collections::HashSet<u64> = gold[q * K..(q + 1) * K].iter().copied().collect();
                for ((scored, top), budget) in c.search(&query, &BUDGETS, K).into_iter().zip(BUDGETS) {
                    let hit = top.iter().filter(|&&id| g.contains(&(id as u64))).count();
                    let g1 = ties.as_ref().map(|t| {
                        let mut seen = std::collections::HashSet::new();
                        top.iter().take(K).filter(|&&id| t[q].contains(&(id as u64)) && seen.insert(id)).count().min(K)
                    });
                    writeln!(rows, "{}", serde_json::json!({"batch": t, "set": set, "query": q, "budget": budget,
                        "scored": scored, "recall30": hit, "recall30_g1": g1})).unwrap();
                }
            }
        }
        let record = serde_json::json!({"batch": t, "routing": format!("{routing:?}"), "signal": format!("{signal:?}"),
            "b_max": b_max, "stored_f16": stored_f16, "live": c.census().iter().sum::<usize>(), "replay_permille": params.replay_permille, "maintenance": rec, "buckets": c.buckets(), "batch_seconds": started.elapsed().as_secs_f64(),
            "eval_seconds": eval_started.elapsed().as_secs_f64()});
        writeln!(log, "{record}").unwrap();
        println!("CLI_BATCH {record}");
    }
}

/// 2026-12-08 (insert speed): upserts placed in batches (any batch size, any thread count) leave a CLI state
/// byte-identical to placing each upsert at once (snapshots compared with the stored thread count set equal), for MLP and centroid routing, through build, upserts, re-upserts,
/// deletes and maintenance; searches while upserts are still queued return what they return after placement.
#[test]
fn cli_batched_placement_is_bit_identical() {
    use segment::index::lmi_index::cli_core::set_pending_max;
    let _scope = ambient::test_guard();
    let dim = 16;
    let n = 5_000usize;
    let mut x: u64 = 0x1234_5678_9ABC_DEF1;
    let mut vectors = vec![0f32; (n + 1) * dim];
    for id in 1..=n {
        let drift = id as f32 / n as f32;
        for j in 0..dim {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let noise = (x % 2001) as f32 / 1000.0 - 1.0;
            vectors[id * dim + j] = noise + if j == 0 { 2.0 * (1.0 - drift) } else if j == 1 { 2.0 * drift } else { 0.0 };
        }
        normalize(&mut vectors[id * dim..(id + 1) * dim]);
    }
    let queries: Vec<Vec<f32>> = (0..8).map(|i| vectors[(97 + 613 * i) * dim..(98 + 613 * i) * dim].to_vec()).collect();
    for routing in [RoutingKind::Mlp, RoutingKind::Centroid] {
        let run = |pending_max: usize, threads: usize| {
            set_pending_max(pending_max);
            let mut params = CliParams::thesis(100, routing, DriftSignal::Entropy);
            params.build_epochs = 3;
            params.finetune_epochs = 2;
            params.threads = threads;
            let init: Vec<u32> = (1..=1_000).collect();
            let (mut core, _) = CliCore::build(params, dim, SliceVectors { data: &vectors, dim }, n + 1, &init).unwrap();
            let mut log = Vec::new();
            for batch in 0..4u32 {
                for id in 1_001 + batch * 1_000..=2_000 + batch * 1_000 {
                    core.upsert(id, true);
                }
                // Re-upserts (an update is a delete then an insert) of placed and of still-queued ids.
                core.upsert(5 + batch, true);
                core.upsert(1_995 + batch * 1_000, true);
                // Searches and a snapshot while upserts may still be queued.
                for q in &queries {
                    log.push(serde_json::to_string(&core.search(q, &[50, 300, usize::MAX], 10)).unwrap());
                }
                log.push(format!("{:?}", core.census()));
                let mid = core.snapshot().with_threads(0).to_bytes().unwrap();
                if batch == 1 {
                    let gone: Vec<u32> = (1..=2_000).filter(|id| id % 5 == 0).collect();
                    core.delete(&gone);
                }
                core.maintain().unwrap();
                log.push(format!("{}", mid.len()));
                log.push(format!("{:x}", mid.iter().fold(0u64, |h, &b| h.wrapping_mul(0x100_0000_01B3) ^ b as u64)));
            }
            (core.snapshot().with_threads(0).to_bytes().unwrap(), log)
        };
        let one_by_one = run(1, 1);
        for (pending_max, threads) in [(7, 4), (1024, 4), (1024, 1), (7, 1)] {
            let batched = run(pending_max, threads);
            assert!(one_by_one.1 == batched.1, "{routing:?} {pending_max}/{threads}: searches, censuses or snapshots differ");
            assert!(one_by_one.0 == batched.0, "{routing:?} {pending_max}/{threads}: final CLI state differs");
        }
        set_pending_max(1024);
    }
}
