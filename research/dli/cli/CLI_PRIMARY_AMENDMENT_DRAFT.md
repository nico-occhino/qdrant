# Draft: final-benchmark amendment A8, the CLI arms enter the primary

**Status: DRAFT (2026-11-29), for the author to freeze.** This would be recorded in
`research/dli/final_benchmark/PREREGISTRATION.md` as A8, once the Stage B equivalence gate
(`CLI_PILOT_PREREGISTRATION.md` §10) has passed. No CLI primary job exists.

## A8.1 Arms
| Arm | Algorithm | b_max | Status |
|---|---|---|---|
| **CLI** | spec v3 (MLP, entropy and growth triggers, DEDRIFT, replay ⌊0.02 · live⌋) | 500 (pilot §8) | the §3.6 arm |
| **CLI-I** | CLI with the frozen 8× imbalance trigger in place of entropy (spec §5) | 500 | the §3.6 variant |
| **C-CLI** | centroid-routed CLI (shared-spec addendum C1) | 500 (pilot §9) | exploratory, labelled as such |

- **The implementation.** Stage B (`lib/segment/src/index/lmi_index/cli_host.rs`): CLI hosted in the LMI shell of a
  Qdrant appendable Float16 Cosine segment, driven by `tests/cli_stage_b.rs`.
- **The declared limit.** The harness drives one segment directly. Qdrant's collection, WAL and optimizer layers are
  not exercised; WAL safety rests on the idempotent `upsert` and on the segment-level gates G2, G3 and G4.

## A8.2 Runs
- **Plans and panels.** The primary plans and test panels already used by the other arms: W1, W2 and W3 on seeds
  20261201 and 20261205, and W4 and W5 on seed 20261201 (A6). That is 8 (workload, seed) × 3 arms = 24 jobs.
- **Walltime.** Each job is at most 24 h (the author's rule of 2026-11-29, see A7.3). From the local Stage B smoke
  (about 25 s of maintenance per batch, and evaluation scaling with 1,000-query panels), W1, W2, W4 and W5 project
  to about 2–4 h and W3 to about 6–8 h.
  - **The requests:** 12 h, and 24 h for W3.
  - **If a W3 job projects past 24 h** at its first 5 batches, it is resumed in a second window from its flushed
    segment (G3 reload), not extended.
- **Grid.** The same budget grid as the other arms, plus 2,000,000 (gate only). The metric is G1 recall.

## A8.3 Estimands
- **Primary.** R(CLI, Y) = mean_t W_CLI(t) / mean_t W_Y(t) for Y ∈ {E1, DLI-best, S-LMI, IVF, HNSW}, from the §5
  batch-stratified paired query bootstrap (10,000 resamples, seed 20261204). Verdicts follow Family B (better,
  equivalent, worse), with replication across the two seeds for W1–W3.
- **Variants.** R(CLI-I, CLI) and R(C-CLI, CLI) on the same footing. C-CLI is exploratory.
- **Latency.** CLI's search runs through the Stage B harness, not the other arms' timed in-process path. Its timings
  are therefore not comparable, and the CLI comparisons are **work-only**; this is declared.
- **The §7 record** per batch: path, triggers, buckets, L_route, fine-tune seconds and reload checks.

## A8.4 Gates per job
- **Inputs.** The plan's file hashes, and the corpus prefix SHA-256.
- **Unit tests in the job:** `cli_core_synthetic_loop`, `cli_core_snapshot_restore_twin`, and the segment gates
  (`cli_stage_b_segment_gates`, `cli_stage_b_concurrent_search_sees_one_generation`).
- **During the run.** G2 (`check_membership`) inside every maintenance; the reload identity at batches 1, 10 and 20.
- **After the run.** Completeness; the G1 known answer ≥ 0.999 at the exhaustive budget on every batch and panel;
  and monotone mean work.
- **Failures.** A failed gate is reported, never silently rerun.

## A8.5 Precondition
The Stage B equivalence gate (§10) must pass on seed 20261202 W1. If it fails, the CLI arms are reported from
Stage A on the same plans instead, with that limit stated.
