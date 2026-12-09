# A14.3 distributed scale for the CLI arms, results (Qdrant multi-node cluster)

**Status: DRAFT SKELETON (2026-12-08). No values.** Written before the A14.3 analysis exists, so that the document's
shape is fixed before any number is read. Every `—` is filled only from the analysis output after the two-analyzer
agreement (A9.6d: 1e-9 relative on every value, identical decisions). Nothing here is a result.

- **Protocol.** [PREREGISTRATION.md](../PREREGISTRATION.md) §A14, A14.3 (frozen 2026-12-06), A14.6 (recovered runs and
  a resumed part, 2026-12-08), with A10.3, A10.3a (nodes shared, per-job ports) and A10.3b (96 GB and 8 CPUs per node;
  the 17 runs still queued on 7 Dec were lowered to 48 GB per node, author's decision, recorded in the manifest).
  Estimator `../analyze_final.py` unchanged, with the C1 exact 0.90 rule; analysis `../a10/a14_3_analyze.py`.
- **Design.** As A10.3 (`RESULTS_A10_DISTRIBUTED.md`): a real Qdrant cluster on S PBS nodes, S ∈ {1, 2, 4}, one shard
  per node, queries to node 1. Arms CLI (MLP routing) and C-CLI (centroid routing), collection-level CLI with b_max 500,
  one maintenance step per plan batch on every shard, awaited before evaluation. HNSW (m = 16) from A10.3, unchanged.
  The primary W1 plan (insert-only, 100K + 20 × 45K, seed 20261201), test panel (1,000 queries), batches 1–20.
- **Measures.** Work = `dli_scored` summed over shards. Latency = median client latency over REST at the W@0.90 grid
  point. R(X, Y) = mean_t X / mean_t Y, paired batch-stratified query bootstrap (10,000 resamples, seed 20261204,
  restarted per comparison), §5.2 rule with A2. Latency rows against HNSW are decisions only if every part of both arms
  ran on AMD EPYC 7543 (A14.3); otherwise "descriptive (CPU model differs)".

## 0. Jobs, gates and analysis
- **Feasibility gate (A14.3):** passed (26347786/89; reruns of 26334163/64, which lacked a scratch directory): 24,192 of
  24,192 rows equal to the in-process 2-shard reference, CLI and C-CLI.
- **Run jobs** (manifest `../a10/PBS_MANIFEST.json`): per arm, S = 1 in eight 125-query parts, S = 2 in eight 125-query
  parts, S = 4 in four 250-query parts; every part replays the full stream and times only its query range.
  - 26364108 died before its script ran (no data); rerun as 26366195.
  - Two runs died in the same second during the MetaCentrum DNS outage of 2026-12-07 ("Temporary failure in name
    resolution" in the driver; one after 10 of 21 batches, one before any); the A10.3 driver had no resume then, so
    both were rerun in full as 26379178/79.
  - **Recovered (A14.6):** six S = 2 runs (26364120, 26364122, 26364123, 26364136, 26364137, 26364139) measured all 21
    batches and passed their in-job gates, then hung in the persist phase; admitted with post-hoc checksums
    (`RECOVERY.json`).
  - **Partial and resumed (A14.6):** 26364119 (CLI, S = 2, queries 375:500) admitted for batches 0–16; batches 17–20
    from the resumed part 26394660 (complete 2026-12-09, gates pass, EPYC 7543, same binary).
  - CPU model of every node: — (the dry-run of the input list found EPYC 7543 on every admitted run so far)
- **Input list:** `../a10/a14_3_inputs.json` (commit `37ff3729c`; sha256
  `50a5fdfd056791895115fb1d3f5bef128a37876f878cded6df192f1fcf182d9b`; 41 runs, every node AMD EPYC 7543).
  **Analysis:** job 26412201 (2026-12-09; admission 41/41 with the A14.6 rule), output `A14_3.json` sha256
  `afce003c44b46df78ce36dd47107ba65fb43c99737c7fb5d2e965be93d7022bd`, on MetaCentrum under
  `a10-20261202/analysis/a14-3-37ff3729ca47-26412201…/`. Values are not read until the independent check agrees.
- **Independent check:** PostgreSQL side, job — , — numeric checks, maximum relative difference — , decision mismatches — .

## 1. Family D-CLI (16; R [95% CI], decision)
| Comparison | Work | Latency |
|---|---|---|
| CLI S = 2 / S = 1 | — | — |
| CLI S = 4 / S = 1 | — | — |
| C-CLI S = 2 / S = 1 | — | — |
| C-CLI S = 4 / S = 1 | — | — |
| CLI / HNSW at S = 2 | — | — |
| CLI / HNSW at S = 4 | — | — |
| C-CLI / HNSW at S = 2 | — | — |
| C-CLI / HNSW at S = 4 | — | — |

Decisions: — . Bonferroni intervals are in `A14_3.json`.

## 2. Per arm (descriptive)
Mean over batches 1–20 of the per-batch value at the W@0.90 grid point.

| Arm | S | Work (vectors scored, all shards) | Latency (ms, client, median per batch) |
|---|---:|---:|---:|
| CLI | 1 | — | — |
| CLI | 2 | — | — |
| CLI | 4 | — | — |
| C-CLI | 1 | — | — |
| C-CLI | 2 | — | — |
| C-CLI | 4 | — | — |
| HNSW (A10.3) | 1 / 2 / 4 | 8,354 / 16,350 / 26,890 † | 3.31 / 3.61 / 3.62 |
| DLI-best (A10.3, for reference) | 1 / 2 / 4 | 16,830 / 36,870 / 43,130 | 33.2 / 36.2 / 21.5 |

† `upper_bound` (A2), as in `RESULTS_A10_DISTRIBUTED.md`. The A10.3 rows are copied from that released document.

## 3. What the results show
— (written after agreement; compare with A10.3's DLI-best pattern: work growth with S, latency following work per
shard, and the gap to HNSW).

## 4. Limits (what it may claim)
- One corpus at 1M, one workload (insert-only W1), one seed; S ≤ 4; S = 8 not run.
- Latency is client-side over REST on possibly shared nodes (A10.3a); co-location caveat as A10.3.
- **Recovered and resumed parts (A14.6):** rows of different parts come from separate runs of the same stream; six
  parts were checksummed after the job; one (arm, S, query range) joins two runs at batch 17.
- The 48 GB per node deviation for the 17 runs queued on 7 Dec (A10.3b); memory did not limit any run — (confirm from
  peak RSS before release).
- Descriptive only beyond Family D-CLI; nothing changes A10.3's frozen decisions.
