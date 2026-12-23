# A14.3 distributed scale for the CLI arms, results (Qdrant multi-node cluster)

> **DLI-best latency is being rerun (2026-12-22). Do not cite it from this page.** The runs behind it had a configuration error
> (`materialize_topk: false`: the search built a full hit for every scored vector, not only the 30 results), which made DLI-best
> slower than it is; a local test showed about 4-5x. [PREREGISTRATION.md](../PREREGISTRATION.md) A17,
> [dated note](../protocol/DLI_TOPK_RERUN_2026-12-22.md).
> **Affected:** only the DLI-best reference row's latency (§2) and the sentences of §3 comparing latency with DLI-best.
> **Not affected:** all 16 Family D-CLI rows and decisions; every work value.

**Status: COMPLETE (2026-12-09).** Analysis agreed by two independent analyzers (A9.6d): the PostgreSQL side's analyzer
(job 26413368) admitted the same 41 runs with its own admission script and recomputed all 16 Family D-CLI rows:
720 numeric values (R, ordinary and Bonferroni interval endpoints, per-batch X and Y) within 1e-9 relative, maximum
difference 4.0e-14, and 688 labels (value kinds, batches, attained counts, decisions) identical. Its output hashes were
committed before it opened Qdrant's (PostgreSQL repository `docs/research/a14_independent/README.md`, commits `2829d6b`
and `039325c`). One attempt on each side.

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
  ran on AMD EPYC 7543 (A14.3); they all did.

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
    from the resumed part 26394660 (complete 2026-12-09, gates pass, same server binary, source key
    `33abc73e2175425c9a6962e9`).
  - **Every node of every admitted run was an AMD EPYC 7543** (`a14_3_inputs.json`, `cpu` per run; `cpus` in
    `A14_3.json`), so the latency rows against HNSW are decisions.
- **Input list:** `../a10/a14_3_inputs.json` (commit `37ff3729c`; sha256
  `50a5fdfd056791895115fb1d3f5bef128a37876f878cded6df192f1fcf182d9b`; 41 runs).
  **Analysis:** job 26412201 (2026-12-09), admission 41 of 41 with the A14.6 rule (checksums, and gates on each part's
  query and batch range); output `A14_3.json`, sha256 `afce003c44b46df78ce36dd47107ba65fb43c99737c7fb5d2e965be93d7022bd`
  (copy: `../derived/a14_3.json`). All 16 comparisons attain all 20 batches with no resample failing to reach 0.90.

## 1. Family D-CLI (16; R [95% CI], decision)
| Comparison | Work | Latency |
|---|---|---|
| CLI S = 2 / S = 1 | 1.405 [1.384, 1.428] **worse** | 0.771 [0.769, 0.773] **better** |
| CLI S = 4 / S = 1 | 2.015 [1.983, 2.052] **worse** | 0.576 [0.575, 0.578] **better** |
| C-CLI S = 2 / S = 1 | 1.523 [1.505, 1.543] **worse** | 0.824 [0.822, 0.826] **better** |
| C-CLI S = 4 / S = 1 | 2.466 [2.429, 2.495] **worse** | 0.795 [0.793, 0.797] **better** |
| CLI / HNSW at S = 2 | 0.999 [0.978, 1.022] not decidable (upper bound) | 7.150 [7.136, 7.165] **worse** |
| CLI / HNSW at S = 4 | 0.871 [0.854, 0.892] not decidable (upper bound) | 5.320 [5.302, 5.335] **worse** |
| C-CLI / HNSW at S = 2 | 0.455 [0.447, 0.464] not decidable (upper bound) | 3.717 [3.709, 3.727] **worse** |
| C-CLI / HNSW at S = 4 | 0.448 [0.440, 0.455] not decidable (upper bound) | 3.574 [3.561, 3.584] **worse** |

Decisions: 8 worse, 4 better, 4 not decidable (upper bound). Bonferroni intervals are in `A14_3.json`. The work rows
against HNSW are not decidable because HNSW's W@0.90 is an upper bound in every batch (its smallest ef already reaches
0.90, A2): its true work is lower, so a ratio below 1 cannot be read as "the CLI arm scores fewer vectors".

## 2. Per arm (descriptive)
Mean over batches 1–20 of the per-batch value at the W@0.90 grid point. The CLI rows are the means of the per-batch
values in `A14_3.json` (the numerator and denominator of R; agreed by both analyzers per batch). The HNSW S = 2 and
S = 4 means from the same file (16,353 and 26,888 vectors; 3.607 and 3.623 ms) reproduce the released A10.3 values.

| Arm | S | Work (vectors scored, all shards) | Latency (ms, client, median per batch) |
|---|---:|---:|---:|
| CLI | 1 | 11,623 | 33.44 |
| CLI | 2 | 16,330 | 25.79 |
| CLI | 4 | 23,418 | 19.28 |
| C-CLI | 1 | 4,880 | 16.28 |
| C-CLI | 2 | 7,433 | 13.41 |
| C-CLI | 4 | 12,034 | 12.95 |
| HNSW (A10.3) | 1 / 2 / 4 | 8,354 / 16,350 / 26,890 † | 3.31 / 3.61 / 3.62 |
| DLI-best (A10.3, for reference) | 1 / 2 / 4 | 16,830 / 36,870 / 43,130 | 33.2 / 36.2 / 21.5 |

† `upper_bound` (A2), as in `RESULTS_A10_DISTRIBUTED.md`. The A10.3 rows are copied from that released document.

- **The server path reproduces the in-process benchmark.** C-CLI's work at S = 1 (4,880) equals A11's W1 value on the
  production path (4,880, `RESULTS_A11_LATENCY.md`).

## 3. What the results show
- **Sharding multiplies the CLI arms' work, less than DLI-best's.** At W@0.90 the cluster scores 1.41× (S = 2) and
  2.01× (S = 4) the vectors of one node for CLI, 1.52× and 2.47× for C-CLI, against 2.19× and 2.56× for DLI-best
  (A10.3). Each shard holds its own CLI with its own buckets; reaching the same recall after the merge costs more
  scoring in total than one index over all the data.
- **Unlike DLI-best, both CLI arms get faster with every added node.** Latency falls to 0.77× (S = 2) and 0.58× (S = 4)
  for CLI, 0.82× and 0.80× for C-CLI, all "better"; DLI-best was 9% slower at S = 2 and 35% faster at S = 4. From the
  means in §2 (ratios of means, not a separate estimate): at S = 2 each CLI shard scores about 8,200 vectors against one
  node's 11,600, so the per-shard work, which runs in parallel, falls already at two nodes. C-CLI's gain flattens from
  S = 2 to S = 4 (13.4 to 12.9 ms) while its per-shard work keeps falling (about 3,700 to 3,000), consistent with a
  fixed per-request cost (REST, fan-out, merge and the router) taking over.
- **HNSW stays 3.6–7.2× faster** at S = 2 and 4 (decided on one CPU model). C-CLI was the fastest learned arm on the
  cluster against DLI-best's superseded latency (being rerun, A17; on the single-node path the corrected A11 has DLI-best faster than C-CLI): 3.7× and 3.6× HNSW's latency against CLI's 7.2× and 5.3×, and
  below DLI-best's 10.0× and 5.9× (A10.3).
- **Against HNSW on work, nothing is decided:** HNSW's work is an upper bound in every batch, inflated by each shard's
  unindexed tail (A10.3 §3), so the C-CLI/HNSW ratios of about 0.45 are not evidence that C-CLI scores fewer vectors
  than HNSW's graph.

## 4. Limits (what it may claim)
- One corpus at 1M, one workload (insert-only W1), one seed; S ≤ 4; S = 8 not run.
- Latency is client-side over REST on possibly shared nodes (A10.3a); co-location caveat as A10.3. Ratios within the
  study are comparable (one CPU model, one path); absolute values are not comparable with A11's in-process latencies.
- **Recovered and resumed parts (A14.6):** rows of different parts come from separate runs of the same stream; six
  parts were checksummed after the job; one (arm, S, query range) joins two runs at batch 17. The gates of every part
  passed on its own batch range, and both analyzers admitted all 41 runs.
- The 48 GB per node deviation for the 17 runs queued on 7 Dec (A10.3b): the main runs' measured peak was 4.9–7.9 GB
  per node (manifest), far below either limit.
- Descriptive only beyond Family D-CLI; nothing changes A10.3's frozen decisions.
