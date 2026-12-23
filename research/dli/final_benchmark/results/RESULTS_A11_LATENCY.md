# A11 production-path latency, results (Qdrant)

> **DLI-best latency corrected on 2026-12-23 ([PREREGISTRATION.md](../PREREGISTRATION.md) A17, [dated note](../protocol/DLI_TOPK_RERUN_2026-12-22.md)).** The first
> runs built a full hit for every scored vector (`materialize_topk: false`), which made DLI-best 4.8 times (W1) and 2.9 times (W2) slower than it is. Its four parts were
> rerun with the top 30 only (26702719-22). The superseded values stay beside the corrected ones. **Withdrawn: "C-CLI is the fastest learned arm".** DLI-best is.
> - The setting changed only the time: all 378,000 rows per workload have the same work and G1 recall as before.
> - **Two analyzers agree** on the corrected A11 and A14.1 values: 593 checks, at most 2.1e-14 relative ([compare.json](../derived/a11_topk/compare.json)). Each side committed its hashes before opening the other's
>   (`0edac3b47` here, `66d64258c` there). Analysis job 26716316; it also reproduced the first release's `A11.json` byte for byte from the old list.
> - **To disclose:** DLI-best now runs another binary than the other arms (`adb4c2c81` against `60b92b43e`), on the same CPU models as before. The error was found after the first results had been read.

**Status: COMPLETE (2026-12-05; DLI-best latency corrected 2026-12-23), descriptive.** The agreement below is that of the first release. Cross-checked independently (A9.6d): the PostgreSQL-side agent
recomputed every value from the kept rows with its own code. All 66 numerical values (R and both 95% and Bonferroni
CI endpoints of the 10 comparisons, and the 8 per-arm descriptive means) agree to 2.1e-14 relative, and all 400
per-batch X/Y medians are equal exactly (PostgreSQL repo `d62ea28`, `docs/research/A11_INDEPENDENT_REVIEW_2026-12-05.md`;
jobs 26296303 and 26296437). Its two earlier attempts are disclosed there: 26295993 stopped on an input field
before reading rows; 26296022 disagreed (it selected HNSW's exact-search audit row as a knob and reported grid-point
work as W@0.90); each correction is tied to a frozen clause, not to this output.
- **Protocol.** [PREREGISTRATION.md](../PREREGISTRATION.md) §A11 (frozen 2026-12-03, before any A11 run); estimator
  `../analyze_final.py` unchanged, with the C1 exact 0.90 comparison (analysis commit `0c625c7ae`).
- **What is measured.** Single-query latency of `Collection::search` (one untimed warm pass, then a timed pass) for
  every arm on the same path: CLI and C-CLI (collection-level CLI, Stage C), DLI-best (server DLI path) and HNSW
  m = 16. W1 and W2 primary plans, seed 20261201, test panels, 1 + 20 batches.
- **Estimand.** Per batch t ≥ 1, the median timed latency at the arm's first grid point whose full-panel mean G1
  Recall@30 reaches 0.90; R = mean_t latency_X / mean_t latency_Y; paired batch-stratified query bootstrap, 10,000
  resamples, seed 20261204, restarted per comparison. No decision family.

## 0. Jobs and gates
- **22 run jobs, all complete (2026-12-03 14:55 UTC to 2026-12-05 03:47 UTC):**
  - W2 DLI-best 26258522, W2 HNSW 26258523, W1 HNSW 26270280 (whole panel);
  - W2 CLI 26269957/59/60 and W2 C-CLI 26269961–63 (three query ranges each), which replace 26258520/21. Those two
    hit their 16 h walltime at 12 and 11 of 21 batches (recorded);
  - W1 CLI 26270267–71 and W1 C-CLI 26270272–76 (five ranges each), W1 DLI-best 26270277–79 (three ranges).
- **Every part replays the full write and maintenance stream** and times only its query range. The parts are merged
  per batch before the knob is chosen, so the choice uses the full 1,000-query panel.
- **Admission:** analysis job 26295335 (2026-12-05) re-gated all 22 runs (ledger, completeness, known answer) on
  the published plans: 22 of 22 pass. Output `$ROOT/a10-20261202/analysis/a11-0c625c7aeb36-26295335*/A11.json`
  (sha256 `30f48a39…fe63`). Every comparison attains all 20 eligible batches.
- **Rows equal to A8 Stage B (registered, "reported, not gated"):** computed by job 26296497 (`a11_gates.py --a8`
  on the 16 CLI and C-CLI parts; the analysis job had not passed `--a8`) and recounted independently by the
  PostgreSQL side (26301355, after 26296632 failed before reading rows): the four totals agree exactly. See §2a.

## 1. Latency ratios
| Workload | X / Y | R | 95% CI | Superseded (first release) |
|---|---|---:|---|---|
| W1 | CLI / DLI-best | **5.570** | [5.539, 5.601] | 1.154 [1.145, 1.165] |
| W1 | CLI / HNSW | 46.39 | [46.22, 46.51] | |
| W1 | C-CLI / DLI-best | **1.843** | [1.833, 1.862] | 0.382 [0.379, 0.387] |
| W1 | C-CLI / HNSW | 15.35 | [15.31, 15.47] | |
| W1 | C-CLI / CLI | 0.331 | [0.330, 0.334] | |
| W2 | CLI / DLI-best | **4.688** | [4.652, 4.745] | 1.631 [1.620, 1.650] |
| W2 | CLI / HNSW | 21.71 | [21.54, 21.96] | |
| W2 | C-CLI / DLI-best | **2.593** | [2.581, 2.605] | 0.902 [0.900, 0.904] |
| W2 | C-CLI / HNSW | 12.01 | [11.96, 12.05] | |
| W2 | C-CLI / CLI | 0.553 | [0.547, 0.557] | |

Full precision is in [`A11_topk.json`](../derived/a11_topk/A11_topk.json).

## 2. Per arm (descriptive)
Mean over batches 1–20 of the per-batch median latency at the W@0.90 grid point, and mean interpolated W@0.90.

| Workload | Arm | Mean latency (ms) | Mean W@0.90 (scored vectors) | CPU models of its parts (AMD EPYC) |
|---|---|---:|---:|---|
| W1 | HNSW | 0.652 | not recorded | 9555 |
| W1 | C-CLI | 10.01 | 4,880 | 9554 ×2, 9555 ×3 |
| W1 | DLI-best | **5.43** (superseded: 26.21) | 16,829 | 9555 ×3 |
| W1 | CLI | 30.26 | 12,172 | 9554 ×5 |
| W2 | HNSW | 0.657 | not recorded | 9554 |
| W2 | C-CLI | 7.89 | 3,433 | 7543, 9554, 9454 |
| W2 | DLI-best | **3.04** (superseded: 8.75) | 7,339 | 9454 |
| W2 | CLI | 14.27 | 5,732 | 9474F ×2, 9554 |

HNSW's work counter (`scoring_work_snapshot`) reads zero on this path in every A11 run: the counter was not
available there, so its W is missing, not zero.

## 2a. Rows equal to A8 Stage B (descriptive)
Rows are (batch, query, budget) over batches 0–20 of the test panel; work = scored vectors, recall = G1 hits.

| Workload | Arm | Shared rows | Equal work | Equal recall | Equal in both |
|---|---|---:|---:|---:|---:|
| W1 | CLI | 378,000 | 378,000 | 378,000 | 378,000 (100%) |
| W1 | C-CLI | 378,000 | 378,000 | 378,000 | 378,000 (100%) |
| W2 | CLI | 378,000 | 118,341 | 295,275 | 118,071 (31.2%) |
| W2 | C-CLI | 378,000 | 378,000 | 378,000 | 378,000 (100%) |

- Three of the four (workload, arm) pairs reproduce A8 row for row on the production path.
- **W2 CLI does not:** about two thirds of its rows differ in work, and 22% in recall. The cause is not established.
  A8's W2 CLI ran on an AMD EPYC 7513 and A11's parts on 9474F and 9554; C-CLI, which uses the same buckets with
  centroid routing, matches fully on W2. A plausible candidate, not tested, is the MLP router's floating-point
  results differing between CPU generations near routing ties, which W2's deletes would make cumulative. A11's
  latency ratios do not depend on this item.

## 3. What the results show
*Rewritten 2026-12-23 with the corrected DLI-best latency.*
- **HNSW is the fastest arm on Qdrant's production path.** It is 12-46× faster than CLI and C-CLI (lowest: C-CLI on W2, 12.0; highest: CLI on W1, 46.4). From the means in §2 it is 8.3× (W1) and 4.6× (W2) faster than DLI-best;
  that pair is not a registered ratio, so it has no interval. HNSW's latency is about 0.65 ms on both workloads, in line with the memory study (A10.2, 0.68 ms in memory).
- **DLI-best is the fastest learned arm.** C-CLI takes 1.84× (W1) and 2.59× (W2) its time, CLI 5.57× and 4.69×.
- **Less work does not mean less time.** C-CLI scores the fewest vectors (4,880 and 3,433, against 16,829 and 7,339 for DLI-best) and is still slower. From the means in §2, CLI spends about 2.5 µs per scored vector, C-CLI 2.1-2.3 and
  DLI-best 0.3-0.4. A11 does not time routing separately, so where the difference comes from is not measured here.
- **C-CLI is 3.0× (W1) and 1.8× (W2) faster than CLI.** The buckets are the same; only the routing differs, nearest centroid against MLP.
- **DLI-best's latency still varies between batches.** W1: 2.9 to 8.3 ms, with no trend (superseded: 10.6 to 41.8). W2 alternates: about 2.1-2.3 ms in odd batches and 3.6-4.0 ms in even ones. The cause is not established.

## 4. Limits (what it may claim)
- **Descriptive, one host class.** Arms and parts ran on five AMD EPYC models (7543, 9454, 9474F, 9554, 9555) and A11
  does not normalise host speed. The CIs cover query sampling only, not host or batch variation. The W2 C-CLI / DLI-best
  ratio also mixes hosts (C-CLI on 7543, 9454 and 9554; DLI-best on 9454). The 12–46× gap between HNSW and the CLI arms is far beyond a host difference.
- **Single-thread request latency only**; concurrency and write throughput are not measured (§A11).
- **One corpus** (SISAP23 LAION 1M), two workloads, one seed.
- **HNSW's work is missing** (§2), so A11 gives no work comparison against HNSW; the primary does.
