# A11 production-path latency, results (Qdrant)

> **DLI-best latency is being rerun (2026-12-22). Do not cite it from this page.** The runs behind it had a configuration error
> (`materialize_topk: false`: the search built a full hit for every scored vector, not only the 30 results), which made DLI-best
> slower than it is; a local test showed about 4-5x. [PREREGISTRATION.md](../PREREGISTRATION.md) A17,
> [dated note](../protocol/DLI_TOPK_RERUN_2026-12-22.md).
> **Affected:** the CLI / DLI-best and C-CLI / DLI-best ratios (§1), DLI-best's latency (§2), and what §3 says about DLI-best's speed, its swings between batches, "less work does not mean less time", C-CLI being the fastest learned arm, and "12–46×" as far as it covers DLI-best (its bounds come from C-CLI and CLI).
> **Not affected:** work and recall; every CLI, C-CLI and HNSW value and the ratios among them.

**Status: COMPLETE (2026-12-05), descriptive.** Cross-checked independently (A9.6d): the PostgreSQL-side agent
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
| Workload | X / Y | R | 95% CI |
|---|---|---:|---|
| W1 | CLI / DLI-best | 1.154 | [1.145, 1.165] |
| W1 | CLI / HNSW | 46.39 | [46.22, 46.51] |
| W1 | C-CLI / DLI-best | 0.382 | [0.379, 0.387] |
| W1 | C-CLI / HNSW | 15.35 | [15.31, 15.47] |
| W1 | C-CLI / CLI | 0.331 | [0.330, 0.334] |
| W2 | CLI / DLI-best | 1.631 | [1.620, 1.650] |
| W2 | CLI / HNSW | 21.71 | [21.54, 21.96] |
| W2 | C-CLI / DLI-best | 0.902 | [0.900, 0.904] |
| W2 | C-CLI / HNSW | 12.01 | [11.96, 12.05] |
| W2 | C-CLI / CLI | 0.553 | [0.547, 0.557] |

Full precision and Bonferroni intervals are in `A11.json`.

## 2. Per arm (descriptive)
Mean over batches 1–20 of the per-batch median latency at the W@0.90 grid point, and mean interpolated W@0.90.

| Workload | Arm | Mean latency (ms) | Mean W@0.90 (scored vectors) | CPU models of its parts (AMD EPYC) |
|---|---|---:|---:|---|
| W1 | HNSW | 0.652 | not recorded | 9555 |
| W1 | C-CLI | 10.01 | 4,880 | 9554 ×2, 9555 ×3 |
| W1 | DLI-best | 26.21 | 16,829 | 9555 ×3 |
| W1 | CLI | 30.26 | 12,172 | 9554 ×5 |
| W2 | HNSW | 0.657 | not recorded | 9554 |
| W2 | C-CLI | 7.89 | 3,433 | 7543, 9554, 9454 |
| W2 | DLI-best | 8.75 | 7,339 | 9454 |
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
- **HNSW is 12–46× faster than every learned arm on Qdrant's production path** (lowest: C-CLI / HNSW on W2, 12.0;
  highest: CLI / HNSW on W1, 46.4). Its latency is about 0.65 ms on both workloads. This agrees with the memory study
  (A10.2, HNSW warm p50 0.68 ms in memory) and with the static campaign of November (27× at recall 0.95).
- **Less work does not mean less time.** CLI scores fewer vectors than DLI-best at W@0.90 (12,172 against 16,829 on
  W1; 5,732 against 7,339 on W2) and is still slower (R 1.15 and 1.63). From the means in §2, CLI spends about
  2.5 µs per scored vector on both workloads and DLI-best 1.6 (W1) and 1.2 (W2) µs (ratios of the means). A11 does
  not time CLI's routing separately. The excess is consistent with A8's finding that CLI's MLP router is its main
  cost in Qdrant, and with C-CLI (same buckets, centroid routing) being much faster.
- **C-CLI is the fastest learned arm.** Routing by nearest centroid over the same buckets makes it 3.0× (W1) and
  1.8× (W2) faster than CLI and 2.6× faster than DLI-best on W1. On W2 it is only 10% faster than DLI-best
  (R 0.90), although it scores less than half the vectors (3,433 against 7,339): part of each query's latency does
  not scale with work.
- **DLI-best's latency varies strongly between batches; the CLI arms' does not.**
  - W1 DLI-best: 10.6 to 41.8 ms per batch, with no trend.
  - W2 DLI-best alternates: about 6.2–7.1 ms in odd batches and 10.4–13.0 ms in even ones.
  - CLI rises in steps (W1: about 19, then 28, then 41 ms), and C-CLI stays within 7.5–13.7 ms.
  - The settled snapshot of A10.2 (end of W1, in memory) gave DLI-best a warm p50 of 5.85 ms. A11's W1 batch 20 gives
    32.8 ms.
  - So most of DLI-best's production latency here depends on the collection's state at query time, not on the
    learned route's work. A11 does not establish the cause. Candidates, not tested:
    - segments not yet indexed and searched exhaustively (A10.1 found such plain segments on W1);
    - maintenance running concurrently;
    - host differences.

## 4. Limits (what it may claim)
- **Descriptive, one host class.** Arms and parts ran on five AMD EPYC models (7543, 9454, 9474F, 9554, 9555) and A11
  does not normalise host speed. The CIs cover query sampling only, not host or batch variation. Ratios near 1
  (W2 C-CLI / DLI-best) are within what a host difference can move. The 12–46× gap to HNSW is not.
- **Single-thread request latency only**; concurrency and write throughput are not measured (§A11).
- **One corpus** (SISAP23 LAION 1M), two workloads, one seed.
- **HNSW's work is missing** (§2), so A11 gives no work comparison against HNSW; the primary does.
