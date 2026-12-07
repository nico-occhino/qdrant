# A14.2 memory budget for the CLI arms, results (Qdrant)

**Status: COMPLETE (2026-12-07), descriptive.** Values agreed by two independent analyzers (A9.6d): the PostgreSQL
side's analyzer recomputed all 120 values (F, knob and its recall, B, each job's expected and recorded limit, CPU, peak
RSS, the consistency check, and per pass G1 recall, p50, p95 and major faults) to 1.2e-16 relative. Its first attempt
differed on 36 latency percentiles, only through the percentile estimator; the author fixed the convention
(PREREGISTRATION.md A14.5, the order statistic s[⌊p·n⌋] already used by A10.2), and its rerun agreed
(`../crosschecks/A14_CROSS_CHECK_REQUEST.md`).
- **Protocol.** [PREREGISTRATION.md](../PREREGISTRATION.md) §A14.2 (frozen 2026-12-06): A10.2's design for CLI (MLP
  routing) and C-CLI (centroid routing), the collection-level CLI of A11 (b_max 500, entropy signal, one maintenance
  step per batch). Descriptive only, no decision family.
- **Snapshot.** The end of the primary W1 plan (seed 20261201, batch 20, 1M live points), as each arm's build job left
  it, with the CLI state persisted at the flush.
- **Budgets.** The evaluation job's PBS memory limit (the cgroup limit, page cache included) is B + f·F, f ∈ {1.0, 0.5,
  0.25}, rounded up to MiB (A10.7b). B = 314,380,288 bytes (A10.2's frozen process base; both CLI process bases
  measured below it). F = the snapshot without its WAL: CLI 1,719,578,010 bytes, C-CLI 1,727,926,956 bytes.
- **Measured** at each arm's unlimited-memory W@0.90 knob, recomputed with C1: CLI budget 20,000 (Recall@30 G1
  0.9142), C-CLI budget 7,000 (0.9245). On the 1,000 test queries of batch 20: Recall@30 (G1), p50 and p95 latency
  (order statistic, A14.5) and major page faults per pass, single thread. Pass 1 starts after the snapshot is evicted
  from the page cache (cold); pass 3 is warm.

## 0. Jobs and gates
- **Base and builds** (96 GB): process bases 26334069–70; builds CLI 26334071, C-CLI 26334072.
- **Evaluations** (6): CLI 26347795–97, C-CLI 26347798–800, all on AMD EPYC 9474F nodes (the A10.2 evaluation CPU
  model; A10.2's exception to the 96 GB rule, the cap being the variable).
- **Every evaluation ran under the limit it requested** (`memory-limit.txt`; ceil((B + f·F)/MiB) equals the recorded
  cgroup limit in all six jobs), and **every pass returned the same answers as the build's full-memory replay**
  (3,000 of 3,000 query-passes per job, no mismatch). The cap changes cost, never answers.
- Derived data: [`../derived/a14_2_memory.json`](../derived/a14_2_memory.json) (sha256 `c6a2315c…c306`).

## 1. Recall, latency and page faults per budget
Recall@30 (G1) is the same in every pass and budget for an arm: CLI 0.9142, C-CLI 0.9245.

| Arm | f | Limit (MiB) | Peak RSS (MiB) | p50 / p95 cold, ms | p50 / p95 warm, ms | Major faults per query, warm |
|---|---|---|---|---|---|---|
| CLI | 1.0 | 1,940 | 1,332 | 436.28 / 571.41 | 424.11 / 581.51 | 5,312.5 |
| CLI | 0.5 | 1,120 | 1,115 | 703.39 / 891.75 | 698.71 / 899.51 | 8,925.7 |
| CLI | 0.25 | 710 | 690 | 1,288.48 / 1,436.57 | 1,284.58 / 1,429.72 | 16,265.6 |
| C-CLI | 1.0 | 1,948 | 1,664 | 17.19 / 199.53 | 15.96 / 17.20 | 0.0 |
| C-CLI | 0.5 | 1,124 | 1,091 | 267.87 / 369.55 | 269.98 / 379.37 | 3,382.0 |
| C-CLI | 0.25 | 712 | 525 | 542.83 / 576.12 | 542.86 / 577.60 | 6,917.6 |

Cold = pass 1, warm = pass 3 (pass 2 is in the JSON). Peak RSS for C-CLI f = 1.0 is the job's `memory_passes.json`
record (1,703,880 KiB); its `eval.maxrss.txt` says 1,702,452 KiB (0.08% lower).

## 2. What the table shows
- **C-CLI with its whole index in memory (f = 1.0)** behaves like the in-memory arms of A10.2: no major fault in the
  warm pass, warm p50 15.96 ms; the cold pass pays the loading (p95 199.5 ms).
- **Below the footprint, C-CLI degrades like DLI-best.** Warm p50 270 ms at f = 0.5 and 543 ms at f = 0.25, 17× and
  34× its f = 1.0 value, with about 3,400 and 6,900 major faults per query: of the order of one fault per scored vector
  at the 7,000 budget at f = 0.25, as DLI-best in A10.2.
- **CLI (MLP routing) does not fit in B + F, even at f = 1.0.** Its warm pass takes 5,312 major faults per query and
  its warm p50 is 424 ms. At f = 0.5 and 0.25 it rises to 699 ms and 1,285 ms, with about 8,900 and 16,300 faults per
  query.
- **The answers never change**: memory pressure costs latency only (§0).

## 3. Observations to check before the freeze
- **CLI at f = 1.0 (single analyzer, descriptive).** Without a cap, CLI is far faster at the same knob. The build job
  26334071 (96 GB, same CPU model) timed the same 1,000 queries at budget 20,000: p50 37.1 ms, p95 40.4 ms (its
  `run/batch_20/timed_rows.jsonl`). The f = 1.0 cap is therefore about 11× slower. So CLI needs memory that neither B
  (the process base measured for A10.2) nor F (the snapshot's files) counts. C-CLI at f = 1.0 is close to its own
  uncapped value (15.96 ms against 14.8 ms from its build, 26334072). The cause is not determined. Candidates, not
  tested: memory used by the MLP router's inference at query time, or the CLI state held in anonymous memory as well
  as in the page cache. This comparison is not part of the agreed values.
- **One CPU model for all evaluations** (EPYC 9474F), as A10.2, so the latencies are comparable with A10.2's.

## 4. What it may claim (A10.0)
One corpus (SISAP23 LAION 1M), one snapshot (end of W1), one knob per arm, single-thread queries, local SSD scratch.
Beside A10.2: under the same budgets, C-CLI's latency curve resembles DLI-best's, and the MLP-routed CLI does not fit
its frozen budget at all.
