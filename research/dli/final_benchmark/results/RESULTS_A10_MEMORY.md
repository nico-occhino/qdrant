# A10.2 memory budget, results (Qdrant)

**Status: COMPLETE (2026-12-04), descriptive.** Cross-checked independently (A10.4): the PostgreSQL-side agent
recomputed all 9 rows from the job outputs and they match at the printed precision; every job's limit equals the
A10.7b budget rounded up to MiB, and every consistency check is 3,000 of 3,000 (PostgreSQL repo `3102966`,
`A10_INDEPENDENT_REVIEW_2026-12-04.md`). It also confirmed that S-LMI4's peak RSS above its limit (§3) is the
process's `VmHWM` and GNU `time`'s peak alike, and that the archived files do not establish its cause.
- **Protocol.** [PREREGISTRATION.md](../PREREGISTRATION.md) §A10.2 and A10.7b; engineering in
  [`../a10/A10_2_ENGINEERING.md`](../a10/A10_2_ENGINEERING.md). Descriptive only, no decision family.
- **Snapshot.** The end of the primary W1 plan (seed 20261201, batch 20, 1M live points), as each arm's build job
  left it: vectors memory-mapped on disk, HNSW graph on disk, learned-index files as Qdrant stores them.
- **Budgets.** The evaluation job's PBS memory limit (the cgroup limit, page cache included) is B + f·F with
  f ∈ {1.0, 0.5, 0.25}: B = 307,012 KiB (process base, base job 26257457), F = the snapshot without its WAL
  (DLI-best 1,706 MB, HNSW 1,668 MB, S-LMI4 1,637 MB).
- **Measured** at each arm's frozen unlimited-memory W@0.90 knob (DLI-best budget 14,000, HNSW ef 45, S-LMI4
  nprobe 64), on the 1,000 test queries of batch 20: Recall@30 (G1), p50/p95 latency and major page faults per
  pass, single thread. Pass 1 starts after the snapshot is evicted from the page cache (cold); pass 3 is warm.

## 0. Jobs and gates
- **Builds** (96 GB): DLI-best 26257391, HNSW 26257393, S-LMI4 26257394 (AMD EPYC 9555).
- **Evaluations** (9): DLI-best 26258558–60, HNSW 26258561–63, S-LMI4 26260666–68, all on AMD EPYC 9474F nodes.
  - An earlier set of jobs (26250829/32/34/38) failed on a script bug (the binary path pointed into the deleted build
    tree) and was resubmitted after the fix (`9541dc0ce`); recorded in the manifest.
- **Every evaluation job ran under the cgroup limit it requested** (`memory-limit.txt`), and **every pass of every
  job returned the same answers as the build's full-memory timed replay** (consistency gate: 3,000 of 3,000
  query-passes per job, no mismatch). The cap changes cost, never answers.
- Derived per-job data: [`../derived/a10_2_memory.json`](../derived/a10_2_memory.json).

## 1. Recall, latency and page faults per budget
Recall@30 (G1) is the same in every pass and budget for an arm: DLI-best 0.9011, HNSW 0.9210, S-LMI4 0.9358.

| Arm | f | Limit (MiB) | Peak RSS (MiB) | p50 / p95 cold, ms | p50 / p95 warm, ms | Major faults per query, warm |
|---|---|---|---|---|---|---|
| DLI-best | 1.0 | 1,928 | 1,631 | 5.99 / 124.6 | 5.85 / 7.06 | 0 |
| DLI-best | 0.5 | 1,114 | 932 | 735.9 / 939.2 | 731.1 / 924.2 | 9,423 |
| DLI-best | 0.25 | 707 | 600 | 1,120.1 / 1,341.5 | 1,120.1 / 1,340.2 | 14,703 |
| HNSW | 1.0 | 1,891 | 1,467 | 6.11 / 9.03 | 0.68 / 0.83 | 0 |
| HNSW | 0.5 | 1,096 | 942 | 8.13 / 11.37 | 7.97 / 10.68 | 23.7 |
| HNSW | 0.25 | 698 | 550 | 9.37 / 12.78 | 9.56 / 12.78 | 26.9 |
| S-LMI4 | 1.0 | 1,862 | 1,634 | 3.01 / 27.25 | 2.55 / 3.28 | 0 |
| S-LMI4 | 0.5 | 1,081 | 1,085 | 41.3 / 57.1 | 42.4 / 57.1 | 1.4 |
| S-LMI4 | 0.25 | 691 | 707 | 58.3 / 78.6 | 57.5 / 77.9 | 2.4 |

Cold = pass 1, warm = pass 3 (pass 2 is in the JSON).

## 2. What the table shows
- **With the whole index in memory (f = 1.0)** the warm passes take no major fault for any arm, and the warm p50 is
  HNSW 0.68 ms, S-LMI4 2.55 ms, DLI-best 5.85 ms. The cold pass pays the loading: DLI-best's cold p95 is 125 ms
  (325K faults in the pass), S-LMI4's 27 ms, HNSW's 9 ms.
- **Below the footprint, DLI-best collapses.** At f = 0.5 its warm p50 is 731 ms (125× its in-memory p50) and at
  f = 0.25 1,120 ms (191×). It takes about 9,400 and 14,700 major faults per query: close to one fault per scored
  vector at the 14,000 budget at f = 0.25. A 768-d Float16 vector (1,536 bytes) is smaller than a page, and the
  routed postings point at vectors scattered over the file, so almost every scored vector is a page read.
- **HNSW degrades least.** Its warm p50 rises from 0.68 ms to 7.97 ms (f = 0.5) and 9.56 ms (f = 0.25), 12–14×, with
  about 24–27 faults per query: graph search touches few vectors.
- **S-LMI4 sits between.** Its warm p50 rises to 42 ms and 57 ms (17× and 23×) with only 1–2 major faults per query.
  Its buckets are read as contiguous runs, so read-ahead brings many vectors per fault. Faults counted per page
  request understate S-LMI4's I/O volume, which this study does not measure.
- **Cold and warm are nearly equal under a cap.** When the index does not fit, pass 3 cannot keep what pass 1 read,
  so every pass behaves as cold.
- **The answers never change**: memory pressure costs latency only (consistency gate, §0).

## 3. Observations to check before the freeze
- **S-LMI4's peak RSS is above its limit at f = 0.5 and 0.25** (1,085 MiB against 1,081; 707 MiB against 691). The
  cause is not determined. RSS counts every file page mapped into the process, while the cgroup limit counts the
  pages charged to the job, and the two need not match for shared file pages. The limit itself is recorded by the
  job, and the consistency gate passed.
- **One CPU model for all evaluations** (EPYC 9474F), so the latencies are comparable across arms and budgets; the
  builds ran on a different model (EPYC 9555), which does not enter any number here.
- **B was measured on the 100K smoke plan** (A10.7b). At f = 1.0 the 1M evaluation's peak RSS (1,467–1,634 MiB)
  stays below every limit.

## 4. What it may claim (A10.0)
One corpus (SISAP23 LAION 1M), one snapshot (end of W1), one knob per arm, single-thread queries, local SSD
scratch. The curve is for these conditions; another storage device would move the absolute numbers.
