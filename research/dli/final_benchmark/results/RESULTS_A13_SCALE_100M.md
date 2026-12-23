# A13 scale at 100M, results

**Status: Families A-100M and B-100M COMPLETE (2026-12-23). Family CLI-100M: NO RESULT, the measurement is invalid (§3).**

- **A-100M is NOT SUPPORTED.** At 100M, DLI-best is not cheaper than E1. It scores 8% **more** vectors (R 1.081 [1.037, 1.131]). At 1M it scored 23% fewer (R 0.774).
- **B-100M.** DLI-best does more work than HNSW and IVF/5, and is slower than HNSW. It is about 9% faster than IVF/5, with a chunk-size difference beside that cell (§2).
- **Bucket sizes differ from 1M** (A13.11): b = 10,000 for E1 and DLI-best here, 5,000 at 1M. A change of direction between the scales may come from the size, the bucket setting, or both.
- **Two analyzers agree** on all 15 rows of the analysis: R, both intervals, per-batch values and kinds, decisions (A9.6d). The PostgreSQL side committed its output hash
  (`892e0f10...`, commit `8d9039b`) before opening this side's; this side's was committed in `333d83d2e`. Its comparison: 388 checks, one explained mismatch (§4). Both read the same rows, so
  agreement could not reveal the fault in the CLI rows; it was found when the values were first read (A13 E-25).

## 0. Protocol, data and jobs
- **Protocol.** [PREREGISTRATION.md](../PREREGISTRATION.md) A13 and its notes A13.6a-A13.17. Analyzer `../a13/a13_analyze.py` and estimator `../analyze_final.py`, unchanged since before any A13 test row was read.
- **Data.** SISAP 2024 LAION 100M (768-d CLIP, Float16), the first 100,000,000 rows in corpus order; 1,000 test queries (seed 20261213), disjoint from the corpus. Plan sha256 `f4b8d08c...`.
- **Workload.** Insert-only: 10M rows, then 20 batches of 4.5M. Evaluated at batches 0, 5, 10, 15, 20; ratios use 5, 10, 15 and 20. Batch 0 is descriptive.
- **Arms.** DLI-best, E1, HNSW m = 16, IVF rebuilt every 5 batches (IVF/5, 10,000 lists), CLI and C-CLI (invalid). S-LMI was not run (A13.10).
- **Hosts.** Every window ran on AMD EPYC 7543, 16 CPUs. Windows of at most 24 h, IVF/5 up to 60 h.
- **Estimand.** W@0.90: vectors scored at mean G1 Recall@30 of 0.90. Latency: median single-query time at the first grid point reaching 0.90. R is a ratio of means over the four batches; 10,000 bootstrap resamples.
- **Analysis job** 26716154: 24 of 24 windows re-admitted. Outputs [`a13_analysis.json`](../derived/a13_analysis.json) (`448276ec...`) and [`a13_descriptive.json`](../derived/a13_descriptive.json) (`919370ef...`).

| Arm | Windows (batches: job) | Accepted |
|---|---|---|
| DLI-best | 0-4: 26516210; 5-10: 26532151; 11-15: 26547431; 16-20: 26547432 | under A13.16 |
| E1 | 0-4: 26516205; 5-10: 26516206; 11-15: 26516207; 16-20: 26516208 | under A13.16 |
| HNSW | 0-4: 26437653; 5-12: 26446472; 13-20: 26483140 | yes, two binaries disclosed |
| IVF/5 | 0-4: 26547433; 5-9: 26552587; 10-14: 26547435; 15-19: 26630172; 20: 26630173 | yes |
| CLI | 0-4: 26461714; 5-9: 26483141; 10-15: 26497238; 16-20: 26509081 | **withdrawn (§3)** |
| C-CLI | 0-4: 26446623; 5-10: 26483137; 11-15: 26491154; 16-20: 26509082 | **withdrawn (§3)** |

**Index coverage, checked on 23 December for every evaluated batch from 5 to 20.** For DLI-best, E1 and IVF/5 every live point is in a segment with a learned or partitioned index. IVF/5 with all lists
and HNSW's exact search score exactly the live count. No point of HNSW is in an appendable segment. So the work of these four arms counts all the points they search.

## 1. Family A-100M (1 comparison): not supported
| Comparison | Work, 100M | 1M W1 (primary), beside |
|---|---|---|
| DLI-best / E1 | **1.081** [1.037, 1.131]; Bonferroni [1.037, 1.131]: **not supported** | 0.774 [0.766, 0.783]: supported |

Hypothesis: R at most 0.90 with the interval below 1. The interval here lies wholly above 1.

| Batch | Live | DLI-best W | E1 W | Ratio |
|---|---|---:|---:|---:|
| 5 | 32.5M | 85,902 | 129,143 | 0.67 |
| 10 | 55M | 155,066 | 109,952 | 1.41 |
| 15 | 77.5M | 172,851 | 153,255 | 1.13 |
| 20 | 100M | 212,814 | 187,451 | 1.14 |

- **The direction changes with the batch.** DLI-best is cheaper at 32.5M and dearer at the three larger sizes. Only four batches enter R, and they are not independent draws of the index state.
- The cause was not examined. The two arms were in different hierarchy states at some batches (at batch 10, E1 had 2 segments and DLI-best 5).

## 2. Family B-100M (4 comparisons)
| Comparison | Work | Latency | 1M W1 (primary, IVF rebuilt per batch), work / latency |
|---|---|---|---|
| DLI-best / HNSW | **4.680** [4.427, 4.947]; Bonferroni [4.374, 5.024]: **worse** | **2.760** [2.700, 2.813]; Bonferroni [2.684, 2.831]: **worse** ‡ | 27.191 / 14.032 |
| DLI-best / IVF/5 | **2.297** [2.216, 2.382]; Bonferroni [2.195, 2.406]: **worse** | **0.910** [0.892, 0.924]; Bonferroni [0.888, 0.930]: **better** ‡ | 8.929 / 3.008 |

‡ **Chunk sizes differ in every latency cell:** DLI-best stores vectors in 32 MiB chunks, HNSW and IVF/5 in 512 KiB (A13.15). Work does not depend on this; latency may, and its effect at 100M was not measured.

- **Per batch (5 / 10 / 15 / 20).** Latency against HNSW: 3.73 / 4.41 / 2.02 / 2.42. Latency against IVF/5: 0.85 / 1.29 / 0.75 / 0.84. Work against IVF/5: 2.32 / 2.63 / 2.17 / 2.19.
- **HNSW's work is an upper bound** (A2): ef 30, the smallest setting, already gives recall 0.93-0.94. The true work ratio can only be larger, so "worse" stands.
- **HNSW and IVF/5 are not one index over 100M.** At batch 20 HNSW has 83 segments and IVF/5 has 75, and Qdrant searches every segment. nprobe and ef apply per segment. DLI-best has 5 segments. The gaps
  to HNSW and IVF describe Qdrant with the segment sizes used here, not the methods at their best.
- **Against IVF/5, more work and less time.** DLI-best scores 2.3 times the vectors in 9% less time. The gap is small, and both the chunk size and the number of segments differ, so the reason is not established.

## 3. Family CLI-100M (4 comparisons) and the exploratory C-CLI rows: no result
**The runs do not measure CLI at 100M.** At every batch the CLI index held only 1,365,334 points, while the collection held 10M to 100M (A13 E-25).

- **Cause: an error in this project's CLI integration.** Qdrant starts a new segment when one reaches its size limit, here 1,365,334 vectors. The CLI host serves exactly one segment. The points in the others were
  never indexed, and each query scanned them in full.
- **Why the work is wrong.** The counter saw only the CLI segment. At budget 2,000,000 it reports 1,365,334 vectors at 100M live, with recall 0.9999. That recall is possible only because the other 98.6% was searched too.
- **Consequence (A13.17).** The four CLI-100M comparisons get no decision, and the CLI rows of the analysis files must not be cited. This covers work, latency, maintenance and memory, for CLI and C-CLI.
- **No effect on the released CLI results at up to 1M points.** The CLI records of A11, A14.2, A14.3 (the A10.3 cluster runs) and A14.4 show every live point in the index at every batch. A8 and A9 use a harness that drives one
  segment directly.
- The analyzer's output for these rows is kept unchanged in the derived files, as evidence.

## 4. Per arm (descriptive)
| Arm | W@0.90 at batches 5 / 10 / 15 / 20 | Latency, ms, same batches | Maintenance, s per batch | Peak RSS, GB | Index overhead, bytes per point | Segments at batch 20 |
|---|---|---|---:|---:|---:|---:|
| DLI-best | 85,902 / 155,066 / 172,851 / 212,814 | 39.0 / 107.2 / 86.6 / 132.9 | 2,992 | 304 | 4.1 | 5 |
| E1 | 129,143 / 109,952 / 153,255 / 187,451 | 87.7 / 70.7 / 98.3 / 150.2 | 3,080 | 328 | 4.1 | 4 |
| HNSW | 16,404 / 28,567 / 38,974 / 49,961 † | 10.5 / 24.3 / 42.9 / 54.9 | 404 | 326 | 140.3 | 83 |
| IVF/5 | 36,951 / 58,923 / 79,614 / 97,264 | 46.2 / 82.9 / 115.6 / 157.4 | 7,534 | 323 | 26.8 | 75 |

† Upper bound (A2).

- **Maintenance** is the harness field `ingest_seconds` (writes plus settle), mean over batches 1-20. The cross-check request described it as "writes plus settle"; the field also covers about 0.02 ms per batch
  between the two, which is the one mismatch between the analyzers (HNSW, 4.4e-8 relative). With the field, all four arms agree.
- **IVF/5** rebuilds every fifth batch, so its mean hides a few very long batches. **HNSW** spends the least time.
- Index overhead is an estimate from the bucket counts and graph degree, not a file size.

## 5. What the results show
- **DLI-best's main advantage at 1M, less work than E1 on insert-only data, does not carry over to this 100M setting.**
- **DLI-best stays worse than HNSW in work and latency.** The ratios are smaller than at 1M (27.19 to 4.68 in work), but HNSW runs here as 28 to 83 separate graphs, so this is not evidence that DLI-best scales better.
- **Against IVF/5,** DLI-best keeps doing more work. It needs 40% of IVF/5's maintenance time per batch.
- No test was made across the scales (A13.5).

## 6. Limits (what it may claim)
- One corpus, one seed, one insert-only workload, four evaluated batches. The intervals cover query sampling only, not training, index state or host variation.
- **CLI at 100M is unknown,** not good or bad.
- **Known-answer gate (A13.16):** for E1 and DLI-best a real full search was run at batch 20 only. At batches 0, 5, 10 and 15 the gate was not run, a deviation accepted with an attribution of every lost neighbour, which the second
  analyzer took from this side's record. The native-equals-control gate ran at batch 20 only. The full search used binary `e24cfdd6...`, the windows `1d350e12...`; 10 lines of one test file differ.
- **Seen before the rule was frozen:** A13.16 was written after the known-answer recalls of E1 and DLI-best had been read, and before any W@0.90, latency or ratio.
- **HNSW ran two binaries** (batches 0-12 and 13-20); 21 lines of one test file differ. HNSW builds are not reproducible, so it has no row check across windows.
- Bucket sizes differ from the 1M study (A13.11). S-LMI was not run.
