# A13 scale at 100M, results

**Status: DRAFT SKELETON (2026-12-08). No values.** Written before any A13 row exists (the six pilots are queued), so
the document's shape is fixed before any number is read. Every `—` is filled only from analysis outputs after the
two-analyzer agreement (A9.6d). If the test-panel runs cannot complete by the results freeze (about 2027-01-10), this
document reports A13 as not completed, with the pilot evidence marked descriptive (A13.7).

- **Protocol.** [PREREGISTRATION.md](../PREREGISTRATION.md) §A13 (frozen 2026-12-04), A13.6a (parity gate on one
  snapshot), A13.8 (10M fallback, not taken), A13.9 (100M branch recorded 2026-12-07), A13.10 (CLI and C-CLI added,
  IVF/5 windows up to 60 h, no S-LMI; frozen 2026-12-07). Analysis `../a13/a13_analyze.py` (written 2026-12-08, before
  any A13 row); estimator `../analyze_final.py` unchanged, with the C1 exact 0.90 rule.
- **Data.** SISAP 2024 LAION 100M (768-d CLIP, Float16), the CODA group's copy, md5 `9d8ee334…` verified (job
  26376629); the file holds 102,144,212 rows and A13 uses the first 100,000,000 in corpus order. 1,000 test and 1,000
  validation queries from the public 2024 query set (seed 20261213), disjoint from the corpus.
- **Workload.** W1-100M, insert-only: batch 0 inserts 10M rows, then 20 batches of 4.5M. Evaluated batches
  {0, 5, 10, 15, 20}; batch 0 descriptive. Gold G1 (top-30 with ties) from one streaming exact pass (prepare job
  26377668, plan sha256 `f4b8d08c…`). The official 100M gold (over all 102.1M rows) overlaps our batch-20 gold at 0.974,
  descriptive only.
- **Bucket sizes (A13.11, 2026-12-09):** E1 and DLI-best b = 10,000 (Sommerová's 100M recommendation, Plhák's 100M
  setting); CLI and C-CLI b_max = 10,240 (Jakubík's 10M and 100M setting). The 1M values beside them come from the 1M
  sizes (b = 5,000, b_max = 500); the difference is stated with every comparison of directions.
- **Arms.** DLI-best, E1, HNSW m = 16, IVF rebuilt every 5 batches (IVF/5, 10,000 buckets), CLI (MLP routing) and C-CLI
  (centroid routing). S-LMI not run (A13.3, A13.10).
- **Resources.** Pilots at 16 CPUs, 192 GB, 400 GB SSD (author's choice within A13's E-3 exception of up to 384 GB).
  Windows of at most 24 h, IVF/5 up to 60 h.

## 0. Jobs and gates
- **E-1 parity gate (A13.6a)** on the 1M W1 plan: DLI-best, E1 (26282698/99), HNSW (26280967), IVF5 (26280968), CLI and
  C-CLI (26377826/28, 18,000 rows): all passed.
- **A13.11 gates (2026-12-09):** A13.6a parity at the new sizes passed for E1 (26409403), DLI-best (26409405), CLI
  (26411863) and C-CLI (26411866). CLI code-equality gates (new batched placement, b_max 500, against the old-code runs
  26377826/28): C-CLI 26411865 passed (72,000 rows and 21 maintenance records equal); CLI 26411862 — .
- **Selection pilot (A13.4):** HNSW 26394579 (complete), IVF/5 26394582, and under A13.11 E1 26409404, DLI-best 26409406,
  CLI 26411864, C-CLI 26411867. The b = 5,000 / b_max = 500 pilots 26394576, 26394578 and 26394581 were deleted
  before logging a batch; the old-code CLI pilot 26394580 ran to batch 1 as a cost measurement only. Bracketing per arm
  at batches 0 and 5:

  | Arm | Batch 0 | Batch 5 | Verdict |
  |---|---|---|---|
  | DLI-best | — | — | — |
  | E1 | — | — | — |
  | HNSW | — | — | — |
  | IVF/5 | — | — | — |
  | CLI | — | — | — |
  | C-CLI | — | — | — |

- **Grid note** (dated, frozen before any test row): — .
- **Windows** per arm (batch ranges, jobs, CPU model, peak RSS, wall time); gates per window (`a13_analyze.py gates`:
  ledger, reopen, completeness, monotone work, known answer, timed = work): — .
- **Analysis:** job — , output sha256 — . **Independent check:** — .

## 1. Family A-100M (1; R [95% CI], decision)
| Comparison | Work | 1M W1 (primary, beside) |
|---|---|---|
| DLI-best / E1 | — | — |

## 2. Family B-100M (4)
| Comparison | Work | Latency | 1M W1 work / latency |
|---|---|---|---|
| DLI-best / HNSW | — | — | — |
| DLI-best / IVF/5 | — | — | — |

## 3. Family CLI-100M (4) and exploratory rows
| Comparison | Work | Latency (descriptive) |
|---|---|---|
| CLI / E1 | — | — |
| CLI / DLI-best | — | — |
| CLI / IVF/5 | — | — |
| CLI / HNSW | — | — |
| C-CLI / CLI (exploratory) | — | — |

## 4. Per arm (descriptive)
| Arm | W@0.90 at batches 5 / 10 / 15 / 20 | Latency (ms) | Maintenance s per batch | Peak RSS | Index overhead |
|---|---|---|---|---|---|
| DLI-best | — | — | — | — | — |
| E1 | — | — | — | — | — |
| HNSW | — | — | — | — | — |
| IVF/5 | — | — | — | — | — |
| CLI | — | — | — | — | — |
| C-CLI | — | — | — | — | — |

## 5. What the results show
— (written after agreement: whether each 1M insert-only direction holds at 100M; no test across scales, A13.5).

## 6. Limits (what it may claim)
- One corpus, one seed, one workload (insert-only); directions at 100M beside the 1M results, no pooled estimate.
- Four evaluated batches decide each ratio (5, 10, 15, 20), against 20 at 1M.
- The private SISAP queries and gold exist in the group's folder and are not used (A13.1).
- S-LMI not run. Windows split ingest across jobs (E-2); HNSW rows are not reproducible across runs (A13.6a), so HNSW
  has no cross-window row check, only the reopen digest.
