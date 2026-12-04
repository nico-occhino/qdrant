# A13 engineering (PREREGISTRATION.md §A13, A13.6a)

Started 2026-12-04 at the author's request, before the 100M data are available.

| Piece | Where | State |
|---|---|---|
| A13.1 data | `pbs/a13_download.pbs` | **blocked:** the official 100M URL returns 404 and the organiser's server does not answer (job 26277053); the author asks the supervisors for the group's MetaCentrum copy |
| HDF5 → flat Float16 corpus / float32 queries | `a13_plan.py convert` (rows or column-major datasets, dataset found by shape) | done, tested |
| W1-100M plan and gold (A13.2) | `a13_plan.py plan`: 10% + 20 batches insert-only, gold at batches {0, 5, 10, 15, 20} in one streaming pass | done, tested |
| Official-gold overlap at batch 20 (descriptive) | `a13_plan.py check-official` | done |
| E-1 parallel evaluation | `eval_map`, `DLI_EVAL_THREADS` (work passes only) | done (`94e7949aa`) |
| E-1 parity gate (A13.6a) | `DLI_EVAL_PARITY=1`: the same snapshot re-evaluated on one thread, rows must match | done, local check passes (DLI-best, HNSW, IVF) |
| E-2 ingest across jobs | `DLI_P3_COLLECTION_ROOT` (load if present), `DLI_P3_BATCH_WINDOW=lo:hi`, reopen gate on the live-set digest | done, local check passes |
| Jobs | `pbs/a13.pbs`: `parity` (1M W1, now), `prepare` (data), `window` (state on shared storage, atomic swap) | written |

## Local tests

- **Streamed gold** (`test_a13_plan.py`): at every evaluated prefix of a 4,000-row corpus (chunk 257, 40 duplicate rows
  straddling chunk boundaries, a query whose ties are those duplicates), the source gold, G1 top-30, s30, tie sets and
  offsets equal `fb_plan`'s direct computation exactly. HDF5 conversion is exact for both orientations.
- **Resume** (synthetic 12,000-row plan, 3 batches): a run split into windows 0:2 and 2:3, each in its own process with
  the collection reloaded from disk, against an uninterrupted run:
  - DLI-best: 1,968 of 1,968 rows equal (rows and reference costs); IVF: 240 of 240;
  - HNSW: the reopen gate passes (`RESUME_OK`) and exact search reaches G1 recall 1.0, but rows differ as between any
    two HNSW runs (non-deterministic graph build, A13.6a), so HNSW has no row-equality check across windows.
- **Parity** (same plan, 4 threads): every row equal to the one-thread re-evaluation for DLI-best, HNSW and IVF.

## Sizing (to be measured, not assumed)

- 100M Float16 vectors: ~154 GB; each window's scratch holds the collection plus, at an evaluated batch, the flushed
  copy the frontier reads, so ~800 GB of SSD scratch is requested.
- Window lengths are set from the first window's measured ingest and evaluation times, each ≤ 24 h.
