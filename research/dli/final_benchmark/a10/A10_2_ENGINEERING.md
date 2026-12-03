# A10.2 memory-budget engineering (PREREGISTRATION.md §A10.2, A10.7)

Started 2026-12-03 at the author's request. Descriptive study, no decision family. The evaluation jobs may request
less than 96 GB (author exception, 2026-12-02); build jobs keep 96 GB.

## Pieces

| Piece | Where | State |
|---|---|---|
| Keep the last evaluated batch's flushed copy (the snapshot) | `dli_phase3_workload`, `DLI_P3_KEEP_COPY_DIR` | done, tested locally |
| HNSW graph on disk (`memory: cold`), as the A10.2 setup requires | `DLI_P3_HNSW_ON_DISK=1` | done, tested locally |
| Memory-mode replay: no warm-up, 3 timed passes, rows tagged by pass, major faults per pass, peak RSS | `run_timed(..., TimedMode::Memory)` | done; the primary's `TimedMode::Primary` is unchanged |
| Evaluation entry on a kept snapshot | `dli_a10_2_memory_eval` | done, tested locally (DLI-best, HNSW) |
| Knob, consistency check, summary | `a10/a10_2_tools.py` (+ tests) | done |
| Jobs (`STEP` = base, build, eval) | `a10/pbs/a10_2.pbs` | written, not yet submitted |

## Definitions fixed before any A10.2 data

- **Snapshot:** the end of W1, batch 20 of the primary W1 plan (seed 20261201, 1M live), as the build job's flushed
  copy of the shard.
- **The knob** (each arm's frozen unlimited-memory W@0.90 grid point): in the full-memory build job, the smallest
  grid point whose mean G1 recall over the test panel at batch 20 is at least 0.90 (`a10_2_tools.py knob`). DLI-best
  uses `proportional_native` budgets, S-LMI4 nprobe, HNSW ef.
- **F:** vectors plus index on disk, the A10.2 definition: the snapshot's bytes **without its write-ahead log**
  (`wal/`), measured in the build job. *Corrected 2026-12-03, before any capped evaluation job:* the first version
  counted the whole shard copy; for HNSW that was 5.06 GB, of which 3.39 GB was WAL (1.67 GB without it). The WAL
  holds every write again and is not part of the index; the evaluation does not copy it either.
- **B (A10.7):** the base job runs, on the 100K smoke plan and the validation panel, each arm's full-memory build,
  knob and evaluation in one job; **B is the largest of the three evaluation processes' peak resident memory**
  (`/usr/bin/time` maximum RSS). A10.7 names "a full-memory evaluation job"; taking the maximum over the three arms
  in that job is the conservative reading. B and the three budgets are recorded as a dated note before any capped
  evaluation job.
- **Budgets:** the PBS memory limit of the evaluation job, B + {1.0, 0.5, 0.25} · F per arm (9 jobs). Each job
  records the cgroup limit it actually ran under (`memory-limit.txt`).
- **Cold and warm.** Before the evaluation process starts, the job copies the snapshot to local scratch and evicts
  every file from the page cache (`posix_fadvise(DONTNEED)`). Pass 1 is cold (it includes loading the segments'
  first accesses), pass 3 is warm. The cgroup limit includes page cache, so it also caps the vectors' cache.
- **Consistency gate (per evaluation job):** every query's recall30_g1 in every pass equals the build job's timed
  replay at the knob on the same snapshot (`a10_2_tools.py compare`). A failure means the reopened snapshot is not
  the measured index, and the job's numbers are not used.

## Local tests (synthetic plan, pipeline checks only)

DLI-best and HNSW (graph on disk; the segment config reads `"memory": "cold"`): build to batch 2 with the copy kept,
then the memory evaluation on the kept copy. Both write three tagged passes, faults and peak RSS, and the
consistency check passes on all 48 rows (16 queries × 3 passes).
