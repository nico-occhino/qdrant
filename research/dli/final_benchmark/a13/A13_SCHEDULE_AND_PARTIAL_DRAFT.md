# A13 schedule to the freeze and partial-reporting rule — DRAFT for the author (2026-12-13)

**Status: draft, not frozen.** Written before any A13 batch beyond the saved states below was run. Nothing here changes a
threshold, a family or a frozen grid. Section 3 becomes binding only when the author freezes it, and must be frozen before
any data it governs.

## 0. Author decisions it follows (13 Dec)
- PostgreSQL primaries take priority if A13 runs into January. PostgreSQL keeps off `halmir` and `turin`.
- If A13 cannot finish by about 10 January, propose which arms and batches to report as partial.

## 1. Where A13 stands (frontend, 13 Dec 23:00 CET)
| Arm | Saved state | Windows left | Measured windows (walltime) |
|---|---|---|---|
| HNSW | after batch 12 (`budejovice1`) | 1: 13:21 | 0:5 0.9 h; 5:13 4.3 h |
| DLI-best | after batch 10 (`budejovice1`) | 2: 11:16, 16:21 | 5:11 8.8 h (768 GB) |
| E1 | after batch 10 (`budejovice1`) | 2: 11:16, 16:21 | 5:11 10.1 h; 11:16 ENOMEM at 512 GB after 2 batches |
| CLI | after batch 9 (`brno2`) | 2: 10:16, 16:21 | 0:5 6.7 h; 5:10 7.8 h |
| C-CLI | after batch 10 (`brno2`) | 2: 11:16, 16:21 | 0:5 13.1 h; 5:11 14.1 h |
| IVF/5 | pilot not started (`turin`, 60 h) | pilot, grid freeze (E-7), then primary | none |

**Why nothing has started.** `halmir` is in a rolling reboot: 19 of 31 nodes carry `planned_reboot` reservations
(most from 14–17 Dec; halmir1 21 Dec, halmir29 26 Dec, halmir22 29 Dec, six nodes 4–6 Jan). A 24 h job cannot start on a
node whose reboot falls inside its walltime. Three `turin` nodes are down.

## 2. Proposed schedule (engineering; the agent may do it on the author's OK)
1. **Shorter walltime requests** so windows fit before reboot reservations: about 1.7× the measured or projected
   time, never above 24 h. HNSW 13:21 → 12 h; DLI-best and E1 11:16 → 20 h; CLI 10:16 → 18 h; C-CLI stays at 24 h.
   Cost of a wrong guess: a killed window loses its batches (the state is not saved), and is rerun once.
2. **CLI and C-CLI at 512 GB instead of 768 GB.** Their peaks are 146 GB and 202 GB at batches 9–10. E-8's ENOMEM is in
   DLI maintenance, which the CLI arms do not run. E1, DLI-best and HNSW stay at 768 GB (E-10 rule).
3. **Order when nodes are scarce:** HNSW, DLI-best, E1 (the decided A13 core), then CLI, then C-CLI (exploratory),
   then IVF/5. Set through job priority (`qalter -p`) where the scheduler honours it.
4. **Projection.** Remaining windows are 2–17 h each. If each waits up to 2 days for a node, the five main arms
   finish by about 21–23 Dec. Their last windows (16:21) are submitted with `afterok` on the window before.
5. **A13 analysis** (Qdrant side, existing `a13_analyze.py`) runs as soon as the five main arms are done. The
   PostgreSQL side's A13 analyzer is ready (postgresql commit `7927255`). Asking it to run before 3 Jan keeps A13's
   two-analyzer release before the freeze. Otherwise, under the priority decision, the A13 cross-check comes after
   PostgreSQL's own primaries and may miss 10 Jan.

## 3. Partial-reporting rule (proposed; author to freeze)
- **Collection cut-off:** an A13 window must **end by 31 Dec 24:00 CET**. Anything after that is not used for the
  thesis's A13 results. The window's request is set so that its walltime ends before the cut-off.
- **Unit:** A13 evaluates test panels at batches 0, 5, 10, 15 and 20 only. A partial arm is reported through its last
  evaluated batch.
- **Rule (A7.5 analogue, as A9's killed landmark arm):** an arm that does not reach batch 20 by the cut-off fails the
  completeness gate. Every comparison involving it is **descriptive only**, over the evaluated batches both arms
  completed, with the paired arm cut to the same batches. Comparisons between two complete arms keep their frozen
  decisions. No partial arm is extrapolated.
- **IVF/5:** the grid is frozen only if the pilot brackets at batches 0 and 5 (E-7). In addition, the primary starts
  only if the pilot's timing projects that it reaches **at least batch 10** by the cut-off in windows of ≤ 60 h. If not,
  IVF/5 is reported as "not run at 100M (capacity)". Its pilot is validation-panel selection data and is never reported
  as a test result.
- **Most likely to be partial,** in order: IVF/5 (almost certain unless the pilot starts by about 16 Dec), C-CLI (the
  slowest main arm), E1 and DLI-best (ENOMEM history), CLI, HNSW.

## 4. Applied (2026-12-13 ~23:30 CET, author's OK on §2)
- Job priority set: HNSW 500, DLI-best 400, E1 300, CLI 200, C-CLI 100, IVF/5 0.
- CLI 10:16 and C-CLI 11:16 lowered to 512 GB.
- Walltime: HNSW, DLI-best and E1 → 20 h. The planned 12 h (HNSW) and 18 h (CLI) were refused by `qalter`
  ("Illegal attribute or resource value"; 13, 16 and 18 h also refused, 20 h accepted), and CLI refused 20 h too, so it
  stays at 24 h, as does C-CLI. Cause not found. New submissions (the 16:21 windows) can request shorter walltimes
  directly at `qsub`.
