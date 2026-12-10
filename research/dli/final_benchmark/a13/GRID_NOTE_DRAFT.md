# A13 grid note — DRAFT for the author (not frozen)

Drafted 2026-12-10 ~01:45 CET by the Qdrant agent from the A13.4 selection pilots. **Nothing here is frozen until the
author freezes it** (A13.4: grids are frozen in a dated note before any test row). Once frozen, this text moves into
`PREREGISTRATION.md` as a dated note after A13.11 and this draft is kept as written.

## Pilot evidence (validation panel only, batches 0 and 5; `a13_analyze.py pilot`, `$A13/pilot-check/`)

| Arm | Pilot job | Grid (as staged) | Batch 0: 0.90 crossed | Batch 5: 0.90 crossed | Verdict |
|---|---|---|---|---|---|
| E1 (b = 10,000) | 26409404 | DLI budgets 1,000 … 320,000, 2,000,000 | between 80,000 and 113,000 | between 113,000 and 160,000 | brackets |
| DLI-best (b = 10,000) | 26409406 | same | between 80,000 and 113,000 | between 56,000 and 80,000 | brackets |
| HNSW (m 16, ef_c 100) | 26394579 | ef 30 … 2,048 | at the first point, ef 30 (val recall 0.924) | at ef 30 (0.930) | upper bound (A2) |
| C-CLI (b_max 10,240) | 26411867 | DLI budgets as above | at the first point, 1,000 (0.955) | at 1,000 (0.987) | upper bound (A2) |
| CLI (b_max 10,240) | 26425237 | DLI budgets as above | at the first point, 1,000 (0.955) | at 1,000 (0.987) | upper bound (A2) |
| IVF/5 | 26425238 | nprobe 1 … 8,192, 10,000 | pilot pending (the 1-thread pilot 26394582 bracketed batch 0 at nprobe 8–16 but failed before batch 5) | | pending |

All pilots before 2026-12-09 17:37 CET ran single-threaded (A13 E-5); thread count changes no row (thread gates E1
26425233 and DLI-best 26425234 passed; CLI 26425235, C-CLI 26425236 and HNSW 26433993 pending).

## Proposed grids (author to decide)
1. **E1 and DLI-best: grid unchanged** (`DLI_BUDGETS` as staged in `a13.pbs`). Both bracket at both pilot batches;
   the crossing sits in the upper part of the grid (56,000–160,000) and 2,000,000 remains the exhaustive knob.
2. **HNSW: grid unchanged.** ef 30 is the smallest meaningful point (ef ≥ k = 30), so the upper bound at the first
   point cannot be removed by the grid; HNSW cells carry A2 bounds, as at 1M.
3. **C-CLI: decision needed.** A13.4 foresees extending grids upward only. With the staged grid every C-CLI cell is an
   A2 upper bound (0.90 already at budget 1,000). Options: (a) keep the grid and report C-CLI's bounds; (b) add points
   below 1,000 for C-CLI only (e.g. 125, 250, 500, 700) before any C-CLI test row — a dated amendment, since it is
   not foreseen by A13.4. The pilot cannot say where between 0 and 1,000 the crossing lies.
4. **CLI (added 2026-12-10):** same situation as C-CLI: 0.90 at budget 1,000 at both pilot batches. The C-CLI
   decision applies to both CLI arms (same grid). **IVF/5:** after its pilot (26437654, queued on halmir).

## Proposed first windows (author to decide with the grids)
The window planner (`a13_windows.py plan`) is **not usable as is**: its least-squares line through the pilot's
per-batch ingest times projects 0 h for several E1 and DLI-best batches, because DLI ingest is spiky (a level merge,
e.g. E1 batch 1 at 10,567 s, followed by cheap batches), and the pilots never reached the largest merges near 100M.
Instead: **one fixed first window per arm, batches 0–4 (`WINDOW=0:5`)**, then plan the next windows from the measured
16-thread windows. Pilot time for batches 0–4 (one thread, validation panel at batch 0): E1 5.8 h, DLI-best 4.5 h,
HNSW 1.0 h; a window adds the test panel and the timed single-thread pass at batch 0, so 0:5 fits 24 h with room.
- **Resources:** 16 CPUs, 800 GB SSD, AMD, 24 h, **384 GB** (A13 E-3). The DLI-best pilot peaked at 169 GB (PBS,
  incl. page cache) at 32.5M points, so 192 GB is too tight from batch 5 on.
- **Memory near 100M (decision later, from measured windows):** peak process RSS at 32.5M was E1 80 GB, DLI-best
  125 GB, C-CLI 104 GB, HNSW 105 GB. A straight-line projection to 100M gives about 245, 386, 320 and 324 GB; DLI-best
  is at the 384 GB cap of E-3 before page cache. Whether later windows need more than 384 GB is decided from the
  measured windows, before those windows.
- **Code:** commit `c580ae302` (staging `in-c580ae3023fa`; contains the E-2 WAL fix and the thread fix).

## Outcome (2026-12-10)
- E1, DLI-best, HNSW frozen as proposed (A13.12). CLI and C-CLI frozen with the grid unchanged (A13.13): the author
  first chose lower budgets, then, on the correction that the CLI search scores whole buckets (budgets below the first
  bucket give identical rows), froze the staged grid. IVF/5: after its pilot.
