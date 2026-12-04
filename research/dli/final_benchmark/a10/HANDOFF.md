# Session handoff, 2026-12-04 (updated ~13:30 UTC)

State of the final-benchmark campaign at the end of a chat session, for the next one.
Repository `~/work/qdrant`, branch `research/final-benchmark-20261126`, remote `github`.
`$ROOT` = the MetaCentrum campaign root (see `a10/pbs/*.pbs`), `$A10 = $ROOT/a10-20261202`.
SSH: control socket `~/.ssh/metacentrum-control` to the perian frontend. If it has dropped, the author restores it with
`ssh -M -S ~/.ssh/metacentrum-control -fN <user>@perian.metacentrum.cz`.

## Standing rules (unchanged)
- Never invent measurements. Preregister before primary data; never move a threshold after seeing data.
- Report failed gates. Never rerun silently: every rerun is recorded in `a10/PBS_MANIFEST.json`.
- Commit by explicit paths (never `-a`). Push only when the author's current message says "push". Never force-push.
- Never delete branches, datasets or evidence without permission. No usernames or local paths in tracked files.
- Every job submission needs the author's explicit authorisation. Jobs run in windows of ≤ 24 h (split, never extend).
- Keep results on MetaCentrum; only small derived outputs come back. No `du` or other heavy commands on the frontend.
- 96 GB of memory per job (the A10.2 eval jobs are the exception, with the memory cap equal to the budget).
- No result is reported before the two-analyzer agreement (A9.6d: 1e-9 relative on every value, identical decisions).
- `rm -rf` on variable paths is blocked: use `"${S:?}"` or fresh directories.

## Git
- Pushed through `3a1cdfaa6` (A10.3 main-run engineering). This file's update and the manifest entries for
  the A11 W1 jobs are local commits until the author says "push".

## Job state (2026-12-04, ~13:30 UTC). All 21 jobs running.
| Job | What | State |
|---|---|---|
| 26269957/59/60 | A11 W2 CLI, QUERIES 0:334 / 334:667 / 667:1000, 18 h | running (replace 26258520, walltime) |
| 26269961/62/63 | A11 W2 C-CLI, same ranges, 18 h | running (replace 26258521, walltime) |
| 26270267–71 | A11 W1 CLI, 5 query parts (200 each), 20 h | running |
| 26270272–76 | A11 W1 C-CLI, 5 query parts, 20 h | running |
| 26270277–79 | A11 W1 DLI-best, 3 query parts (~333 each), 20 h | running |
| 26270280 | A11 W1 HNSW, 12 h (QDRANT_MEASURE_SCORING unset, as W2: author decision) | running |
| 26270001 | A10.3 2-node gate (`place=scatter`; replaces 26249143) | running, in-process reference phase since 12:10 UTC |
| 26258522 / 26258523 | A11 W2 DLI-best / HNSW | COMPLETE, gates pass. DLI-best's W through the collection equals the primary's per batch. **A11 HNSW work is 0 in every row** (counter not enabled); latency estimands unaffected. |

## Done 2026-12-04
- **A10.1 released and confirmed by both analyzers** (3.7e-14, 55/55 decisions; the exploratory Bonferroni field is
  undefined under A10.6). `RESULTS_A10_FILTERING.md`, `derived/primary_A10_F.json`, journal Part XXII.
- **A10.2 released** after Codex's cross-check (9/9 rows match). `RESULTS_A10_MEMORY.md`, `derived/a10_2_memory.json`.
- **A11 analyzer** `a11_analyze.py` (+ tests): merges query-range parts per batch.
- **A10.3 main-run engineering** (`A10_3_ENGINEERING.md`, "Main runs"): `usage.hardware.vectors_scored` (HNSW work
  through the API, equal to the primary's guarded count; test `tests::hw_metrics::test_vectors_scored_equals_guarded_segment_search`),
  driver modes (`--arm hnsw`, `--queries`, `--timed`), `a10_3_run_gates.py`, `a10_3_analyze.py` (Family D, 18),
  `pbs/a10_3_run.pbs`, `a10_3_synthetic_plan.py`. Local end-to-end tests pass for DLI-best and HNSW on 1 and 2 nodes.
  Staged on MetaCentrum: `$A10/in-3a1cdfaa6998` (bundle verified) and `$A10/pbs-3a1cdfaa6998/a10_3_run.pbs`.
- **Codex** was given (by the author) the new task list: Constant-R deviation condition, PostgreSQL Task 4.3 draft for
  freezing (filtering, memory), and **multi-node PostgreSQL on MetaCentrum** (author decision: required; option 2,
  research coordinator over one PostgreSQL per node, mirroring Qdrant's Family D; 2-node gate target 18 Dec).

## Next steps, in order
1. **A10.3 gate (26270001).** When it ends, read `$A10/gate-a10-3/gate-7cc5c6b9939a-26270001*/gate.json`.
   **If it passes, submit the main runs (authorised by the author on 2026-12-04: "submit after the gate passes, pin one
   cluster")**, from `$A10/pbs-3a1cdfaa6998/a10_3_run.pbs` with `IN=$A10/in-3a1cdfaa6998`, all on cluster **turin**,
   whole nodes, walltime 20:00:00:
   `qsub -N a10-3-<ARM>-S<S>[-q..] -l select=<S>:ncpus=8:mem=96gb:scratch_ssd=100gb:cpu_vendor=amd:cluster=turin
    -l place=scatter:excl -l walltime=20:00:00 -v IN=...,ARM=<DLI-best|HNSW>,S=<1|2|4>[,QUERIES=lo:hi] a10_3_run.pbs`
   - DLI-best, S ∈ {1, 2, 4} × QUERIES ∈ {0:250, 250:500, 500:750, 750:1000} = 12 jobs; HNSW, S ∈ {1, 2, 4}, whole = 3.
   - Record all 15 in `PBS_MANIFEST.json`. If the gate fails: report it, no main runs; A10.3 falls back to the frozen
     local-shard design (needs the reference generalised to HNSW with timed passes; not written yet).
   - **Queue risk:** turin had 1 idle node of 52 at submission planning. If the 4-node jobs have not started after
     ~3 days, ask the author: keep waiting, or drop `excl` while keeping the cluster pin (a recorded deviation).
2. **A11 W2 parts, then W1:** check each part's `gates.json` (ledger, completeness for its range, known answer, A8
   report), write `a11_inputs.json` (one entry per part, with `queries` and `cpu`), run `a11_analyze.py` on
   MetaCentrum. Report the parts' CPU models. Then Codex's cross-check before reporting.
3. **A10.3 analysis** when the 15 jobs finish: `a10_3_inputs.json`, `a10_3_analyze.py`, Codex cross-check.
4. **Codex:** see its task list above; review what it reports (Task 4.3 draft for the author to freeze).
5. **Open questions (descriptive):** HNSW's unindexed tail on W1 and ~1.8× graph cost with the payload index
   (A10.1 §3); S-LMI4's peak RSS above its cgroup limit (A10.2 §3).

## Key files
- `research/dli/final_benchmark/PREREGISTRATION.md`: A10.1–A10.8, A10.7a/b, A11 (all frozen).
- `a10/a10_analyze.py`, `a10/a10_gates.py`, `a10/a10_inputs.json`, `a10/pbs/a10_analyze.pbs`: the A10.1 analysis.
- `a10/a11_gates.py`, `a10/pbs/a11.pbs`: A11. `a10/a10_2_tools.py`, `a10/pbs/a10_2.pbs`: A10.2.
- `a10/A10_3_ENGINEERING.md`, `a10/a10_3_driver.py`, `a10/a10_3_gate_check.py`, `a10/pbs/a10_3_gate.pbs`: A10.3 gate;
  `a10/a10_3_run_gates.py`, `a10/a10_3_analyze.py`, `a10/pbs/a10_3_run.pbs`, `a10/a10_3_synthetic_plan.py`: A10.3 main runs.
- `a10/PBS_MANIFEST.json`: every job, its status and the reruns.
- `research/dli/cli/CLI_STAGE_C.md`: the collection-level CLI.
