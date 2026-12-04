# Session handoff, 2026-12-04 (updated in the evening)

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
- Everything is pushed through the commit that updated this file (2026-12-04).

## Job state (2026-12-04, evening)
| Job | What | State |
|---|---|---|
| 26269957/59/60 | A11 W2 CLI, QUERIES 0:334 / 334:667 / 667:1000, 18 h | submitted 2026-12-04 (replace 26258520, walltime) |
| 26269961/62/63 | A11 W2 C-CLI, same three ranges, 18 h | submitted 2026-12-04 (replace 26258521, walltime) |
| 26270001 | A10.3 2-node gate, `place=scatter` | submitted 2026-12-04 (replaces 26249143, cancelled after ~2 days queued) |
| 26258522 / 26258523 | A11 W2 DLI-best / HNSW | COMPLETE, gates pass. DLI-best's W through the collection equals the primary's per batch. **HNSW work is 0 in every row** (QDRANT_MEASURE_SCORING not set in a11.pbs); latency estimands unaffected. |

## Done 2026-12-04
- **A10.1 released:** two-analyzer agreement holds (3.7e-14, 55/55 decisions). `RESULTS_A10_FILTERING.md`,
  `derived/primary_A10_F.json`, journal Part XXII. Includes the HNSW unindexed-tail finding on W1 (descriptive).
- **A10.2 draft:** `RESULTS_A10_MEMORY.md` + `derived/a10_2_memory.json`, **pending Codex's cross-check**.
- **A11 analyzer:** `a11_analyze.py` (+ `test_a11_analyze.py`) merges query-range parts per batch; latency R for the
  5 A11 pairs per workload.

## Next steps, in order
1. **When the A11 W2 parts finish:** check each part's `gates.json` (ledger, completeness for its range, known
   answer, A8 agreement report), write `a11_inputs.json` (one entry per part, with `queries` and `cpu`), run
   `a11_analyze.py` on MetaCentrum. Note that the parts of one arm may run on different CPU models: report it.
2. **A11 W1 sizing (author approval needed before submitting).** Model: per-query cost ∝ Σ min(budget, live); W1 grows
   100K → 1M, so W1 ≈ 2.0× W2. Estimates: CLI ≈ 56 h, C-CLI ≈ 62 h, DLI-best ≈ 30 h, HNSW a few hours. Proposal:
   CLI and C-CLI in 5 query parts (200 queries, ≈ 11–12.5 h + ingest), DLI-best in 3 (≈ 10 h), HNSW 1 job; walltime
   20 h each (14 jobs). Decide with the author whether W1 HNSW sets QDRANT_MEASURE_SCORING (W2 did not).
3. **A10.3:** watch 26270001; gate result by 14 Dec, else the frozen local-shard fallback.
4. **Codex (when available):** cross-check `RESULTS_A10_MEMORY.md` from the 9 eval jobs' `summary.json`/`compare.json`;
   Constant-R gate verification (26249136/39/40); later the A11 analysis.
5. **Open questions (descriptive):** why HNSW now has an unindexed tail on W1 and costs ~1.8× more per query with the
   payload index (A10.1 §3); why S-LMI4's peak RSS slightly exceeds its cgroup limit (A10.2 §3).

## Key files
- `research/dli/final_benchmark/PREREGISTRATION.md`: A10.1–A10.8, A10.7a/b, A11 (all frozen).
- `a10/a10_analyze.py`, `a10/a10_gates.py`, `a10/a10_inputs.json`, `a10/pbs/a10_analyze.pbs`: the A10.1 analysis.
- `a10/a11_gates.py`, `a10/pbs/a11.pbs`: A11. `a10/a10_2_tools.py`, `a10/pbs/a10_2.pbs`: A10.2.
- `a10/A10_3_ENGINEERING.md`, `a10/a10_3_driver.py`, `a10/a10_3_gate_check.py`, `a10/pbs/a10_3_gate.pbs`: A10.3.
- `a10/PBS_MANIFEST.json`: every job, its status and the reruns.
- `research/dli/cli/CLI_STAGE_C.md`: the collection-level CLI.
