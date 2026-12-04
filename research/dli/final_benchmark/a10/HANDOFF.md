# Session handoff, 2026-12-04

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
- Local HEAD `0d7b58ecd`, **1 commit ahead of `github`, not pushed** (A10.1 manifest entry and the SHA256SUMS path fix).
- Last pushed: `96d972ede`.

## Job state (checked 2026-12-04)
| Job | What | State |
|---|---|---|
| 26260691 | A10.1 analysis | Exit 1 **at the last line only** (wrong `admission.json` path in SHA256SUMS; fixed in `0d7b58ecd`, no rerun). Admission 14/14 pass under A10.8; W1, W2 and merge completed; F-A 11, F-B 44, correlated 10. Output `$A10/analysis/a10f-8c36b568b90a-26260691*/primary_A10_F.json`, checksums in the manifest. **Results held** until Codex's independent analyzer agrees. |
| 26258522 | A11 W2 DLI-best | COMPLETE, gates pass (21 batches). |
| 26258523 | A11 W2 HNSW | COMPLETE, gates pass. |
| 26258520 | A11 W2 CLI | **Walltime exceeded** (Exit -29 at 16:01): 12 of 21 batch directories, ~1.4 h per batch (search dominates; writes ~27 s, maintenance ~1.6 s per batch). Not yet recorded in the manifest. |
| 26258521 | A11 W2 C-CLI | **Walltime exceeded** (Exit -29 at 16:00): 11 of 21 batch directories (maintenance ~5.5 s per batch). Not yet recorded in the manifest. |
| 26249143 | A10.3 multi-node gate | Still queued (2 exclusive nodes, `place=scatter:excl:group=cluster`). Deadline 14 Dec. |
| A10.2 | 9 capped evals | All COMPLETE: cgroup limit = budget, consistency 3000/3000 in every job. |

## Next steps, in order
1. **Record the A11 W2 CLI and C-CLI timeouts** in `PBS_MANIFEST.json` (failed, walltime, batches reached). They are not usable data; any rerun is documented.
2. **Resize the A11 CLI and C-CLI jobs**: ~21 batches × ~1.45 h ≈ 31 h per arm, so split with `QUERIES=lo:hi` (`a11.pbs` supports it).
   Three query thirds per arm keep each job near 11–12 h; ask for `walltime` ≤ 24 h. Check first that `a11_gates.py` and the A8
   agreement accept query-range parts, and whether the per-batch write and maintenance replay is repeated in each part (it must be,
   for the same collection state). **Ask the author before submitting.** W1 is sized the same way, from the W2 timings.
3. **A10.1**: when Codex has run its independent analyzer on `a10/a10_inputs.json` and compared it with `primary_A10_F.json`
   (sha256 `7c6c48d8…d64a`), report the decisions only if the agreement holds. Then the results document and journal.
4. **A10.2**: write the descriptive summary (budgets 1, 0.5, 0.25 × F for DLI-best, HNSW, S-LMI4: recall, p50/p95, major faults,
   peak RSS). The same agreement rule applies.
5. **A10.3**: watch 26249143. If it has not started by about 2026-12-06, propose relaxing the placement to the frozen requirement
   (same `cpu_vendor`; `excl` and `group=cluster` are stricter than needed) to the author.
6. **Codex** (when its usage limit resets): Constant-R gate verification (windows 26249136/39/40 all ended exit 0, gates not yet
   verified); the independent A10.1 analyzer; then the A10.2 summary cross-check.
7. Then update `research/DEVELOPMENT_JOURNAL.md` (new Part) and `research/BUILD_ENVIRONMENT.md` if anything about the build changed.

## Key files
- `research/dli/final_benchmark/PREREGISTRATION.md`: A10.1–A10.8, A10.7a/b, A11 (all frozen).
- `a10/a10_analyze.py`, `a10/a10_gates.py`, `a10/a10_inputs.json`, `a10/pbs/a10_analyze.pbs`: the A10.1 analysis.
- `a10/a11_gates.py`, `a10/pbs/a11.pbs`: A11. `a10/a10_2_tools.py`, `a10/pbs/a10_2.pbs`: A10.2.
- `a10/A10_3_ENGINEERING.md`, `a10/a10_3_driver.py`, `a10/a10_3_gate_check.py`, `a10/pbs/a10_3_gate.pbs`: A10.3.
- `a10/PBS_MANIFEST.json`: every job, its status and the reruns.
- `research/dli/cli/CLI_STAGE_C.md`: the collection-level CLI.
