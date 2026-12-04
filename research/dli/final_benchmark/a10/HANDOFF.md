# Session handoff, 2026-12-04 (updated ~17:00 UTC)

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
- Everything is pushed through `537ac9d55`; only later updates of this file may be local (push only when the
  author's message says "push").

## Job state (2026-12-04, ~15:30 UTC)
| Job | What | State |
|---|---|---|
| 26278731–42 | A10.3 main runs, DLI-best, S = 1/2/4 × QUERIES 0:250/250:500/500:750/750:1000, 20 h | queued (turin, `place=scatter:excl`, `cl_turin=True`) |
| 26278743–45 | A10.3 main runs, HNSW, S = 1/2/4, whole query set, 20 h | queued (same placement) |
| 26269957–63 | A11 W2 CLI / C-CLI, 3 query parts each, 18 h | running since ~12:00 UTC |
| 26270267–79 | A11 W1 CLI / C-CLI (5 parts each), DLI-best (3 parts), 20 h | running since ~12:00 UTC |
| 26270280 | A11 W1 HNSW | COMPLETE, gates pass (1.3 h) |
| 26276908 | A10.3 2-node gate (rerun of 26270001) | **PASSED**: 24,192/24,192 rows equal (work and recall), known answer in both, summed work equal at the exhaustive budget |
| 26277124 | A12 secondaries / amortized cost / translation | COMPLETE: `$ROOT/final-benchmark-20261126/a12/a12-b0912f021e12-26277124*/A12.json` (sha256 `cd8db765…4dba`), 57 cells, 45 break-even rows. **Numbers held** until Codex's independent check (A12.4) |
| 26277053 | A13 download | FAILED: the official 100M URL is gone (S3 404; ingeotec.mx not answering) |
| 26280965–68 | A13 E-1 parity gate (A13.6a): DLI-best, E1, HNSW, IVF5 on the 1M W1 plan, batches 5 and 10, 8 threads vs 1 | submitted 2026-12-04 (commit `0720b057d`, staging `$ROOT/a13-20261204/in-0720b057d…`), 12 h |

## Done 2026-12-04 (afternoon)
- **A10.3:** gate failure 26270001 diagnosed (pbsdsh: `set -u` vs unset LOGNAME killed the node start script; host
  names captured from pbsdsh output, which never returns to the caller); both job scripts fixed (`7ae1631aa`); rerun
  passed; 15 main runs submitted (author: "submit after the gate passes, pin one cluster").
- **A12 frozen** (author, option ii: concurrent service runs recorded as not run, a deviation from §4). Script
  `a12_secondaries.py` (+ tests), inputs `a12_inputs.json` (39 admitted primary runs), job `pbs/a12.pbs`, run done.
  Peak RSS per primary job was never recorded (no /usr/bin/time): reported as such.
- **A13 frozen** (author: memory exception option a, up to 384 GB, A13 only; IVF rebuilt every 5 batches; Family
  B-100M size 4). A13.6a: the E-1 parity gate is defined on one snapshot (HNSW's graph build is not deterministic:
  two sequential runs differ in 96/192 rows). **E-1 done:** `eval_map` + `DLI_EVAL_THREADS` (work passes only) and
  `DLI_EVAL_PARITY=1` (same snapshot evaluated again on one thread, rows must match); local check passes for
  DLI-best, HNSW, IVF.
- **A13 engineering done** (`a13/A13_ENGINEERING.md`, `0720b057d`): `a13_plan.py` (HDF5 conversion; streaming W1-100M
  plan and G1 gold, equal to fb_plan's at every prefix; official-gold overlap), resumable ingest in the harness
  (`DLI_P3_COLLECTION_ROOT`, `DLI_P3_BATCH_WINDOW`, reopen live-set gate; split runs equal uninterrupted ones for
  DLI-best and IVF), job script `a13/pbs/a13.pbs` (modes parity / prepare / window).
- **Storage:** budejovice1 quota 3.22 TB, 616 GB used. Locally `target/debug` was deleted (author); C: space returns
  only after compacting WSL's virtual disk (`wsl --shutdown`, then Optimize-VHD or diskpart).
- **Literature comparison** (field guide `LMI_EVALUATION_FIELD_GUIDE.html` on the author's Windows drive): our
  protocols match the theses' (batched dynamic, delete ratios, Shift, VIBE OOD, parity); our metric is matched-recall
  work instead of fixed-budget recall; gaps were the unreported §4 secondaries (now A12), amortized cost (A12.2),
  and scale (A13). PostgreSQL Task 4.3 is the main Task-4 risk; thesis writing is behind the experiments.

## Next steps, in order
1. **A10.3 main runs:** watch the queue. If the S = 4 jobs have not started after ~3 days (by ~2026-12-07), ask the
   author: keep waiting, or drop `excl` while keeping `cl_turin` (a recorded deviation). When jobs finish: check each
   `gates.json` (`a10_3_run_gates.py`), then write `a10/a10_3_inputs.json` and run `a10_3_analyze.py` (Family D, 18;
   S = 8 "not run") on MetaCentrum; Codex cross-check before reporting.
2. **A11:** when the parts finish, check each `gates.json`, write `a11_inputs.json` (one entry per part with
   `queries` and `cpu`), run `a11_analyze.py`; report the parts' CPU models; Codex cross-check.
3. **A12:** send Codex the cross-check request (text in the chat of 2026-12-04; recompute A12.1a/b, SC, MC, AC,
   QF* from the rows, 1e-9 relative, identical labels). Then write the A12 results document and the translation table.
4. **A13:** when the parity jobs end, check each `$ROOT/a13-20261204/runs/a13-parity-*`: `parity-batches.txt` = 2 and no
   `FAILED.json` (any row difference panics the run). Then still blocked on the data. The author asks the supervisors (Procházka / Slanináková) for the MetaCentrum path of
   the group's `laion2B-en-clip768v2-n=100M.h5` (Ličko and Plhák used it), plus the 2024 public queries and 100M gold.
   Then: verify md5 `9d8ee3347b1edf136b3ef38162ac05c3`; `qsub -v MODE=prepare,H5=...,QH5=...,GH5=...` (32 CPUs, 384 GB,
   24 h) builds the corpus, plan and gold; then the selection pilot (validation panel), the grid note, and `window`
   jobs per arm (first window sizes the rest; ≤ 24 h each; state in `$ROOT/a13-20261204/state/<arm>`). Stop rule: not complete by ~2027-01-10 → reported as not completed.
5. **Codex** (author gave it free rein on 2026-12-04): Constant-R analysis, PostgreSQL Task 4.3 draft (filtering,
   memory, multi-node on MetaCentrum via a research coordinator), engineering; it may submit small jobs itself.
6. **Writing:** the results chapters can be drafted from the released documents (primary, A8, A9, A10.1, A10.2).

## Key files
- `research/dli/final_benchmark/PREREGISTRATION.md`: A10.1–A10.8, A10.7a/b, A11 (all frozen).
- `a10/a10_analyze.py`, `a10/a10_gates.py`, `a10/a10_inputs.json`, `a10/pbs/a10_analyze.pbs`: the A10.1 analysis.
- `a10/a11_gates.py`, `a10/pbs/a11.pbs`: A11. `a10/a10_2_tools.py`, `a10/pbs/a10_2.pbs`: A10.2.
- `a10/A10_3_ENGINEERING.md`, `a10/a10_3_driver.py`, `a10/a10_3_gate_check.py`, `a10/pbs/a10_3_gate.pbs`: A10.3 gate;
  `a10/a10_3_run_gates.py`, `a10/a10_3_analyze.py`, `a10/pbs/a10_3_run.pbs`, `a10/a10_3_synthetic_plan.py`: A10.3 main runs.
- `a10/PBS_MANIFEST.json`: every job, its status and the reruns.
- `research/dli/cli/CLI_STAGE_C.md`: the collection-level CLI.
- `a12_secondaries.py`, `a12_inputs.json`, `pbs/a12.pbs`: A12.
- `a13/`: `a13_plan.py` (+ tests), `A13_ENGINEERING.md`, `pbs/a13.pbs`, `pbs/a13_download.pbs`, `PBS_MANIFEST.json`.
- `PREREGISTRATION.md` §A12, §A13, A13.6a: frozen 2026-12-04.
