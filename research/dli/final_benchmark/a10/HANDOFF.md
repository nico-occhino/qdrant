# Session handoff, 2026-12-07 (updated ~10:00 UTC)

State of the final-benchmark campaign at the end of a chat session, for the next one.
Repository `~/work/qdrant`, branch `research/final-benchmark-20261126`, remote `github`.
`$ROOT` = the MetaCentrum campaign root (see `a10/pbs/*.pbs`), `$A10 = $ROOT/a10-20261202`.
SSH: control socket `~/.ssh/metacentrum-control` to the perian frontend (`ssh -O check metacentrum`). If it has dropped,
the author restores it with `ssh -M -S ~/.ssh/metacentrum-control -fN <user>@perian.metacentrum.cz`.
The Kerberos ticket on the frontend lasts ~10 h and cannot be renewed past that; when it expires (`klist`), the author
logs in again. Current ticket: valid until 2026-12-07 20:46 CET.

## Current state (2026-12-07, ~10:00 UTC): read this first
- **Released:** primary, A8, A9, A10.1, A10.2, A10.3, A11, A12 (each with two-analyzer agreement). Task 4.3 is answered
  on Qdrant. **Integration:** `research/INTEGRATION_STATUS.md` (both engines; A15 crash injection passed every trial:
  DLI-best 8/8, CLI 32/32, C-CLI 32/32).
- **A16 (snapshots and shard transfer), 2026-12-07:** two defects found in-process and fixed (`b27b02a1c`: DLI
  descriptor in shard snapshots and restores; snapshots of DLI/CLI collections hold back segment updates so no stray
  temporary segment); two-node cluster runs 8/8 pass (`a16/summary.json`, `INTEGRATION_STATUS.md` §7). Local build
  only (debug server, `~/work/qdrant-cli-target`); not pushed until the author says so.
- **A13 (scale):** A13.8 frozen 2026-12-06: 100M if readable with md5 verified by 2026-12-13 23:59 CET, else the 10M
  LAION corpus already on MetaCentrum. 100M data: group project storage `fi-lmi-data`, no group access yet (the author
  asked Procházka). On 14 Dec: record the branch, then the plan-and-gold job.
- **A14 (CLI and C-CLI in A12 and Task 4.3), frozen 2026-12-06:**

  | Part | State | Jobs |
  |---|---|---|
  | A14.1 A12 for CLI | complete, held for the independent check | 26333985 (`A14_1.json` 1b5e613c…) |
  | A14.2 memory | complete: base, builds (CLI knob 20,000, C-CLI 7,000), 6 evaluations on EPYC 9474F at B + {1, 0.5, 0.25}·F, each 3,000/3,000 consistent; values held | 26334069–72, 26347795–800 |
  | A14.3 distributed | gates PASSED (24,192/24,192 rows, CLI and C-CLI; reruns of 26334163/64, which lacked a scratch directory); 40 main runs submitted 7 Dec (per arm: S = 1 8×125, S = 2 8×125, S = 4 4×250 queries; turin = EPYC 7543); 26364108 died on node turin52 before its script ran (Exit −2, no data) and was rerun as 26366195 | 26347786/89; 26364108–47, 26366195 |
  | A14.4 filtering | 34/34 runs complete with gates; analysis COMPLETE (`A14_4.json` 8d06460a…1d90), held for the independent check | 26336633–68; analysis 26364106 |

  Next: A14.4 analysis output → Codex cross-check (Family F-CLI, 22) → results document; A14.3: re-project the main
  runs after their first batches, then inputs (`a10_3_make_inputs.py --design cli`), `pbs/a14_3_analyze.pbs`, Codex
  cross-check; A14.1 and A14.2: Codex cross-check, then results documents.
- **PostgreSQL (Codex):** F-PG amendment (HNSW relaxed_order after the diagnostic: coverage failures 20.1% strict vs 2.3%
  relaxed; coverage-gate scope) and grids decided by the author 6 Dec; 100K rehearsal running (40 single-set jobs,
  26347802–42; above the 12-job cap, recorded as the author's choice). M-PG, D-PG next; D-PG gate 2026-12-20. Open: the
  page-leak re-measurement.

## Standing rules (unchanged)
- Never invent measurements. Preregister before primary data; never move a threshold after seeing data.
- Report failed gates. Never rerun silently: every rerun is recorded in the campaign's `PBS_MANIFEST.json`.
- Commit by explicit paths (never `-a`). Push only when the author's current message says "push". Never force-push.
- Never delete branches, datasets or evidence without permission. No usernames or local paths in tracked files.
- Every job submission needs the author's explicit authorisation. Jobs run in windows of ≤ 24 h (split, never extend).
- Keep results on MetaCentrum; only small derived outputs come back. No `du`, recursive `find` over `$ROOT` or other
  heavy commands on the frontend; use targeted paths.
- 96 GB of memory per job; for multi-node jobs 96 GB and 8 CPUs **per node** (A10.3b, author 2026-12-05, both
  engines). Exceptions: A10.2 eval jobs (memory cap = budget); A13 up to 384 GB.
- No result is reported before the two-analyzer agreement (A9.6d: 1e-9 relative on every value, identical decisions).
- `rm -rf` on variable paths is blocked: use `"${S:?}"` or fresh directories.
- The author's thesis folder (Windows drive) is read-only for agents: judge and propose, never edit.

## Git
- Everything is pushed, including the scratch-path fix (`fe1c14a24`) and the persist fix (`42999be7a`) with their
  resubmission records.

## Job state (2026-12-05, ~15:55 UTC; historical)
| Job | What | State |
|---|---|---|
| 26295505–08 | A10.3 DLI-best, S = 1, 250-query ranges | **cancelled** after 3 batches (~2 h): projected 23.6–28.9 h against the 20 h walltime; split (author: "cancel and split") |
| 26296599–606 | A10.3 DLI-best, S = 1, QUERIES 0:125 … 875:1000 (8 × 125 queries; replace 26295505–08) | running; re-projected 15:40 UTC after 4–7 batches: ends Dec 5 23:09 – Dec 6 02:39 UTC, margins 7.7–10.9 h |
| 26295509 | A10.3 DLI-best, S = 2, QUERIES 0:250 | running (turin19 + turin38); re-projected after 8 batches: ends ~02:25 UTC Dec 6, margin 5.9 h |
| 26295510 | A10.3 DLI-best, S = 2, QUERIES 250:500 | **FAILED** at the cluster phase (exit 1, 12:53 UTC, no query run): sister node turin41 was handed the head node's scratch path (`/scratch.ssd`) but keeps scratch under `/scratch/local.ssd` |
| 26295511 | A10.3 DLI-best, S = 2, QUERIES 500:750 | same failure on the same pair (turin24 + turin41); cancelled at the cluster phase, no query run |
| 26295512–16, 18, 19 | remaining multi-node runs on the unfixed script | cancelled while queued |
| 26295517 | A10.3 HNSW, S = 1, all queries | **run complete, gates PASS** (15:19 UTC); exit 1 in persist (cleanup fault, below), data usable |
| 26296291–93 | A10.3 DLI-best, S = 2, QUERIES 250:500 / 500:750 / 750:1000 (replace 26295510–12) | running (commit `fe1c14a24`); re-projected after 6–7 batches: ends ~05:13 / 06:20 / 04:54 UTC Dec 6, margins 4.1 / 3.2 / 4.8 h (no split needed) |
| 26296294 / 95 | A10.3 DLI-best, S = 4, QUERIES 0:250 / 250:500 | running; projected end ~23:26 UTC Dec 5 / ~02:39 UTC Dec 6, margins 10.7 / 8.8 h |
| 26296296 / 97 / 99 | A10.3 DLI-best S = 4 500:750 / 750:1000, HNSW S = 4 | **cancelled while queued** (author: "fix the script, cancel and resubmit") |
| 26299594 / 95 / 96 | A10.3 DLI-best S = 4 500:750 / 750:1000, HNSW S = 4 (replace the three above) | queued, commit `42999be7a` (persist fix), staging `$A10/in-42999be7ab5a` |
| 26296298 | A10.3 HNSW, S = 2 (replaces 26295518) | **run complete, gates PASS** (15:34 UTC, turin30 + turin36, one shard per node); exit 1 in persist (cleanup fault), data usable |
| 26295335 | A11 analysis (22/22 runs re-gated, all batches attained) | COMPLETE; **Codex AGREES** (26296303/26296437, PostgreSQL repo `d62ea28`); released as `RESULTS_A11_LATENCY.md` |
| 26282698 / 26282699 | A13.6a parity reruns (DLI-best, E1) after the BTreeMap fix | PASSED (19,000 rows each); with HNSW 26280967 and IVF5 26280968, A13.6a passed for all four arms |
| 26281195 | C1 re-run of every affected analysis | COMPLETE; matches Codex's census 26281765 (`C1_CENSUS_CHECK.md`) |

- A10.3 per-job ports (A10.3a): `PORT_BASE = 20000 + 3 * (jobnum % 3000)`, written to `$OUT/ports.txt`; the four S = 1
  DLI-best jobs got 21515–21526, all distinct. Their output dirs: `$A10/a10_3/<label>-<jobid>/`.
- **Scratch-path fix** (`fe1c14a24`, author: "push and resubmit"): `start-node.sh` now finds the node's own
  `/scratch*/<user>/job_<id>` or `/scratch*/*/<user>/job_<id>` and exits 5 with a listing if none exists; tested locally on
  both layouts and the missing case; PBS creates the directory on sister nodes (checked on 26295509's nodes). Only the job
  script changed, so the cached server binary is reused (no rebuild). 26295509 runs the old script safely (same layout).
- **Walltime projection** (from `run/batches.jsonl`): evaluation time is proportional to the live set (100K + 45K·t,
  11.55M summed over 21 batches); rate measured 7.3–9.0 s per 1K live at S = 1 and 4.6–5.8 at S = 2 for 250 queries.
- **Persist cleanup fault** (found 2026-12-05 on both HNSW runs): the script stopped the servers only in the exit trap,
  after persist, so `rm -rf $OUT/bin` hit an NFS placeholder of the open binary (exit 1, `FAILED.json` phase persist) and
  `node-*.log` grew after `SHA256SUMS`. Data and gates are complete; `COMPLETE.json` is missing. Admission for runs on
  the old script (all except 26299594–96): `gates.json` pass + `sha256sum -c SHA256SUMS` clean except `node-*.log`.
  Fixed in `42999be7a` (`stop-node.sh` on every node before hashing).
- **Resource deviations (recorded 2026-12-05, author):** jobs that requested less than the standing 96 GB, none affected
  by memory: 26277053 (A13 download, 8 GB), 26295335 (A11 analysis, 64 GB), 26296497 (A11–A8 equality, 16 GB), recorded in
  the manifests, scripts now at 96 GB; and the PostgreSQL side's 26296594 (C1/A12 independent check, 32 GB, 4 CPUs),
  to be recorded by Codex in its own repository. From now on every job requests 96 GB (except A10.2 eval and A13).
- First thing to check on each new multi-node start: every `node-<host>.log` has a `scratch ...` line and
  `cluster.json` lists S peers.
- The new source key (BTreeMap fix) means each job rebuilt the server binary (~30 min, same behaviour).
- The cancelled whole-node jobs 26278731–45 never started (recorded in the manifest with `replaces`).

## Done 2026-12-05
- **A11 released** after Codex's agreement; journal Part XXIII (4–5 Dec) written; contents, summary,
  timeline and priorities of the journal brought to 5 December.
- **A10.3a** (author: "drop excl for A10.3"): `place=scatter` (no `excl`), `cl_turin` kept, 8 CPUs / 96 GB per node,
  per-job server ports; dated deviation in `PREREGISTRATION.md` §A10.3a before any A10.3 data (work at W@0.90
  unaffected; latency ratios carry a co-location caveat). Commit `6f350a390`, staging `$A10/in-6f350a3901e3`.
- **A13.6a parity:** the failures (exit 101) came from HashMap iteration order in
  `dli_selection_frontier.rs`; fixed with an ordered BTreeMap (`328d9ef72`); reruns passed.
- **A11 analysis** run on MetaCentrum (26295335); CPU models differ across query parts (noted in `a11_inputs.json`).
- **C1:** `C1_CENSUS_CHECK.md`. Exactly one boundary cell (W1, seed 20261201, HNSW, batch 3, ef 30); every change in the
  C1 diffs is traced (cell, bootstrap, or rounding ≤ 1e-12); no decision changed. Still needs Codex's independent
  recomputation of: primary W1 HNSW latency R and CIs; the A12 W1 HNSW cell and break-even (QF*); A9 imagenet CIs.
- **Codex** was stuck in an oversaturated chat; the author restarted it in a new chat with a context prompt (its
  analyzers `a9_independent/analyze.py` and `a12_independent/a12_independent.py` still use the float `>= .9` rule and
  must switch to C1).

## Next steps, in order
1. **A10.3 (2026-12-06):** all 19 runs complete with gates passed (every node AMD EPYC 7543; 26299594–96 on the persist
   fix wrote COMPLETE.json). Inputs `a10/a10_3_inputs.json` (`54b937946`). Analysis **26326666 COMPLETE**: admission
   19/19, 12 comparisons each 20/20 batches, 6 S = 8 rows "not run"; `A10_3.json` sha256 `5bb7f74d…ab63`, Codex **AGREED**
   (26326767, 552 checks, max 3.15e-14); released as `RESULTS_A10_DISTRIBUTED.md`. Task 4.3 is answered on Qdrant.
   Earlier notes on the main runs: no watcher is running (author: "no need to monitor"); check on request. On each new start, check
   `ports.txt`, `cluster.json` (all S peers present, one leader) and the RUN phase. If the S = 4 jobs are still queued
   by ~2026-12-06, propose to the author allowing a second AMD cluster for them (another recorded deviation). When jobs
   finish: write `a10/a10_3_inputs.json` with `a10_3_make_inputs.py --a10 $A10 --root $ROOT --jobs <admitted job
   numbers>` (frontend; reads only small files; refuses failed gates, other failures and incomplete query coverage),
   commit it, stage, and run `pbs/a10_3_analyze.pbs` (needs authorisation): it re-checks every run's checksums (except
   `node-*.log` for persist-fault runs) and gates on the published plan, then `a10_3_analyze.py` (Family D, 18; S = 8
   "not run"). Codex's independent analyzer (PostgreSQL repo `a10_3_independent/`) then cross-checks. Both tools were
   tested 2026-12-05 (synthetic runs; the builder also on the two real HNSW runs with `--partial`).
2. **A11:** released (`RESULTS_A11_LATENCY.md`, journal Part XXIII), including the Stage B equality share (§2a,
   26296497, agreed by Codex's recount 26301355; W2 CLI 31.2% equal, cause not established). Open question: why DLI-best's per-batch latency swings (W1 10.6–41.8 ms; W2 odd/even 6 vs 11 ms).
3. **C1:** DONE 2026-12-05. Codex agreed on all three groups (26296594, primary retry 26301624); the seven moved
   imagenet rows of `RESULTS_A9_CROSS_DATASET.md` are updated; outcome in the final-benchmark manifest.
4. **A12:** cross-check AGREED (A12.4, 26296594). `RESULTS_A12_SECONDARIES.md` RELEASED 2026-12-05 (secondaries,
   amortized cost, translation table; author reviewed); journal Part XXIII updated.
5. **A13:** amendment A13.8 (FROZEN by the author 2026-12-06): 100M if readable with md5 verified by
   2026-12-13 23:59 CET, else the 10M LAION corpus already on MetaCentrum. blocked on the 100M data. **Checked 2026-12-06:** the group's wiki lists the SISAP24 LAION files (300K, 10M,
   100M; 2024 public queries; gold per size) under Procházka's storage. `.../prochazka/datasets` has no `sisap24`
   folder; the data are most likely in the project storage `/storage/brno12-cerit/projects/fi-lmi-data` (linked as
   `.../prochazka/fi-lmi-data`, group `fi-lmi-data`, mode `drwxrws---`). Our account is only in group `meta`, so every
   path inside is "Permission denied" (existence not confirmable). Needed: the author asks Procházka to add the account
   to the `fi-lmi-data` project group (or to copy the three files to a readable path). Previously: blocked on the 100M data (the author asks Procházka / Slanináková for the group's
   `laion2B-en-clip768v2-n=100M.h5` path, the 2024 public queries and the 100M gold). Then verify md5
   `9d8ee3347b1edf136b3ef38162ac05c3`; `qsub -v MODE=prepare,...` (32 CPUs, 384 GB, 24 h); selection pilot; `window` jobs
   per arm (≤ 24 h each). Stop rule: not complete by ~2027-01-10 → reported as not completed.
6. **Docs:** `BUILD_ENVIRONMENT.md` updated 2026-12-05 (vectors_scored, eval_map / parity, resume, A10.3 server jobs).
7. **Writing:** the author writes; agents review on request. Results chapters can be drafted from the released
   documents (primary, A8, A9, A10.1, A10.2).

## Key files
- `research/dli/final_benchmark/PREREGISTRATION.md`: A10.1–A10.8, A10.7a/b, A10.3a, A11, A12, A13, A13.6a, C1.
- `C1_CENSUS_CHECK.md`: the C1 census comparison.
- `a10/a10_analyze.py`, `a10/a10_gates.py`, `a10/a10_inputs.json`, `a10/pbs/a10_analyze.pbs`: the A10.1 analysis.
- `a10/a11_gates.py`, `a10/a11_analyze.py`, `a10/a11_inputs.json`, `a10/pbs/a11.pbs`, `a10/pbs/a11_analyze.pbs`: A11.
- `a10/a10_2_tools.py`, `a10/pbs/a10_2.pbs`: A10.2.
- `a10/A10_3_ENGINEERING.md`, `a10/a10_3_driver.py`, `a10/a10_3_gate_check.py`, `a10/pbs/a10_3_gate.pbs`: A10.3 gate;
  `a10/a10_3_run_gates.py`, `a10/a10_3_analyze.py`, `a10/pbs/a10_3_run.pbs`, `a10/a10_3_synthetic_plan.py`: A10.3 main runs.
- `a10/PBS_MANIFEST.json`, `a13/PBS_MANIFEST.json`: every job, its status and the reruns.
- `research/dli/cli/CLI_STAGE_C.md`: the collection-level CLI.
- `a12_secondaries.py`, `a12_inputs.json`, `pbs/a12.pbs`: A12.
- `a13/`: `a13_plan.py` (+ tests), `A13_ENGINEERING.md`, `pbs/a13.pbs`, `pbs/a13_download.pbs`.
