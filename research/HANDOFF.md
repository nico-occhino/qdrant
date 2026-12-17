# Session handoff, 2026-12-08 (updated ~20:30 CET)

State of the final-benchmark campaign at the end of a chat session, for the next one.
Repository `~/work/qdrant`, branch `research/final-benchmark-20261126`, remote `github`.
`$ROOT` = the MetaCentrum campaign root (see `a10/pbs/*.pbs`), `$A10 = $ROOT/a10-20261202`.
SSH: control socket `~/.ssh/metacentrum-control` to the perian frontend (`ssh -O check metacentrum`). If it has dropped,
the author restores it with `ssh -M -S ~/.ssh/metacentrum-control -fN <user>@perian.metacentrum.cz`.
The Kerberos ticket on the frontend lasts ~10 h and cannot be renewed past that; when it expires (`klist`), the author
logs in again. Current ticket: valid until 2026-12-07 20:46 CET.

## Current state (2026-12-09, ~10:45 CET): read this first
- **A14.3 RELEASED (9 Dec):** the PostgreSQL independent check agreed (26413368; 720 values, max 4.0e-14); `results/RESULTS_A14_3_DISTRIBUTED_CLI.md`. Merge/upstream policy: wait until after the freeze (author, 9 Dec; `UPSTREAM_MERGE_AUDIT_2026-12-09.md`).
- **12:20 CET:** CLI code-equality gate 26411862 PASSED (72,000 rows, 21 records equal to 26377826); CLI pilot 26411864 released. Every A13.11 gate has passed.
- **A13 since 08:30:** E1 pilot 26409404 running (tyra14); DLI-best 26409406 and C-CLI 26411867 queued; CLI pilot
  26411864 waits for the CLI code-equality gate 26411862 (running; on completion run `a13/compare_runs.py` against
  `runs/a13-parity-CLI-26377826…/run`, then it starts by dependency; delete it if the comparison fails). IVF/5 pilot
  26394582 FAILED on the 4 h rebuild wait; rerun 26413575 (commit `d0d9ada63`, 50 h wait) queued. Pilots may run on any
  CPU vendor. **Window jobs must use `5210df07c` or later** (flush and acknowledge the WAL at window end).
- **17:20 CET:** E1 pilot 26409404 COMPLETE (exit 0, 6 h 48 m, 120 GB); pilot check: **brackets** at batches 0 and 5
  (`$A13/pilot-check/pilot-E1.json`). M-PG and D-PG (work) independent checks AGREED; D-PG latency rerun with
  single-cluster placement queued (26424103–127; author's decision, fallback 2 Jan). DLI-best 3/6 batches, C-CLI on
  batch 1; CLI and IVF/5 queued. Note: run `a13_analyze.py` without `-I` (it imports `analyze_final.py` beside it).
- **17:37 CET — ONE-THREAD FINDING (A13 E-5):** every A13 job so far ran single-threaded (`NCPUS=1` from MetaCentrum's
  default `ompthreads=1`). Fixed in `c580ae302` (staged `in-c580ae3023fa`). Author: fix forward. Running DLI-best and
  C-CLI pilots continue; CLI and IVF/5 pilots replaced (26425237 after gate 26425235; 26425238); parity gates rerun
  with threads 26425233–36. **When each gate finishes: `a13/compare_runs.py` its run/ against the one-thread gate
  (E1 26409403, DLI-best 26409405, CLI 26411863, C-CLI 26411866); rows must be identical before any window.**
- **18:50 CET:** DLI-best pilot 26409406 COMPLETE (exit 0, 5 h 45 m, **169 GB of 192**: window jobs keep their
  larger memory request); pilot check **brackets** at batches 0 and 5. E1, HNSW and DLI-best checked; C-CLI 5/6.
- **21:20 CET:** C-CLI pilot 26411867 COMPLETE (exit 0, 6 h 35 m, 111 GB). Pilot check: **upper bound at the first
  grid point** (budget 1,000 already gives val recall 0.955 at batch 0, 0.987 at batch 5). For the grid note: C-CLI
  needs grid points below 1,000 or its cells are A2 upper bounds (author's decision). Remaining: CLI and IVF/5 pilots.
- **2026-12-10 00:35 CET:** thread gates **E1 26425233 and DLI-best 26425234 PASSED** (8 threads; rows, live sets and
  maintenance identical to the one-thread gates; `compare_runs.py` extended for nested random ids, micros and segment
  order, `382f769a1`). CLI 26425235 and C-CLI 26425236 running; then the CLI pilot 26425237 starts by dependency.
- **2026-12-10 01:31 CET — A13 FULL RUNS STARTED for E1, DLI-best, HNSW:** grid note A13.12 frozen by the author
  (grids unchanged). First windows 0:5 (16 CPU, 384 GB, 24 h, `c580ae302`): E1 26434005, DLI-best 26434006, HNSW
  26434007 (after its real-thread gate 26433993). Plan later windows from the measured ones (the pilot-based planner's
  line fit projects 0 h for DLI batches: do not chain from it). C-CLI grid: author decides later; CLI, IVF/5 pilots
  pending.
- **02:20 CET:** all real-thread gates PASSED: CLI 26425235 and C-CLI 26425236 identical to their one-thread gates;
  HNSW 26433993 by A13.6a's in-job definition (8 vs 1 thread equal; cross-job HNSW differs by design). HNSW window
  26434007 and CLI pilot 26425237 released. Windows E1 26434005, DLI-best 26434006 queued.
- **2026-12-10 10:35 CET — A13 pinned to EPYC 7543 (`cluster=halmir`, author; A13 E-6).** HNSW window 26434007
  (EPYC 7302P) and IVF/5 pilot 26425238 (zenon3, EPYC 7351, very slow) deleted; reruns 26437653, 26437654 on halmir.
  E1 26434005 and DLI-best 26434006 windows run on halmir24/25 (7543). Partial state copy `state/HNSW.tmp-26434007…`
  (24 GB) deleted 10:45 CET with the author's OK. Every later window: `cluster=halmir`.
- **13:20 CET:** E1 window 1 (0:5) COMPLETE (5 h 02 m, 152 GB; state/E1 saved). E1 window 2 **5:11** submitted
  (26439622; projected ~14 h from window 1's measured times; plan 11:16, 16:21 after it). DLI-best window 1 saving
  state; CLI pilot 3/6; HNSW window and IVF/5 pilot queued on halmir.
- **13:48 CET:** DLI-best window 1 COMPLETE (5 h 36 m, 131 GB; state/DLI-best saved); window 2 **5:11** submitted
  (26440108, ~14 h projected). E1 window 2 26439622 queued.
- **2026-12-10 22:00 CET (after the MetaCentrum login outage):** all jobs survived. CLI pilot COMPLETE: upper bound at
  budget 1,000 like C-CLI (author decides both CLI grids). HNSW window 1 COMPLETE (56 min; state/HNSW); window 2 **5:13**
  submitted (26446472). E1 26439622 and DLI-best 26440108 windows 5:11 running; IVF/5 pilot 26437654 queued (halmir).
- **22:15 CET:** grid note **A13.13 frozen** (CLI, C-CLI grids unchanged; first point = one whole bucket, A2 bounds).
  First windows CLI 26446620 and C-CLI 26446623 (0:5, halmir) submitted. Only IVF/5 (pilot 26437654) lacks a grid.
- **22:30 CET, author's advance decisions (A13 E-7):** IVF/5 grid may be frozen unchanged overnight only if its pilot
  brackets at batches 0 and 5 (else wait); windows may request up to 768 GB when the previous window projects >384 GB.
  GitHub push blocked: the ssh agent at ~/.ssh/agent.sock is dead (author restarts it).
- **2026-12-11 02:30 CET:** DLI-best window 2 (26440108) FAILED at 46M live: ENOMEM in maintenance with 216 GB free
  (PBS 236 GB, RSS 158 GB, under 384 GB). Likely an address-space or map-count limit (A13 E-8). Rerun 26450007 at
  768 GB (E-7) on `38118b1dd` (same binary; jobs now write `limits.txt`). If it fails again: read `limits.txt`, tell
  the author. F-PG cross-check: decision families AGREED (c87a79bbf); 2 correlated coverage questions open.
- **2026-12-11 12:50 CET** (the scheduled checks did not run 05:00-12:30; the laptop likely slept): E1 window 2 and
  HNSW window 2 COMPLETE (state after 5:11 and 5:13). Submitted at 768 GB (E-7): E1 11:16 (26457129), HNSW 13:21
  (26457130, last HNSW window). CLI 26446620 and C-CLI 26446623 window 1 running 6-7 h with batch 0 not yet logged
  (pilot batch 0: 2.4-2.7 h; the window adds the test panel and the single-thread timed pass): watch for a 24 h
  timeout; if it times out, rerun as WINDOW=0:1. DLI-best rerun 26450007 and IVF/5 pilot 26437654 wait for halmir.
- **2026-12-11 afternoon:** PostgreSQL Task 4.3 integrated: `dli/final_benchmark/results/CROSS_ENGINE_TASK43.md` (new) and
  compendium §5 (four new side-by-side tables, a filtering chart, 6 new PostgreSQL sources; rebuilt: 2,320 rows, 93
  documents). Author's decisions 11 Dec: D-PG fallback + descriptive rerun; F-PG correlated rows included;
  A15-PG/A16-PG frozen; CLI timed pass only at the W@0.90 point (A13 E-9, local test running).
- **13:55 CET:** A13 E-9 committed (`c58df413a`, staged `in-c58df413ac38`): CLI arms time only the W@0.90 point. CLI
  window 1 26446620 deleted and rerun as 26461714. **All later A13 windows use `pbs-c58df413ac38`.** C-CLI window 1
  26446623 keeps its full timing (fits 24 h).
- **16:25 CET:** halmir is draining for a scheduled kernel upgrade (nodes flagged "pending reboot"); every queued A13
  window waits for it. IVF/5 pilot moved to `turin` (same EPYC 7543, but max clock 3.74 GHz vs halmir 2.8 GHz: fine
  for the pilot, which times nothing; windows stay on halmir).
- **19:50 CET:** C-CLI window 1 COMPLETE (13 h 09 m, 96 GB; state after 0:5). C-CLI window 2 **5:11** submitted (26467298,
  E-9 code, ~15 h). halmir still draining for its kernel upgrade; E1, HNSW, DLI-best, CLI windows wait.
- **2026-12-12 10:40 CET:** halmir back after its kernel upgrade. CLI window 1 COMPLETE (6 h 42 m with E-9 timing); CLI 5:10
  submitted (26476066). DLI-best rerun 26450007 passed batch 9 (where the ENOMEM struck) and is saving state at 768 GB.
  C-CLI window 2 at batch 8. E1 and HNSW windows 3 and the IVF/5 pilot (turin) still queued. Kerberos expired 22:45–00:40.
- **12:10 CET:** DLI-best rerun COMPLETE (8 h 47 m, 255 GB; state after 5:11; ENOMEM resolved at 768 GB). DLI-best
  11:16 submitted (26476487, 768 GB).
- **2026-12-12 17:00 CET:** journal (XXI.8 outcome, new 11–12 Dec section), compendium (PostgreSQL latency rows,
  robustness table, 2 new sources; 2,371 rows, 95 documents), cross-engine analysis, integration status and evidence
  index updated with F-PG release, the D-PG rerun, A16-PG (complete) and A15-PG (in progress).
- **2026-12-12 18:20 CET — STORAGE QUOTA FULL on budejovice1 (A13 E-10).** C-CLI window 2 failed at its state save
  (batches 5–10 lost for continuation; state/C-CLI still after batch 4); E1 window 3 failed with ENOMEM at 512 GB (my
  lowering was wrong; state/E1 intact). All queued A13 jobs HELD. Needed: free space (author decides what) and/or a
  quota increase from MetaCentrum support. Then rerun C-CLI 5:11 and E1 11:16 (768 GB), release the held jobs.
- **2026-12-12 19:35 CET — A13 outputs now on brno2** (`/storage/brno2/home/nico/a13-20261204`; author). Stage
  `pbs-6d07cb753775` with `A13_OUT_ROOT`. Submitted: C-CLI 5:11 rerun 26483137, E1 11:16 rerun 26483138 (768 GB),
  DLI-best 11:16 26483139, HNSW 13:21 26483140, CLI 5:10 26483141, IVF/5 pilot 26483142 (turin). Old held jobs
  deleted. States: first brno2 save per arm, then old budejovice1 states may be deleted (author's OK).
- **2026-12-12 20:20 CET:** the 30-minute shepherd (session cron) was **stopped by the author**. Jobs queued, all
  writing to brno2: C-CLI 26483137, E1 26483138, DLI-best 26483139, HNSW 26483140, CLI 26483141, IVF/5 pilot 26483142.
  Nothing monitors them until a session is asked to.
- **2026-12-13 11:25 CET:** C-CLI 5:11 (26483137) and CLI 5:10 (26483141) running on halmir, writing to brno2;
  E1/DLI-best/HNSW (768 GB) and IVF/5 pilot queued for resources. C-CLI 11:16 submitted as 26491154 with
  afterok on 26483137.
- **2026-12-13 23:00 CET — author:** PostgreSQL primaries take priority if A13 runs into January; PostgreSQL keeps
  off halmir and turin. A13 schedule and partial-reporting rule drafted in
  `dli/final_benchmark/a13/A13_SCHEDULE_AND_PARTIAL_DRAFT.md` (not frozen). CLI 5:10 and C-CLI 5:11 saved on brno2; all
  six queued windows wait for halmir's rolling reboot (planned_reboot reservations 14 Dec – 6 Jan).
- **2026-12-14 10:30 CET:** HNSW complete (batch 20). DLI-best 11:16 failed again with ENOMEM at 768 GB and 559 GB
  free (E-11: not memory; cause unknown). Instrumented reruns: DLI-best 26509079, E1 26509080 (stage 07967e898957).
  CLI 10:16 and C-CLI 11:16 running; their last windows 26509081/82 queued with afterok.
- **2026-12-14 15:45 CET: E-11 CONFIRMED.** Both instrumented reruns failed in DLI maintenance with ENOMEM, ~550 GB
  free, process mappings at the node limit (DLI-best 26509079: 597,361; E1 26509080 after batch 12: 645,480;
  `max_map_count` 655,350). Cause: test build's 512 KiB vector chunks. States after batch 10 unchanged. C-CLI 11:16
  COMPLETE (26491154); C-CLI 16:21 (26509082) released; CLI 10:16 still running. **Author decision pending:** (1)
  restart E1 and DLI-best from batch 0 with 32 MiB chunks; (2) continue from batch 10 with mixed chunk sizes;
  (3) ask MetaCentrum for a higher `max_map_count`; (4) freeze a batch-10 (55M) partial now; (1)+(4) combinable.
- **2026-12-14 15:53 CET: author chose (1)+(4), amendment A13.15.** Commit `7df1cdc11` (env-gated chunk size,
  a13.pbs `A13_CHUNK_BYTES`/`A13_STATE_TAG`/`A13_PARITY_REF`), staged `in-7df1cdc11844`. Gates (1M, 32 MiB, in-job
  compare with 26425233/34): E1 26516204, DLI-best 26516209. Chained restart windows 0:5, 5:11, 11:16, 16:21:
  E1 26516205-08, DLI-best 26516210-13 (states `state/<arm>-c32m` on brno2; old batch-10 states untouched).
- **2026-12-15 11:45 CET:** both 32 MiB gates PASSED. E1-c32m done through batch 10, 11:16 (26516207) running past
  73M live with at most 15,910 maps. DLI-best-c32m done through batch 4; 5:11 (26516211) FAILED on the known
  `copy_dir` harness race (A13 E-12), 11:16 and 16:21 dropped with it; rerun unchanged 11:48 CET as
  26532151/52/53. CLI and C-CLI have all
  batch-20 rows; C-CLI (26509082) was killed at walltime while saving its final state, CLI (26509081) still saving.
  IVF/5 pilot 26483142 queued on turin, scheduler estimate 15 Dec 12:59 (turin28).
  Author: if it has not started by 13:00, move it to `cluster=hildor` with 48 h.
- **2026-12-15 13:10 CET:** IVF/5 pilot 26483142 had not started: moved to `cluster=hildor` (48 h refused, 60 h kept).
  E1-c32m done through batch 15, last window 26516208 running. DLI-best-c32m 5:11 rerun 26532151 running and past
  the batch-5 copy that failed before. CLI 26509081 still saving its final state (walltime ends about 13:50).
- **2026-12-15, PostgreSQL W4/W5 second analyzer:** `pg_task43_independent/t43_primary.py` (W3-W5, A9, A14.3) written with the 15 Dec IVFFlat and S-LMI
  empty-reply rule, tests pass, committed before any W4/W5 output was opened. Do not open `pg_delete_analysis.py`,
  `pg_ivf_empty*.py` or `IVFFLAT_EMPTY_COUNTS_*.csv` in the PostgreSQL repository until the output hash is committed.
- **2026-12-15 16:25 CET:** E1-c32m past batch 19 (95.5M live, at most 17,592 maps), batch 20 running (26516208).
  DLI-best-c32m past batch 8 (46M), batch-5 evaluation complete (26532151). CLI 26509081 killed at walltime after its
  state copy (E-13; `state/CLI` label is stale). IVF/5 pilot still queued on hildor, estimate 15 Dec 17:59.
- **2026-12-15 19:24 CET:** CLI and C-CLI final windows reviewed blind, both PASS (A13 E-14, manifest `review`) and
  ACCEPTED by the author; A13.15's wording still needs the author's confirmation before any test row is read. DLI-best-c32m done through batch 10, 11:16 (26532152) queued. E1-c32m evaluating batch 20. IVF/5 pilot
  running on hildor3 since 16:44, in batch 5. The PostgreSQL A13 analyzer must also accept one timed budget for CLI arms (E-9).
- **2026-12-16 03:10 CET:** A13.15 CONFIRMED by the author with two corrections (completed = rows written and gates or blind
  review passed; IVF/5 partial over common batches including 10). E1-c32m COMPLETE through batch 20 (26516208). IVF/5
  pilot COMPLETE, brackets; grid frozen as A13.14. DLI-best 11:16 (26532152) FAILED after 7 s: halmir25 had no access to
  brno2 (E-15); state after batch 10 intact; 16:21 dropped. Awaiting the author's OK: the unchanged DLI-best rerun and
  the IVF/5 primary windows (projection in E-15).
- **2026-12-16 03:13 CET:** submitted on the author's OK, all on halmir: DLI-best-c32m 11:16 and 16:21 (26547431/32,
  768 GB, 24 h, unchanged rerun) and the IVF/5 primary chain 0:5, 5:10, 10:15, 15:20, 20:21 (26547433-37; 12, 24, 44, 56,
  60 h). Each chain is afterok. Cut-off for both: 31 Dec 24:00 CET (A13.15).
- **2026-12-16 12:08 CET:** DLI-best-c32m 11:16 COMPLETE (26547431); 16:21 (26547432) running on halmir25. IVF/5 0:5
  (26547433) has all batches and is saving its state. IVF/5 rebuilds are 2.1 times slower on halmir (E-16): 5:10 resubmitted at
  36 h (26552587; the old 26547434 is on a user hold, never to run), 10:15 at 48 h, 15:20 at 60 h. 20:21 (26547437)
  projects to about 66 h: raised to 96 h on the author's OK.
- **2026-12-16 14:29 CET:** IVF/5 0:5 COMPLETE (26547433, exit 0, 8.65 h, SHA256SUMS OK, state saved); 5:10 (26552587)
  running. DLI-best-c32m 16:21 (26547432) running, 3 h in.
- **2026-12-16 21:12 CET:** DLI-best-c32m 16:21 COMPLETE (26547432, exit 0, 8.43 h, SHA256SUMS OK, state saved): DLI-best is
  complete to 100M. IVF/5 5:10 (26552587) still in the batch-5 rebuild, 7.7 h in. IVF/5 is the only A13 arm left. Window
  gates for E1-c32m, DLI-best-c32m and IVF/5 have not been run.
- **2026-12-16, A13 acceptance of E1-c32m and DLI-best-c32m: NOT ACCEPTED** (A13 E-17). The known-answer gate fails in 7 of 8
  windows, because budget 2,000,000 is not a full search at 10M-100M. Every other gate passes. Author decision pending.
  Draft A13.16 and the full-search job are prepared (A13 E-18, `a13/A13_16_KNOWN_ANSWER_DRAFT.md`); then FROZEN by the author on
  16 Dec (`4ac52ae93`). Full-search jobs submitted 21:38 CET: E1 26570653, DLI-best 26570654. The verdict is in `fullcheck.json`. Tell the
  PostgreSQL side about A13.16 before its A13 gates: done, applied there in `6b31d5f` (17 Dec). Its extra input section is prepared in
  `a13/a13_16_inputs_pending.json`; put it into the A13 input list when that is written. 17 Dec: both jobs
  COMPLETE and PASSED; **E1 and DLI-best ACCEPTED under A13.16** (A13 E-19). IVF/5 5:10 (26552587) at 11:17 CET: batch 5 timed pass 74%
  done, projected end about 14:00, limit 01:29 on 18 Dec. pg-dpg 26557171 ended, exit 0.
- **2026-12-17, PostgreSQL second checks.** W3-W5: agreed and RELEASED (`8ab1364`); their document checked (one rounding slip, 7-33% should be 7-32%);
  journal, compendium and evidence index updated. Page reuse (B1, B2): AGREED, 1,138 numbers, 4 of 4 decisions, not yet released. A14.3: see the end of
  `pg_task43_independent/README.md` (first comparison differed in four latency rows through an error here, corrected). When page reuse and A14.3 are
  released: check the documents, then update journal, compendium (PENDING list) and evidence index. Next from that side: part A (AG News, Llama).
- **A13 to disclose:** the full searches ran another binary than the windows (A13 E-19). The final input list uses one `$ROOT` throughout.
- **2026-12-16, A9-PG AGREED and released:** own output `ee7e09790`, PostgreSQL `32c1e68`; 17,725 numbers, 120 of 120
  decisions. Journal, compendium §5 and evidence index updated. Next second checks: W3–W5 and A14.3 on PostgreSQL, when
  their frozen input lists arrive. Commit the own output hash before opening theirs.
- **2026-12-15, PostgreSQL second checks:** F-PG matched cleanup (20 rows + 10 cost cells), M-PG used footprint and A12-PG
  all AGREED, releasable as descriptive. A12-PG's `search_s` was renamed by the author's decision (`search_p50_mean_s`
  there, `search_mean_s` here) and compared again (PostgreSQL `83399cb`). Record: `pg_task43_independent/README.md`.
- **Results compendium:** `research/compendium/` (regenerate with `python3 build_compendium.py`).

## Current state (2026-12-09, ~08:30 CET; kept as written)
- **A14.3:** analysis 26412201 COMPLETE (admission 41/41 with the A14.6 rule; `A14_3.json` sha256
  `afce003c44b46df78ce36dd47107ba65fb43c99737c7fb5d2e965be93d7022bd`, on MetaCentrum under `a10-20261202/analysis/`).
  Input list `a10/a14_3_inputs.json` sha256 `50a5fdfd…2d9b`. Values unread: next is the PostgreSQL independent check,
  then `results/RESULTS_A14_3_DISTRIBUTED_CLI.md`.
- **A13 under A13.11** (b = 10,000 for E1/DLI-best via `E_BUFFER`/`DLI_E_BUFFER`; b_max = 10,240 for CLI/C-CLI via
  `BMAX`): staging `a13-20261204/in-ec7e011f9554` (E1, DLI-best) and `in-68b945051164` (CLI, C-CLI, batched placement).
  - Gates passed: A13.6a parity 26409403 (E1), 26409405 (DLI-best), 26411863 (CLI), 26411866 (C-CLI); C-CLI
    code-equality 26411865 (`a13/compare_runs.py` vs 26377828; output `a13-20261204/gate-checks/`). CLI code-equality
    26411862 running on cl_halmir (reference 26377826): when it ends, run `compare_runs.py` and `qrls 26411864` (the
    CLI pilot is held by its dependency) only if it passes.
  - Pilots: HNSW 26394579 done; IVF/5 26394582 running (batch 5, about 15–20 h total of 60 h); E1 26409404, DLI-best
    26409406, C-CLI 26411867 queued; CLI 26411864 waiting on its gates.
  - Then: `a13/a13_analyze.py pilot` per arm → `a13/GRID_NOTE_DRAFT.md` → the author freezes the grid note → windows.
- **Overnight shepherd:** a session cron job (every 30 min at :07/:37) monitors these; it dies with the session.
- **PostgreSQL:** F-PG remainder re-planned (finish 13–18 Dec), M-PG capped runs, D-PG rerun 26395824 (gate 20 Dec).

## State on 2026-12-08, evening (kept as written)
- **A14.3:** every run measured. Six S = 2 runs that hung after measuring (26364120/22/23/36/37/39) and the walltime-cut
  26364119 (batches 0–16) are admitted under A14.6 (`a10/a14_3_recover.py`, `RECOVERY.json` in each run). The resumed
  part **26394660** (CLI, S = 2, queries 375:500, `--eval-from 17`, side commit `2cb5ef49a`, same source key) is queued.
  When it finishes: `a10_3_make_inputs.py --design cli` → commit `a10/a14_3_inputs.json` → `a10/pbs/a14_3_analyze.pbs`
  (author's go given 8 Dec: "go on") → publish the input list and output hashes to the PostgreSQL agent → fill
  `results/RESULTS_A14_3_DISTRIBUTED_CLI.md`. A dry run admits every other cell (all EPYC 7543).
- **A13:** prepare 26377668 and parity 26377826/28 complete. Pilots 26394576, 26394578–81 (24 h) and 26394582 (IVF/5,
  60 h), 16 CPUs / 192 GB / 400 GB SSD, staging `a13-20261204/in-0d0b3a47529b`, queued. Then
  `a13/a13_analyze.py pilot` → a dated grid note (author freezes it) → window jobs.
- **Queue:** the account's running-job limit is shared with the PostgreSQL agent's F-PG jobs; on 8 Dec all Qdrant jobs
  were queued with "Insufficient amount of resource: queue_list".
- **Local commits not pushed (8 Dec):** `e085ebd97` (A13 analyzer), `5edab7141` (results skeletons, supervisor status)
  and the journal and documentation audit. Push only on the author's "push".
- **PostgreSQL:** F-PG re-plan approved 8 Dec (363 jobs, finish 13–18 Dec); M-PG capped runs 26399722–39; D-PG rerun
  26395824; page-leak job 26399688 failed at start (fix staged). Qdrant's independent Task 4.3 analyzer:
  `dli/final_benchmark/pg_task43_independent/`.

- **2026-12-09 overnight (shepherd every 30 min, author's authorisation):** A13.11 decided (b = 10,000 for E1/DLI-best,
  b_max = 10,240 for CLI/C-CLI). b = 5,000 pilots 26394576/78 and C-CLI 26394581 deleted. Submitted: E1/DLI-best parity
  gates 26409403/05 → pilots 26409404/06; CLI/C-CLI equality gates 26411862/65 (b_max 500, compare with 26377826/28 via
  `a13/compare_runs.py`), parity gates 26411863/66, pilots 26411864/67. CLI batched placement committed `68b945051`
  (bit-identical; routing 12–20× faster for C-CLI). A14.3 resumed part 26394660 running on EPYC 7543.

- **2026-12-09 03:19 CET:** 26394660 complete and gated; A14.3 input list frozen (`a10/a14_3_inputs.json`, 41 runs,
  sha256 `50a5fdfd…2d9b`); analysis 26412201 submitted (commit `37ff3729c`, A14.6 admission). Next: its output hash →
  PostgreSQL independent check → `RESULTS_A14_3_DISTRIBUTED_CLI.md`.

- **2026-12-09 04:20 CET:** A14.3 analysis 26412201 COMPLETE (admission 41/41; `A14_3.json` sha256 `afce003c…22bd`),
  held for the PostgreSQL independent check (inputs sha256 `50a5fdfd…2d9b`). A13.6a gates at b = 10,000 PASSED for E1
  (26409403) and DLI-best (26409405); pilots 26409404/06 queued.

## State on 2026-12-07 (~21:00 UTC; kept as written)
- **Released:** primary, A8, A9, A10.1, A10.2, A10.3, A11, A12, and (7 Dec) A14.1, A14.2, A14.4 (each with two-analyzer agreement). Task 4.3 is answered
  on Qdrant. **Integration:** `research/INTEGRATION_STATUS.md` (both engines; A15 crash injection passed every trial:
  DLI-best 8/8, CLI 32/32, C-CLI 32/32).
- **A16 (snapshots and shard transfer), 2026-12-07:** two defects found in-process and fixed (`b27b02a1c`: DLI
  descriptor in shard snapshots and restores; snapshots of DLI/CLI collections hold back segment updates so no stray
  temporary segment); two-node cluster runs 8/8 pass (`a16/summary.json`, `INTEGRATION_STATUS.md` §7). Local build
  only (debug server); documented in `RESULTS_A16_SNAPSHOTS_TRANSFER.md`, pushed 7 Dec.
- **A13 (scale), 7 Dec:** 100M data in the CODA group folder (`/auto/projects-du-praha/coda/datasets/sisap24`), md5
  verified (job 26376629), branch recorded (A13.9). A13.10 frozen: CLI and C-CLI added, IVF/5 jobs up to 60 h, no
  S-LMI. Jobs: prepare 26377668 (plan over the first 100M of 102.1M rows), CLI/C-CLI parity gates 26377826/28 (staging
  `a13-20261204/in-0d0b3a47529b`). Next: when prepare passes, six `pilot` jobs (one per arm; validation panel only),
  then the grid note, then the windows. See `a13/A13_ENGINEERING.md`.
- **A14 (CLI and C-CLI in A12 and Task 4.3), frozen 2026-12-06:**

  | Part | State | Jobs |
  |---|---|---|
  | A14.1 A12 for CLI | complete, held for the independent check | 26333985 (`A14_1.json` 1b5e613c…) |
  | A14.2 memory | complete: base, builds (CLI knob 20,000, C-CLI 7,000), 6 evaluations on EPYC 9474F at B + {1, 0.5, 0.25}·F, each 3,000/3,000 consistent; values held | 26334069–72, 26347795–800 |
  | A14.3 distributed | gates PASSED (24,192/24,192 rows, CLI and C-CLI; reruns of 26334163/64, which lacked a scratch directory); 40 main runs submitted 7 Dec (per arm: S = 1 8×125, S = 2 8×125, S = 4 4×250 queries; turin = EPYC 7543); 26364108 died on node turin52 before its script ran (Exit −2, no data) and was rerun as 26366195; the 17 still queued were lowered to 48 GB per node (author, A10.3b deviation in the manifest) | 26347786/89; 26364108–47, 26366195 |
  | A14.4 filtering | 34/34 runs complete with gates; analysis COMPLETE (`A14_4.json` 8d06460a…1d90), held for the independent check | 26336633–68; analysis 26364106 |

  Next: A14.4 analysis output → Codex cross-check (Family F-CLI, 22) → results document; A14.3: re-project the main
  runs after their first batches, then inputs (`a10_3_make_inputs.py --design cli`), `dli/final_benchmark/a10/pbs/a14_3_analyze.pbs`, Codex
  cross-check; A14.1 and A14.2: Codex cross-check, then results documents.
- **PostgreSQL (Codex):** F-PG amendment (HNSW relaxed_order after the diagnostic: coverage failures 20.1% strict vs 2.3%
  relaxed; coverage-gate scope) and grids decided by the author 6 Dec; 100K rehearsal running (40 single-set jobs,
  26347802–42; above the 12-job cap, recorded as the author's choice). M-PG, D-PG next; D-PG gate 2026-12-20. Open: the
  page-leak re-measurement.

## Standing rules (unchanged)
- Never invent measurements. Preregister before primary data; never move a threshold after seeing data.
- Report failed gates. Never rerun silently: every rerun is recorded in the campaign's `dli/final_benchmark/a10/PBS_MANIFEST.json`.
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
- 8 Dec: see "Local commits not pushed" above. Everything before them is pushed (last pushed `c6a38f171`).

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
- **A11 analysis** run on MetaCentrum (26295335); CPU models differ across query parts (noted in `dli/final_benchmark/a10/a11_inputs.json`).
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
   commit it, stage, and run `dli/final_benchmark/a10/pbs/a10_3_analyze.pbs` (needs authorisation): it re-checks every run's checksums (except
   `node-*.log` for persist-fault runs) and gates on the published plan, then `dli/final_benchmark/a10/a10_3_analyze.py` (Family D, 18; S = 8
   "not run"). Codex's independent analyzer (PostgreSQL repo `a10_3_independent/`) then cross-checks. Both tools were
   tested 2026-12-05 (synthetic runs; the builder also on the two real HNSW runs with `--partial`).
2. **A11:** released (`RESULTS_A11_LATENCY.md`, journal Part XXIII), including the Stage B equality share (§2a,
   26296497, agreed by Codex's recount 26301355; W2 CLI 31.2% equal, cause not established). Open question: why DLI-best's per-batch latency swings (W1 10.6–41.8 ms; W2 odd/even 6 vs 11 ms).
3. **C1:** DONE 2026-12-05. Codex agreed on all three groups (26296594, primary retry 26301624); the seven moved
   imagenet rows of `RESULTS_A9_CROSS_DATASET.md` are updated; outcome in the final-benchmark manifest.
4. **A12:** cross-check AGREED (A12.4, 26296594). `RESULTS_A12_SECONDARIES.md` RELEASED 2026-12-05 (secondaries,
   amortized cost, translation table; author reviewed); journal Part XXIII updated.
5. **A13:** UNBLOCKED 2026-12-07. The data are in the CODA group folder (not `fi-lmi-data`); md5 verified (26376629);
   100M branch recorded (A13.9); A13.10 frozen (CLI/C-CLI added, IVF/5 jobs up to 60 h, no S-LMI). Prepare 26377668
   (32 CPUs, 128 GB) and CLI/C-CLI parity gates 26377826/28 submitted; then six `pilot` jobs, the grid note, `window`
   jobs per arm (≤ 24 h; IVF/5 ≤ 60 h). Stop rule: not complete by ~2027-01-10 → reported as not completed.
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
