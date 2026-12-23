# A13 engineering (PREREGISTRATION.md §A13, A13.6a)

Started 2026-12-04 at the author's request, before the 100M data are available.

| Piece | Where | State |
|---|---|---|
| A13.1 data | the CODA group's copy (`/auto/projects-du-praha/coda/datasets/sisap24`) | **available since 2026-12-07:** md5 verified on MetaCentrum (job 26376629), 100M branch recorded (A13.9). The download job 26277053 had failed (official URL 404) |
| HDF5 → flat Float16 corpus / float32 queries | `a13_plan.py convert` (rows or column-major datasets, dataset found by shape) | done, tested |
| W1-100M plan and gold (A13.2) | `a13_plan.py plan`: 10% + 20 batches insert-only, gold at batches {0, 5, 10, 15, 20} in one streaming pass | done, tested |
| Official-gold overlap at batch 20 (descriptive) | `a13_plan.py check-official` | done |
| E-1 parallel evaluation | `eval_map`, `DLI_EVAL_THREADS` (work passes only) | done (`94e7949aa`) |
| E-1 parity gate (A13.6a) | `DLI_EVAL_PARITY=1`: the same snapshot re-evaluated on one thread, rows must match | done, local check passes (DLI-best, HNSW, IVF) |
| E-2 ingest across jobs | `DLI_P3_COLLECTION_ROOT` (load if present), `DLI_P3_BATCH_WINDOW=lo:hi`, reopen gate on the live-set digest | done, local check passes |
| Jobs | `pbs/a13.pbs`: `parity` (1M W1, now), `prepare` (data), `window` (state on shared storage, atomic swap) | written |
| Analysis (written 2026-12-08, before any A13 row) | `a13_analyze.py`: `pilot` (A13.4 bracketing per arm at batches 0 and 5, validation panel), `gates` (per window part: ledger, reopen, completeness, monotone work with A3.3, known answer, timed = work), `families` (A-100M, B-100M, CLI-100M, exploratory C-CLI/CLI; `analyze_final` estimator unchanged) | tested on synthetic parts (`test_a13_analyze.py`, 5/5) |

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

## A13.10 additions (2026-12-07)

- **Data:** the CODA group's SISAP 2024 copy (md5 verified, job 26376629); 102,144,212 rows, plan over the first 100M
  (`--rows 100000000`). `prepare` job 26377668.
- **CLI and C-CLI arms** (`cli_collection_workload`, built with `cli-research`, cache key `<key>-cli`): E-2 resume
  (`DLI_P3_COLLECTION_ROOT`, `DLI_P3_BATCH_WINDOW`, reopen gate on the live-set digest and the CLI state) and E-1
  parallel work pass with the parity gate (`DLI_EVAL_THREADS`, `DLI_EVAL_PARITY`). Local checks on a synthetic plan
  (12,000 rows, 3 batches, 16 queries): for C-CLI and for CLI, a run split into two jobs equals the uninterrupted run
  on every row (48/48 per batch, maintenance paths and bucket counts equal), and the parity gate passes on every batch.
  The parallel work pass on 8 threads took 0.75-2.1 s against 6.9-10.6 s on one thread.
- **`pilot` mode** (A13.4): batches 0-5, validation panel only at batches 0 and 5; no test row, no timed pass, no state.
- **Known cost:** the CLI harness inserts one point per update (reproducible offsets); A14.3 measured about 1.6 ms per
  point, so about 45 h of writes per CLI arm at 100M, spread over several windows.


## A13.11 additions (2026-12-09)
- **Bucket sizes:** `DLI_E_BUFFER` (harness, default 5,000) and `a13.pbs` `E_BUFFER=10000`, `BMAX=10240`.
- **CLI placement in batches** (`cli_core.rs`, `routing.rs`): upserts are queued and placed in batches of up to 1,024
  under one router (centroid or MLP scores computed block by block, bit-identical to scoring one at a time); searches,
  censuses and snapshots taken while upserts are queued see them where they will be placed. Tests: bitwise kernel and
  batch routing (unit), and `cli_batched_placement_is_bit_identical` (byte-identical state, searches and snapshots for
  batches of 1, 7 and 1,024 on 1 and 4 threads). Local timing (Intel 285H, 16 threads), routing per insert:
  C-CLI 1.23 → 0.105 ms at 3,409 buckets, 8.6 → 0.47 ms at 17,000; CLI (MLP) 0.071 → 0.026 ms and 0.47 → 0.092 ms.
- **Code-equality gate:** `compare_runs.py` compares a new parity run at b_max 500 with 26377826/28 (rows and
  maintenance records, timing fields excluded).

## E-2 resume, redone after the CLI change (2026-12-09)
- **Found:** a run split into windows equalled the uninterrupted run on every search row, but a reopened window replayed
  WAL operations its segments already held: the segment's deleted count rose by the previous batch's deletes, and the
  MLP CLI's drift signal `h_batch` shifted (5.4389 against 5.4445 on the synthetic plan). The old code (`0d0b3a475`)
  shows exactly the same, so it predates the batched placement; it was not compared by the A13.10 local check.
  A14.2 (reopened, no inserts after) and A14.3 (no reopen) are not affected.
- **Cause:** the window ended with `stop_gracefully()`, which flushes nothing; a plain flush did not help either, since
  only the update handler's flush worker acknowledges the WAL.
- **Fix:** `LocalShard::flush_and_ack_for_test` (one pass of the flush worker: flush the WAL and every segment, persist
  clocks, acknowledge the WAL) at the end of every window, in `cli_collection_workload` and `dli_phase3_workload`.
- **Check (synthetic plan, 12,000 rows, 3 batches with 5% deletes; split 0:2 + 2:3 against uninterrupted):**
  CLI and C-CLI: 192/192 rows equal, `h_batch` and deleted counts equal, no other per-batch difference (apart from the
  per-process step counter). DLI-best (b = 200): 240/240 rows equal and identical levels; publications and segment
  listings differ only in random UUIDs and timings, as between any two runs.
- **Consequence:** A13 window jobs must use a commit with this fix (the pilots, which never reopen, are unaffected).

## Static rebuild wait (2026-12-09)
- The IVF/5 pilot 26394582 failed after 9 h 17 min: "static optimizers did not settle" at batch 5. The harness waited at
  most 4 h (hard-coded) for a static rebuild; batch 0's rebuild of 10M points with 10,000 lists took 3.1 h, so the
  32.5M rebuild did not fit. `DLI_P3_SETTLE_LIMIT_S` now sets the wait (default 4 h, unchanged for every earlier
  study); `a13.pbs` passes 180000 (50 h) for IVF/5. Rerun 26413575 (commit `d0d9ada63`).
- Projection: if a rebuild grows with the data, one at 100M takes roughly 30 h; windows must start with a rebuild batch
  so it never meets a window end.

## E-5 Thread count (found 2026-12-09)
MetaCentrum appends `ompthreads=1` to every `select`, and PBS then exports `NCPUS=1` (and `OMP_NUM_THREADS=1`).
`a13.pbs` used `NCPUS` for `QDRANT_DLI_BUILD_CPUS` and `DLI_EVAL_THREADS`, so every A13 job up to this date ran its
build and work pass on one thread (measured: E1 pilot 0.85 cores on average, DLI-best 0.94, C-CLI 1.9 of 16). The
A13.6a parity gates therefore compared one thread with one thread and never tested parallel evaluation. Fix
(`c580ae302`): `NCPUS=${PBS_NCPUS}`; `OMP_NUM_THREADS` stays 1 (torch training unchanged). Author's choice, "fix
forward": the running DLI-best (26409406) and C-CLI (26411867) pilots finish on one thread (their purpose, whether the
frozen grid brackets the 0.90 crossing, does not depend on speed); the queued CLI and IVF/5 pilots were deleted and
resubmitted on the fix (26425237, 26425238); the four parity gates are rerun with real threads (26425233–36), and each
rerun's rows must equal its one-thread gate's (`compare_runs.py`), which also tests that build threads change no
result. No window job runs before those comparisons pass. Pilot wall times before the fix are one-thread times.

## E-6 One CPU model for timed jobs (author, 2026-12-10)
A13 windows had asked only for `cpu_vendor=amd`, so they landed on any AMD node: the first E1 and DLI-best windows on
halmir24/25 (AMD EPYC 7543), the first HNSW window on vinca2 (EPYC 7302P), and the IVF/5 pilot on zenon3 (EPYC 7351,
2017; 6 h 42 m still in batch 0, against 3 h 15 m for the whole batch on one thread of an EPYC 9554). Windows time
latency (Family B-100M compares DLI-best's latency with HNSW's), so the author pinned A13 to one CPU model: **every
later A13 window and pilot requests `cluster=halmir`** (31 nodes, AMD EPYC 7543, 1 TB each; the same CPU model as
A10.3 and A14). The HNSW window (26434007) and the IVF/5 pilot (26425238) were deleted and resubmitted on halmir
(26437653, 26437654); the E1 and DLI-best first windows and the CLI pilot (turin25) were already on EPYC 7543.
`a13_windows.py chain` now emits `cluster=halmir` and 384 GB (`--mem` for later windows).

## E-7 Author's advance decisions, 2026-12-10 ~22:30 CET (before leaving overnight)
- **IVF/5 grid:** if the IVF/5 pilot (26437654) brackets 0.90 inside the staged nprobe grid (1 … 8,192, 10,000) at
  both batches 0 and 5, the agent may freeze the IVF/5 grid unchanged as dated note A13.14 ("frozen by the author's
  advance approval of 2026-12-10") and submit its first window. Any other pilot outcome (a bound, not attained, a
  failure) waits for the author.
- **Memory (exception to E-3's 384 GB, A13 windows only):** when a window's measured peak projects the next window
  above 384 GB, that window requests up to 768 GB (halmir nodes have 1 TB). Recorded per job with the projection.

## E-8 ENOMEM with memory free (2026-12-11)
DLI-best window 2 (26440108) failed in DLI maintenance at 46M live points with "Out of memory, free: 216845631488,
IO Error: Cannot allocate memory (os error 12)", while its PBS memory (236 GB) and process RSS (158 GB) were under
the 384 GB request. A failing allocation with memory free points at a limit on address space or on the number of
memory maps, not at resident memory: Qdrant memory-maps its vector and index files, so its virtual size grows with
the collection. The jobs did not record their limits, so this is a hypothesis. Engineering response: `a13.pbs`
(`38118b1dd`) writes `limits.txt` per job (`ulimit -a`, `vm.max_map_count`, overcommit settings, CommitLimit, the
cgroup limit); the window is rerun from its intact state at 768 GB (A13 E-7) as 26450007. If the rerun fails the
same way, `limits.txt` decides the next step; the author is told before any second rerun.

## E-9 CLI timed pass at the W@0.90 point only (author, 2026-12-11)
The CLI harness's single-thread timed pass timed all 18 budgets for every query (C-CLI: about 33 s per query, about
9 h per evaluated batch at 10M), so CLI windows could not fit 24 h. The A13 latency estimand is the single-thread
latency at the W@0.90 grid point (A13.4), and CLI latency is descriptive (A13.10). With `CLI_TIMED_KNOBS=w090`
(set for CLI and C-CLI by `a13.pbs`), the timed pass times only the first budget whose summed G1 hits on the same
batch's work pass meet C1 (10·S ≥ 9·Σk_eff); the timed = work gate applies to that budget. Default behaviour (every
budget) is unchanged for every other study. Local check (synthetic 12,000-row plan, 3 batches, C-CLI): timed rows only
at budget 100, which is the C1 crossing at both evaluated batches; test passes. C-CLI window 1 (26446623) keeps its
full timed pass (it fits); CLI window 1 (26446620, on course to exceed 24 h) is replaced on the new code.
- **E-8 update (2026-12-12 03:20 CET):** the rerun 26450007 started on halmir23 and recorded its limits
  (`limits.txt`): virtual memory (`ulimit -v`) **unlimited**, resident-memory limit 805,306,368 kB (the 768 GB request),
  `vm.max_map_count` 655,350, `overcommit_memory` 0 (heuristic), CommitLimit 544,654,820 kB. So an address-space cap is
  ruled out for this node class; what remains for the first failure is the map-count limit or one very large allocation
  under the overcommit heuristic. If the rerun passes batch 9 (where 26440108 failed), that is recorded; if it fails the
  same way, the map count is checked next (count of the process's mappings at failure).
- **E-8 outcome (2026-12-12):** the rerun 26450007 completed batches 5–10 at a 768 GB request (peak 255 GB), passing
  batch 9 where the first window failed. The ENOMEM is therefore treated as a memory-request effect at 384 GB (the
  limits record rules out an address-space cap); every later DLI-best window requests 768 GB (E-7).

## E-10 Storage quota and a second ENOMEM (2026-12-12)
- **Quota:** C-CLI's window 2 (26467298) completed batches 5–10 and then failed at its state save with "Disk quota
  exceeded" on budejovice1. The filesystem has 469 TB free, so this is the user's quota; the quota service did not
  answer, so its size is unknown. Every window writes a state of hundreds of GB, so all queued A13 jobs were put on
  hold (qhold) until space is freed or the quota raised (author's decision; MetaCentrum support).
- **ENOMEM again:** E1's window 3 (26457129) failed in maintenance at about 64M live points with the E-8 error, at the
  512 GB request the agent had set at 12:50 to help scheduling. DLI-best passed the same region only at 768 GB, so the
  lowering was wrong. The held DLI-best and HNSW windows were restored to 768 GB; E1 is rerun at 768 GB. **Rule from
  now on: every A13 window above 50M live points requests 768 GB.**
- **E-10 resolution (author, 12 Dec): outputs move to brno2.** `a13.pbs` (`6d07cb753`) takes `A13_OUT_ROOT`; every
  A13 job from now on writes its run directory, saved state and PBS logs under `/storage/brno2/home/nico/a13-20261204`
  (its own quota), and reads the corpus, plans and cached binaries from budejovice1. A window loads its state from the
  brno2 root if present, else from the old budejovice1 state, which the job never changes. Old budejovice1 states
  are deleted only with the author's OK, after each arm's first brno2 state is saved. The author deleted the failed
  partial copy `state/C-CLI.tmp-26467298…` and `conda-pkgs/` (12 Dec). **Analyses read run directories from both roots;
  the manifest names each.**

## E-11 ENOMEM with memory free: monitoring (2026-12-14)
- **Observation.** DLI maintenance fails with `IO Error: Cannot allocate memory (os error 12)` while the node has
  memory free: 26440108 (384 GB, 216 GB free, 46M live), 26457129 (512 GB, 276 GB free, ~64M), 26483139 (768 GB,
  559 GB free, during batch 11 after resuming at 55M). DLI-best's pass at 768 GB (26450007) was therefore not evidence
  that memory fixes it; E-8's "resolved at 768 GB" is withdrawn.
- **Ruled out:** overcommit (mode 0), `ulimit -v`/`-l` (unlimited), mapping count from segments (DLI-best has 5 segments),
  locked vectors (DLI destinations are `ChunkedMmap`).
- **Action (author, 14 Dec):** `a13.pbs` (`07967e898`) sets `RUST_BACKTRACE=1` and samples every 60 s the test process's
  virtual size, RSS, swap, threads and mapping count, the job cgroup's memory (current, max, events), MemFree and
  Committed_AS, into `procmon.tsv`. Benchmark code unchanged. DLI-best 11:16 rerun (26509079) and E1 11:16 (26509080)
  carry it; whichever fails first names the limit.
- HNSW complete through batch 20 (26483140). `qsub` accepted 16 h walltime for the CLI/C-CLI 16:21 windows
  (26509081/82), although `qalter` had refused values below 20 h.
- **Likely cause found (14 Dec, before any instrumented run started).** The benchmark runs as a test binary, whose
  dependencies are built with the `testing` feature. In that build `segment`'s vector `CHUNK_SIZE` is **512 KiB**
  (`lib/segment/src/vector_storage/common.rs:24-29`; production 32 MiB), and every chunk file is a separate memory
  mapping. DLI-best's saved state (after batch 10, 55M live) holds about 161,000 chunk files, 139,768 in its largest
  segment (341 vectors per chunk). A level merge maps its sources and a destination of similar size at once, so the
  process approaches the node's `max_map_count` (655,350), where `mmap` fails with ENOMEM whatever memory is free.
  This fits all three failures (46M, ~60M and ~64M live) and why 10M studies never hit it (about 29,000 chunks).
  To be confirmed by the instrumented runs' `maps` column. Search results and scored work do not depend on chunk size;
  latency might, slightly. All A13 arms so far, and A10–A12, ran with 512 KiB chunks.
- **Confirmed (14 Dec, instrumented runs).** Both reruns failed in DLI maintenance with ENOMEM and about 550 GB free,
  the process's mapping count at the limit: DLI-best 26509079 (batch 11; 597,361 maps 20 s before the failure) and
  E1 26509080 (after batch 12, 64M live; 645,480 maps 45 s before; `max_map_count` 655,350). RSS stayed at about
  140 GB. Neither saved its state; the states after batch 10 are unchanged. The cause is the test build's 512 KiB
  chunk size, not memory. Options for the author are listed in HANDOFF (2026-12-14 15:45); no change made.
- **Author's decision (14 Dec): restart with 32 MiB chunks plus a batch-10 fallback (A13.15).** Test builds read
  `QDRANT_TEST_VECTOR_CHUNK_BYTES` for every newly created chunked mmap vector storage (`common.rs`
  `new_storage_chunk_size`; existing storages keep the size in their `config.json`). `a13.pbs`: `A13_CHUNK_BYTES`,
  `A13_STATE_TAG` (separate state, no fallback to the untagged one), `A13_PARITY_REF` (in-job `compare_runs.py`),
  and `chunk-sizes.txt` with a check before every save. Gates 26516204/09; windows 26516205-08 (E1), 26516210-13
  (DLI-best). At 100M about 4,600 chunk files per arm.
- **Fix holding (15 Dec 11:45 CET).** Both 1M gates passed (26516204, 26516209: every compared row and record equal
  to the 512 KiB runs). E1 at 32 MiB has run past 73M live, beyond its 64M failure point, with at most 15,910 mappings
  so far (645,480 before). CLI and C-CLI, still at 512 KiB, reached about 591,000 mappings in their last windows and
  finished their batches below the limit.

## E-12 A file vanished during the evaluation copy: DLI-best 5:11 (2026-12-14)
- **What failed.** 26516211 (DLI-best, 32 MiB, batches 5-10, halmir23) exited 101 at 20:58 UTC after 52 min of the
  test. It resumed correctly after batch 4 (28M live), then panicked at batch 5 before writing that batch's record:
  `copy_dir` (`dli_sisap_scaling_benchmark.rs:2745`), `Os { code: 2, kind: NotFound }`. No evaluation row was written.
- **Not E-11.** At the last sample the process had 12,919 mappings and the node 661 GB free.
- **Mechanism.** For each evaluated batch the harness flushes the live collection and copies its directory to a frozen
  copy that is then searched. `copy_dir` lists a directory and then copies each entry; a file removed in between makes
  the copy fail. The harness waits for DLI maintenance to settle first, but does not exclude a later removal by the
  collection. Which file vanished, and what removed it, is unknown: the panic does not name the path. (Inferred from
  the code and the backtrace, not reproduced.)
- **Precedent.** Job 25888671 failed the same way at batch 18 and passed when rerun unchanged (25908996; see
  DEVELOPMENT_JOURNAL).
- **Effect on results.** The error stops the job, so it cannot silently change a row. The state after batch 4
  (26516210) is unchanged. The dependent windows 26516212 and 26516213 never ran.
- **Action (author, 15 Dec).** Rerun unchanged, same stage `7df1cdc11844`: 26532151 (5:11), 26532152 (11:16),
  26532153 (16:21), chained with afterok. No code change. The race can recur at any evaluated batch (5, 10, 15, 20).
  If it does, the next step to propose is a harness change that names the missing path and retries the whole copy.

## E-13 C-CLI killed during its final state save (2026-12-15)
- 26509082 (C-CLI, batches 16-20) reached its 16 h walltime at 07:55 CET while saving the state after batch 20. Loading
  the state had taken 2 h 17 min and the test 12 h 09 min; the save had run for about 1 h 35 min.
- The test had already passed, and batch 20 has 18,000 work rows and 1,000 timed rows. The job has no `COMPLETE.json`
  and no `SHA256SUMS`, so its output needs a review before it is accepted. No later window needs the missing state; the
  state after batch 15 is intact. The partial copy `state/C-CLI.tmp-26509082...` is left in place.
- **Cause:** the walltime was too short for copying a state made of 512 KiB files.
- **CLI too (15 Dec, 13:52 CET).** 26509081 (CLI, batches 16-20) was killed at 16 h, ten minutes after its state copy
  finished and while the previous state was being deleted. Same standing: all batch-20 rows written, no `COMPLETE.json`.
  **`state/CLI` is mislabelled:** it is the copy made after batch 20, but `A13_STATE.json` still says `10:16`, because the
  label is written after the deletion. No later window loads it.

## E-14 The window gate did not know about E-9; blind review of killed windows (2026-12-15)
- **Gate code, not the rule.** `a13_analyze.py gates` (8 December) required timed rows at every knob. Since E-9 (author, 11
  December) CLI and C-CLI time only the W@0.90 grid point, and "the timed = work gate applies to that budget". The code
  would have failed every such window. It now accepts, for CLI and C-CLI only, either the full grid or exactly the first
  budget that reaches 0.90 (C1), with equal answers; no timed row only if no budget reaches it. Every other arm still
  needs every knob. No threshold, family or estimator changed; `analyze_final.latency_at` already looks the budget up by
  value. Found and fixed before any A13 test row was read; the new test fails on the old code.
- **The second analyzer of A13** (PostgreSQL `7927255`) may hold the same assumption; its side should check.
- **Blind review** (`a13_review_window.py`, author's OK 15 December): for the two E-13 windows. It checks what
  `COMPLETE.json` and `SHA256SUMS` would have attested (benchmark and process exit, binary, settings, CPU and plan equal to the
  previous accepted window, whole JSON lines, no result written after the save started, only the window's batches) and the frozen gates. It
  prints pass/fail, row counts and file hashes, never a recall, work or latency value, because A13.15 must be final first.
- **Result (15 Dec, 19:24 CET): both windows pass, 19 of 19 checks** (C-CLI 26509082, CLI 26509081): 18,000 work rows and
  1,000 timed rows each at batch 20, every frozen gate, same binary, settings and CPU model as the previous window, and
  no result file newer than the end of the benchmark. File hashes were taken after the fact (post hoc) and are in the
  manifest. Nothing was written into the run directories. Only the state save was lost, which no later window needs.
- **Accepted by the author (15 Dec), before any A13 test row was read.** Both windows count as valid A13 parts. To disclose with
  the CLI and C-CLI results: the two jobs were killed at walltime during the final state save, so they have no completion
  record, and their checksums were taken afterwards.

## E-15 DLI-best 11:16 could not reach brno2; E1 complete; IVF/5 pilot brackets (2026-12-16)
- **Failure.** DLI-best 11:16 (26532152) ended 7 s after it started on halmir25 (15 Dec 22:17 CET) with "mkdir: cannot
  create directory '/storage/brno2': Permission denied". The node had no access to the brno2 storage at that moment. PBS
  could not return the log there either; it was read from the node's undelivered spool. The benchmark never started and
  the state after batch 10 is intact. 16:21 (26532153) was dropped with it. On 16 Dec 03:07 CET the same paths were readable
  from halmir25, so the fault was temporary; why access was missing is not known. Not a DLI, memory or harness failure.
- **E1 restart complete** (26516208): all 20 batches at 32 MiB chunks, at most 19,855 mappings. E-11's fix held to 100M for E1.
- **IVF/5 pilot complete** (26483142): brackets 0.90 at batches 0 and 5; grid frozen unchanged as A13.14 (E-7).
- **IVF/5 primary, projection (not a measurement).** Rebuilds took 2.0 h at 10M and 4.7 h at 32.5M (hildor). At the
  32.5M rate: about 8, 11 and 15 h at 55M, 77.5M and 100M. The timed pass runs every nprobe twice on one thread (warm,
  then timed); from the pilot's summed search times (1.6 h at 10M, 5.1 h at 32.5M) that is about 3, 10, 17, 24 and 31 h
  per evaluated batch. Windows with at most one rebuild each: 0:5 about 6 h, 5:10 16 h, 10:15 27 h, 15:20 37 h, 20:21 48 h;
  about 134 h in all, every window under A13.10's 60 h. halmir may be faster or slower than hildor.

## E-16 IVF/5 is slower on halmir; new projection and longer walltimes (2026-12-16)
- **Measured** in window 0:5 (26547433, halmir15): the 10M rebuild took 14,990 s against 7,128 s in the pilot on hildor
  (2.10 times); the timed stage at batch 0 took 12,220 s (3.4 h; E-15 projected 3.1 h).
- **Projection from these two factors (not a measurement),** rebuild plus timed pass plus about 1.5 h of other work:
  5:10 about 22 h, 10:15 37 h, 15:20 52 h, 20:21 66 h. E-15's table is superseded.
- **Walltimes raised within the approved terms (at most 60 h):** 5:10 24 -> 36 h (resubmitted as 26552587, because PBS
  refuses a change of queue), 10:15 44 -> 48 h, 15:20 56 -> 60 h. 20:21 does not fit 60 h: raised to 96 h
  on the author's OK (16 Dec), an exception for this window only.

## E-17 Acceptance of the E1 and DLI-best 100M windows: the known-answer gate fails, NOT accepted (2026-12-16)
*Script `a13_accept.py` (commit `e69a64175`, before its first run); outputs `../derived/a13_accept_E1.json` (`fbdb068e...`) and
`../derived/a13_accept_DLI-best.json` (`4541dbe9...`). No W@0.90, latency or ratio between arms was computed or read.*

- **Result.** Seven of eight windows fail one frozen gate: mean G1 recall >= 0.999 at the last budget, 2,000,000.

| Batch (live) | E1 | DLI-best | Share of live points scored at budget 2,000,000 |
|---|---:|---:|---:|
| 0 (10M) | 0.9990 (pass) | 0.9984 | about 20% |
| 5 (32.5M) | 0.9959 | 0.9974 | about 6% |
| 10 (55M) | 0.9955 | 0.9939 | about 4% |
| 15 (77.5M) | 0.9931 | 0.9920 | about 3% |
| 20 (100M) | 0.9920 | 0.9902 | about 2% |

- **Everything else passes** in all eight windows: ledger, reopen, completeness, monotone work, timed = work, checksums, same
  binary, settings, CPU model and plan, and batches 0-20 covered once. The stored-vector read-back (section 6 gate 3), which
  `a13.pbs` never ran, passes: 2,000 of 2,000 sampled vectors per arm bit-identical (batches 0 and 20).
- **Cause: the last budget is not a full search at this scale.** Section 6 asks for the known answer "at full search". Budget
  2,000,000 was a full search at 1M. The grid note A13.12 (and the code) carried the word "exhaustive" over to 10M-100M,
  where it is false. The error was in the grid note from 10 December; no check caught it. The gate therefore did not test
  what it was written to test, for E1 and DLI-best.
- **Evidence that the index is complete (post hoc, not a replacement for the gate).**
  - The harness locates every *source-gold* neighbour in the index and stops if one is missing or present twice: all 30 for all
    1,000 test queries, at every evaluated batch, for both arms. (Corrected the same day: first written "plan-gold". The gate uses the
    stored gold, which differs in about 80-100 of 30,000 neighbours per batch; those are not located one by one.)
  - With the same binary, the 1M parity runs (26516204, 26516209) score every live point at this budget and reach recall 1.0.
- **Not shown:** that a real full search on the 100M collection returns the exact answer. The states after batch 20 are saved
  for both arms, so it can be run for batch 20. The states of earlier batches were overwritten.
- **Section 6 gate 5** (native equals control) was not evaluated: A13 ran no control policy.
- **Status.** Both arms stay NOT ACCEPTED. The author decides between a full-search run and a dated amendment. Any amendment must
  say that these recall values had been seen.

## E-18 Prepared, not submitted: a real full search on the saved 100M states, and draft A13.16 (2026-12-16)
- **Draft amendment:** `A13_16_KNOWN_ANSWER_DRAFT.md`. Not in force; E1 and DLI-best stay NOT ACCEPTED.
- **Code.** `dli_65k_selection_frontier` (test code) takes the G1 tie files, so a replay of a saved shard reports G1 recall. No engine,
  routing or scoring change. `pbs/a13_fullcheck.pbs` copies the state after batch 20 to scratch and replays it; it never writes to
  the saved state. `a13_fullcheck.py` gives the verdict; `test_a13_fullcheck.py` passes.
- **Local end-to-end check** (synthetic plan, 11,410 live points, 16 queries, buffer 500, both arms): the full search scores every
  point, recall 1.0, the window's rows are reproduced, and DLI-best native equals the control in 48 of 48 rows. A replay at a partial budget is
  rejected. `a13_fullcheck.pbs` itself has only been syntax-checked.
- **Miss attribution on the finished windows** (`../derived/a13_attribution.json`, `16636035...`): passes at all 10 evaluated batches.
  125,623 of 180,000 rows miss at least one G1 neighbour; every loss is covered by unsearched buckets or a source/stored gold
  difference.
- **CLI and C-CLI:** 0.9997-1.0000 at budget 2,000,000 in every window, also without a full search.
- **Frozen and submitted (21:38 CET).** The author froze A13.16 (commit `4ac52ae93`) and approved both jobs: E1 26570653, DLI-best
  26570654, from that commit.
- **Second analyzer (17 December).** The PostgreSQL side applied A13.16 (its commit `6b31d5f`) before opening any A13 output and asked for an
  `a13_16` section in the input list: `a13_16_inputs_pending.json`. The two acceptance records are staged read-only in
  `accept-7e935124f/` beside `runs/`, hashes equal to `../derived/`. Parity runs and all windows of both arms used one binary.

## E-19 Full search at 100M passed; E1 and DLI-best accepted under A13.16 (2026-12-17)
- **Jobs.** E1 26570653 (halmir15, 05:14 CET, 50 min) and DLI-best 26570654 (halmir24, 05:22 CET, 55 min), both exit 0, one attempt each.
  SHA256SUMS verified (files `59635bb3...` for DLI-best). Verdicts: `../derived/a13_fullcheck_E1.json` (`d7b7c23f...`) and
  `../derived/a13_fullcheck_DLI-best.json` (`d7ba2795...`).
- **Point 2 (batch 20), both arms PASS.** At budget 200,000,000 each of the 1,000 test queries scored 100,000,000 distinct live points and
  found 30 of 30 G1 neighbours (mean 1.0). The replay at 2,000,000 reproduces the window's 1,000 rows in every field but the time; topology
  and live count equal the window's. Recomputed from the raw rows outside `a13_fullcheck.py`, same result.
- **Point 5 (gate 5, DLI-best) PASS.** Native and control score the same number of vectors in all 18,000 pairs, and their G1 recall is
  equal too. 122 pairs differ in plain recall@10 or @30 only (tied copies, the effect G1 removes).
- **Point 3, both arms PASS.** Every other gate and check of `a13_accept.py` passes in all eight windows, attribution passes at all ten
  evaluated points, and the 1M parity runs (batches 5 and 10) scored every live point with 30 of 30 in every query.
- **Verdict: E1 and DLI-best ACCEPTED.** Report with them: at batches 0, 5, 10 and 15 the known-answer gate was not run (deviation, A13.16
  point 3); gate 5 was run at batch 20 only; the known-answer recall had been read before A13.16 was frozen.
- **Not computed or read:** W@0.90, latency, any ratio between A13 arms. The elapsed times of the replays are not a measurement.
- **Disclose with A13: two binaries.** The full-search jobs ran binary `e24cfdd6...` (commit `4ac52ae93`); the windows and the 1M parity runs ran
  `1d350e12...` (commit `7df1cdc11`). The only source difference is 10 lines in one test file (`dli_selection_frontier.rs`), which let the replay
  read the G1 tie files; no engine, routing or scoring code differs. The full-search binary reproduced the window's 1,000 rows at budget
  2,000,000 in every field but the time, for both arms. (Asked for by the PostgreSQL side, 17 December.)
- **Input list.** The `runs` entries will use the same `$ROOT` as the `a13_16` section: the A13 output folder that holds `runs/` and `state/`.

## E-20 IVF/5 window 15:20 lost its binary before the run; resubmitted unchanged (2026-12-19)
- **Failure.** 26547436 started on halmir21 at 00:52 CET, verified and ran the unit tests of the cached binary at 00:53, copied the saved state
  (42 min) and stopped at 01:35 with exit 127: `/usr/bin/time` could not find that same binary on budejovice1. PBS then cancelled 26547437.
- **Cause, probable but not proven:** a temporary loss of budejovice1 on that node. At 09:03 the binary was in place, sha256 `8e36a29c...`, unchanged
  since 13 December.
- **Effect.** No batch was ingested and no row written, so no measurement is discarded. The state after batch 14 (26547435, exit 0) is intact.
- **Rerun.** 26630172 (15:20) and 26630173 (20:21, after it), submitted 09:21 CET with the same script (`7974524f...`), inputs and settings, both with a
  60 h limit. The 96 h exception for batch 20 is no longer used (author): from the times of batches 5 and 10, expect about 36 h and 45 h.
- **Removed from the queue, author's OK:** the held job 26547434 (5:10, never run), which could have overwritten the saved state.

## E-21 Acceptance of HNSW, CLI and C-CLI: what will be run, written before the run (2026-12-20)
- **Why now.** `a13_accept.py` was run only for E1 and DLI-best (E-17). The other finished arms have their own window gates (blind review of two
  windows) but not this check. No W@0.90, latency or ratio is printed or read.
- **Script change, no rule change.** CLI 16:21 (26509081) and C-CLI 16:21 (26509082) were killed in the final state save (E-13) and have no
  `COMPLETE.json` or `SHA256SUMS`. With `--reviewed`, the manifest's post-hoc hashes and the author's acceptance of 15 December stand in for them.
  Check on the old result: the E1 run must give the same gates, checks and verdict as `a13_accept_E1.json`.
- **Known before the run:** "same binary in every window" must fail for HNSW (`c580ae302`, then `6d07cb753`) and C-CLI (`c580ae302`, then
  `6d07cb753`), and "same settings" for C-CLI (`CLI_TIMED_KNOBS=w090` from window 2, E-9). The two commits differ outside `research/` by 21 lines in
  one test file, `dli_sisap_scaling_benchmark.rs`; no engine file differs. These are provenance checks of the script, not frozen gates.
  They are reported as failed; whether the arms are accepted with them is the author's decision.
- **Two storage roots.** HNSW 0:5 and 5:13, CLI 0:5 and C-CLI 0:5 are on budejovice1 (`$ROOT/a13-20261204/runs`); every other window is on brno2.
  E-19's "one `$ROOT`" therefore does not reach all windows. To be solved before the input list is frozen.

### Result (2026-12-20, about 18:58 CET)
Outputs `../derived/a13_accept_HNSW.json` (`979f8a33...`), `a13_accept_CLI.json` (`6ef57d4c...`), `a13_accept_C-CLI.json` (`0c05f6f8...`). The repeat of E1
equals the stored `a13_accept_E1.json` in every value except the two new fields. A first run of CLI and C-CLI stopped with an error of the changed
script (it hashed the missing `SHA256SUMS`); fixed in `89ae95e17` and rerun. The HNSW and E1 outputs come from `47d8dfab7`.

| Arm | Frozen window gates | Batches 0-20 covered | Stored-vector read-back (section 6 gate 3) | Provenance checks failed |
|---|---|---|---|---|
| HNSW | pass, 3 of 3 windows | yes | pass, 2,000 of 2,000 identical | same binary (window 3) |
| CLI | pass, 4 of 4 | yes | **not run: no sample exists** | none |
| C-CLI | pass, 4 of 4 | yes | **not run: no sample exists** | same binary, same settings (windows 2-4) |

- **The script prints FAIL for all three arms.** HNSW and C-CLI fail on the provenance checks foreseen above. CLI and C-CLI also fail on gate 3.
- **Gate 3 was never run for the CLI arms.** `dump_stored_sample` is called only by the DLI/IVF/HNSW driver. `cli_collection_workload` never writes
  `stored_sample.bin`, in A13 or in any other study that used this harness. Not found earlier because the A13 windows of the CLI arms had
  been checked with the per-window gates only, which do not include gate 3.
- **What is known without it.** The known answer uses the stored (Float16) gold and reaches 0.9997-1.0000 in every window. That is evidence about the
  stored vectors, not a replacement for a bit-for-bit read-back.
- **Possible check, not started.** The states on brno2 hold CLI after batch 20 and C-CLI after batch 15 (its batch-20 state was lost, E-13). A small job could read
  1,000 stored vectors from each. Needs test code and the author's decision.
- **Status: HNSW, CLI and C-CLI NOT YET ACCEPTED;** author's decision on the points above.

## E-22 IVF/5 batch 20 may not fit 60 h (2026-12-20, 18:55 CET)
*From file times and row counts only; no search time or recall was read.*

| Batch (live) | Settle | Warm pass | Timed pass | Both passes |
|---|---:|---:|---:|---:|
| 10 (55M) | 9.9 h | 8.7 h | 8.5 h | 17.2 h |
| 15 (77.5M) | 11.0 h | 14.8 h | about 12.5 h (406 of 1,000 queries after 5.1 h) | about 27.3 h |

- Batch 5 took 11.9 h for both passes. The time grows faster than the collection: +5.3 h, then +10.1 h.
- **26630172 (15:20)** should end about 03:30 CET on 21 December, 41.5 h of its 60 h.
- **26630173 (batch 20): about 52 h if the passes grow by another 10 h, about 58 h if they grow in the same proportion.** This replaces E-20's 45 h.
  Batch 20 is a single batch, so a cut job saves nothing and has to start again.

## E-23 Prepared, not submitted: the stored-vector read-back for CLI and C-CLI (2026-12-21)
*Requested by the author on 21 December ("prepare the stored-vector check for CLI and C-CLI"). Closes the gap found in E-21 if run and passed.*
- **Code.** `cli_collection_workload` gets one step, used only with `DLI_P3_STORED_SAMPLE=1`: on a saved state and an empty window `lo:lo`
  nothing is inserted, maintained or searched; the existing reopen gate checks that the collection holds the plan's live set (count and SHA-256)
  after batch `lo - 1`; after the collection stops, `dump_stored_sample` (the function every other arm uses) writes 1,000 live points
  evenly spaced over the sorted ids. Without the variable the harness is unchanged.
- **Why reopen instead of reading the files.** The CLI keeps operations after its last flush in the write-ahead log. Reopening applies them, and the
  reopen gate proves which state it is. That matters for CLI: `state/CLI` is the copy after batch 20, but its label says `10:16` (E-13).
- **Job** `pbs/a13_storedsample.pbs`: copies the state to scratch (never writes to `state/`), the windows' CLI settings, window 21:21 for CLI
  (state after batch 20) and 16:16 for C-CLI (after batch 15; its batch-20 state was lost, E-13), then `oracle_check.py`, unchanged. 16 CPUs,
  512 GB, 800 GB scratch, 12 h, any AMD node: nothing is timed. A failed comparison is recorded, not rerun.
- **Local test** (synthetic plan, 12,000 rows, batches 0-2, both arms): the sample step passes the reopen gate (8,400 live) and 1,000 of 1,000 vectors
  are bit-identical to the planner's model. Negative controls: the wrong window 2:2 is refused by the reopen gate before anything is sampled;
  a sample with one bit changed fails `oracle_check.py` (999 of 1,000). `test_oracle_check.py` passes. The job script is syntax-checked only.
- **To disclose if run:** a third binary (this commit) for the CLI arms; the change is outside the code path the windows ran. C-CLI is checked
  after batch 15, not after batch 20.
- **Submitted 2026-12-21 about 11:00 CET** (author: "yes stage and submit both"): CLI 26656817, C-CLI 26656818, staged `in-9fa163dff4ac`
  (source bundle `bb12a104...`) and `pbs-9fa163dff4ac`. The state labels read at submission: CLI `10:16` (job 26497238, the known mislabel), C-CLI
  `11:16` (job 26491154).
- **Resubmitted 2026-12-21 20:24 CET with 384 GB** (author: "yes, delete and resubmit both with 384 GB"): CLI 26670331, C-CLI 26670332. The first
  two were deleted while still queued, after 9 h, and produced nothing: 512 GB had routed them to the crowded `large_mem` queue (minimum 500 GB).
  Basis for 384 GB: the CLI and C-CLI windows 16:21 peaked at 207 GB resident, with inserts and searches. Script, inputs, walltime and
  pass criteria unchanged; the memory request was given on the `qsub` command line.
- **Result (2026-12-22): both PASS.** CLI 26670331 (halmir24, exit 0, 5 h 23 m, 5 h 13 m of it copying the state): `RESUME_OK after_batch=20
  live=100000000`, so the mislabelled `state/CLI` is indeed the state after batch 20; `oracle.json` 1,000 of 1,000 stored vectors identical,
  max_ulp 0. C-CLI 26670332 (alfrid5, exit 0, 7 h 39 m): `RESUME_OK after_batch=15 live=77500000`; 1,000 of 1,000 identical, max_ulp 0. Both
  SHA256SUMS verified; binary `d4807827...` (the third CLI binary, as disclosed above). Section 6 gate 3 is therefore met for CLI (after batch 20)
  and for C-CLI (after batch 15 only). PBS memory 346 / 266 GB was mostly page cache from the copy; the test process peaked at 7.6 / 6.2 GB RSS.
  Acceptance of CLI and C-CLI still waits for the author's decision on the binary/settings provenance (E-21).

## E-24 IVF/5 accepted, the author's decision on the other arms, and the frozen input list (2026-12-23)
*Written before any W@0.90, latency or ratio of A13 was computed or read by this side.*
- **IVF/5 complete.** 26630173 (batch 20) ended 02:08 CET, exit 0, 47.0 h of 60 h. All six arms have all 21 batches before the cut-off of 31 December: the
  fallback of A13.15 is not used, and every comparison has the frozen batches 5, 10, 15 and 20.
- **IVF/5 acceptance** (`a13_accept.py`, unchanged since `89ae95e17`): PASS in all five windows, every gate and check; stored-vector read-back 2,000 of 2,000
  identical. `../derived/a13_accept_IVF5.json` (`65b6df0b...`).
- **Author's decision, 23 December ("Accept all three"):** HNSW, CLI and C-CLI enter the analysis with these differences disclosed:
  - HNSW: batches 13-20 ran a second binary (`6d07cb753` after `c580ae302`; 21 lines of one test file differ, no engine code).
  - C-CLI: windows 2-4 ran a second binary, and timed only the W@0.90 budget (E-9); window 1 timed all budgets. Batch 0 is descriptive.
  - CLI and C-CLI: gate 3 (stored vectors) was run afterwards from saved states, with a third binary; C-CLI after batch 15 only (E-23). Their
    16:21 windows were killed in the final state save and reviewed blind (E-14).
- **One root.** The four windows on budejovice1 (HNSW 0:5 and 5:13, CLI 0:5, C-CLI 0:5) are reached through links with the same names in
  `$ROOT/runs`, `$ROOT` being the A13 output root on brno2. No file was moved or copied.
- **Input list, frozen:** `a13_inputs.json` (24 windows, 6 arms, with the `a13_16` section), built by `a13_make_inputs.py` from the acceptance records.
- **Analysis job** `pbs/a13_analyze.pbs`: `a13_admit.py` (checksums and gates of every window again), then `a13_analyze.py families` and `analyze_final.py`, both
  unchanged since before any A13 test row was read, then `a13_descriptive.py` (A13.4's table, no decision). Tests: `test_a13_pipeline.py`.
- **Known before the results, to state with them:** the DLI-best / HNSW and DLI-best / IVF/5 latency cells mix chunk sizes (32 MiB against 512 KiB,
  A13.15). At batch 20 HNSW has 83 segments and IVF/5 75, and Qdrant searches every segment, so neither is one graph or one list set over 100M.
- **Release rule:** this side commits its output hashes before opening the second analyzer's; no value is reported before both agree.
- **First attempt failed before any result (26716144, 23 December 09:47 CET, exit 1 after 45 s).** Admission passed 19 windows, then stopped at CLI 16:21: the input
  list held `m1.metacentrum.cz` in place of each job ID, so the post-hoc hashes of the two E-14 windows were not found. An error of
  `a13_make_inputs.py`. No analysis step ran and no ratio was computed. Fixed: the 24 `job` fields are the only change to the list; the test now covers it.
  Rerun from the fixed commit under the same authorisation ("start the whole 100m campaign analysis now").
- **Analysis complete (26716154, 23 December 09:49-09:51 CET, exit 0, commit `924d334d3`):** admission 24 of 24 windows; 15 of 15 rows complete, each on batches 5,
  10, 15 and 20 with every resample reaching 0.90. Hashes: `A13.json` `448276ec...`, `A13_descriptive.json` `919370ef...`. Values held until the second analyzer agrees;
  request: `../crosschecks/A13_CROSS_CHECK_REQUEST.md`.

## E-25 The CLI index covered one segment of the collection: CLI and C-CLI at 100M are invalid (2026-12-23)
*Found by this side after the second analyzer agreed, on first reading the values and before release. My error: the CLI integration and its gates.*
- **What looked wrong.** CLI's work at W@0.90 was exactly 5,656.754 vectors at batches 5, 10, 15 and 20 while the collection tripled; recall was 0.987-0.997 and a query took 0.4-1.4 s.
- **Evidence** (`batches.jsonl` of all eight windows, `rows.jsonl` of the evaluated batches):

| Live points | Points in the CLI index (`maintenance.live`) | Vectors counted at budget 2,000,000 | Recall there |
|---:|---:|---:|---:|
| 10,000,000 | 1,365,334 | 1,365,334 | 0.9997 |
| 55,000,000 | 1,365,334 | 1,365,334 | 0.9998 |
| 100,000,000 | 1,365,334 | 1,365,334 | 0.9999 |

  At batch 20 the collection has 75 segments, all appendable, none with a learned index in the topology record. Two hold 165,309 points and 73 hold 1,365,334. C-CLI shows the same.
- **Cause.** The harness sets one initial segment and no optimizer threads, but leaves the segment size limit at its default. Qdrant opens a new segment when the current one is full. `cli_maintenance.rs` looks for "the shard's
  single CLI shell segment", finds the first one, and maintains only that. Searches scan the others as plain segments, and `HwMetric::DliScored` does not count them.
- **Why no gate caught it.** The ledger gate compares the collection's live points with the plan, not the index's. The known answer passes because plain scans are exact. Completeness, monotone work and timed = work say nothing about coverage.
  The parity gates ran at 1M, below the limit. Two analyzers read the same rows. The symptom was on record since 16 December, "CLI reaches the known answer with less than a full search" (A13.16, point 6), and I read it as good recall.
- **Affected:** all CLI and C-CLI windows and pilots of A13, including E-9's timing decision, A13.13's evidence, and the insert and maintenance times measured on them.
- **Not affected:** the four other arms (coverage checked at batches 5-20, results page section 0); the released CLI studies at up to 1M points. Checked from the CLI maintenance records, summed over shards: index points equal live points in every batch of
  every run directory of A11 (357), A14.2 (42), the A10.3/A14.3 cluster (909) and A14.4 (714). A8 and A9 (Stage B) drive a single segment directly. The check
  was needed because the default size limit follows the number of indexing threads (`get_max_segment_size_kb`: 16 x 256,000 KB, at 3 KB per vector 1,365,334), so "below the limit at 1M" is not safe with fewer CPUs.
- **What the analyzer printed for these rows,** for the record and not to be cited: CLI "better" than E1, DLI-best and IVF/5 (R 0.039, 0.036, 0.083), "not decidable" against HNSW.
- **Fix, not started:** raise the segment size limit for the CLI arms (or support several segments), and add the gate "points in the index = live points" to every arm at every batch.

## E-26 The CLI fix and its local tests (2026-12-23; nothing submitted)
- **Change** (test harness only, `dli_sisap_scaling_benchmark.rs`; no engine file): `CLI_MAX_SEGMENT_KB` sets the collection's segment size limit; `a13.pbs` sets it to 400,000,000 KB
  for CLI and C-CLI. New gate, always on: after each batch's maintenance the index must hold every live point, or the run stops.
- **Local tests** (synthetic 12,000-row plan, batches 0-2, both arms):

| Test | CLI | C-CLI |
|---|---|---|
| Limit of 6,000 KB: the fault of E-25 on a small scale | stopped at batch 1, 4,000 of 4,800 indexed | the same |
| Large limit against no limit: 96 rows (work and recall) | equal | equal |
| Large limit, windows 0:2 and 2:3 against one run | equal | equal |
| Points indexed after each batch | 1,200 / 4,800 / 8,400, all live points | the same |

- **Correction to my advice of the same day.** I advised against a rerun without having measured its cost. The code-equality and parity runs of 9 December (index complete at 1M) give 0.43-0.64 ms per insert between 19 and
  3,409 buckets. That puts the inserts at about 14-25 h per arm at 100M, an extrapolation to about 17,000 buckets. Maintenance and evaluation at that size are not measured; the pilot measures them.
- **The old windows cannot be repaired.** The index is built as points arrive, and those points never reached it.
