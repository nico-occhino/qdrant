# Test matrix — initial research

**Status: historical record of the DLI continuations (12–28 November 2026), kept as written.** "Current" below means
current at that date. The current evidence for each integration claim is in `research/INTEGRATION_STATUS.md`
(including A15 crash injection and A16 snapshots and shard transfer).

## Current integrated evidence (continuation 22)

| Gate | Status | Evidence and limitation |
|---|---|---|
| DLI production-feature build | PASS | `cargo check --locked --offline -p collection --features dli-research`; log `continuation-22/dli-check.log`. Configuration is internal and not REST/gRPC exposed. |
| Configured LocalShard lifecycle | PASS (restricted fixture) | DLI-filtered collection tests: 16 passed, 1 ignored benchmark; log `continuation-22/dli-suite-after-bench-fix.log`. Four ordinary-write-triggered publications, learned search, clean close/reopen, corrupt descriptor fallback and update-triggered reconstruction. No abrupt/power-loss recovery. |
| Matched 300K SISAP23 optimized run | PASS (single run) | Six matched 50K batches for static LMI and DLI, six DLI publications, recall, updates and query metrics. Not replicated, recall-matched or fully instrumented. |

Exact benchmark command (repository root; toolchain environment and configuration are recorded in `continuation-22/benchmark-300k/config/benchmark_config.json`):

```bash
DLI_BENCH_HEAD="$(git rev-parse HEAD)" \
DLI_SISAP_INPUTS=<admin>/experiments/2026-11-12-dli-architecture/continuation-22/benchmark-300k \
DLI_SISAP_OUTPUT=<admin>/experiments/2026-11-12-dli-architecture/continuation-22/benchmark-300k/raw_results \
CARGO_BUILD_JOBS=2 \
CARGO_TARGET_DIR=<admin>/experiments/2026-11-12-dli-architecture/cargo-target \
LIBTORCH_USE_PYTORCH=1 \
PATH=$CONDA_ENV/lmi-rust-inspect/bin:$PATH \
LD_LIBRARY_PATH=$CONDA_ENV/lmi-rust-inspect/lib/python3.11/site-packages/torch/lib \
cargo test --release --locked --offline -p collection --lib \
  --features 'testing,dli-research' -- --ignored --exact \
  tests::lmi_lifecycle::dli_sisap300k_benchmark::sisap23_300k_static_lmi_vs_temporal_dli --nocapture
```

Exit 0; test elapsed 888.94 s. Log: `<admin>/experiments/2026-11-12-dli-architecture/continuation-22/benchmark-300k/logs/run-no-generic-dli-optimizer.log`; summary: `.../raw_results/summary.json`. Dataset manifest and extracted-file hashes are in `.../manifest.json`. Static vs DLI Recall@10/30: `.7962/.7628` vs `.7625/.7253`; p50/p95 ms: `4.358/6.179` vs `6.900/12.483`; DLI publications: 6, cumulative output 750K vectors; selected posting entries: 2,489,314 for 1,000 queries, while actual native scorer count is not instrumented; post-update exact fallback: `100/100`. Static wait-to-indexed 561.999 s and DLI optimizer-job wall sum 300.906 s have different measurement boundaries. One run only; see the experiment analysis for limitations.

Earlier continuation entries below retain their historical status at the time written.

| Evidence | Status | Scope and limitation |
|---|---|---|
| Global budget control (`../prototypes/budget_control.rs`) | PASS | Mock-only, one deterministic test; whole-bucket budget 5 selects counts 4+3 and differs from fixed per-level probing. No Qdrant data, router or scoring. |
| Native holder replacement control | PASS | Native Qdrant holder and segment objects: new holder ID and retained old handle, using equivalent fixture contents. Not an optimizer, query, concurrent update or LMI test. |
| Plain buffer plus two LMI levels; oracle, mutations, reopen | NOT RUN | No native topology or coordinator built. |
| Concurrent optimizer replacement, reads and writes | NOT RUN | Native protocol source inspected only. |
| Failure boundaries and recovery | NOT RUN | Existing test source examined, not executed as DLI tests. |

Mock test: `rustc --edition 2024 --test research/dli/prototypes/budget_control.rs -o <experiment>/budget-control-test && <experiment>/budget-control-test`. Source SHA256 `6fe3230a9019fae0137f519559b52e1d5690e2960b5e8f61d6fc39e4fbb0a315`, binary SHA256 `94a6b2b14668b140ce1394f3f9cabfb77a9be2bd8e7e72a75e3977fa8c492854`; output `<experiment>/budget-control.log`. This is a semantic counterexample, not a database performance experiment.

Existing native optimizer controls: `cargo test --offline -p shard --lib optimize::tests::finish_optimization -- --nocapture`: 3 passed, including propagation of deletes and a post-swap failure recovery control. These are existing optimizer tests, not DLI or full crash tests; log `<experiment>/optimizer-controls.log`. Native test binary SHA256 `7b84bbe537e1708c0874387e61083c3e3f0024434455a677e487874ac0136b5b`. Holder control log `<experiment>/dli-holder-control.log`.

## Continuation: native topology and routing control

PASS, segment-level only: `lib/segment/tests/dli_native_topology.rs` constructs two independently trained two-bucket LMI segments (seeds 17 and 29, nprobe 2) and one Plain segment. Full independent probing matches an independently calculated nine-vector cosine oracle with learned-path counters. Explicitly deleting old LMI copies and inserting replacement IDs into Plain yields unique IDs and expected replacement scores. Each LMI segment is flushed and reopened; Plain segment and registry are not reopened. This is not a collection/shard update or optimizer test.

PASS, test-only global selection: real router logits and posting lists are ranked with the illustrative paper-style arity-two multiplier, including a buffer bucket, and selected offsets are scored by `candidate_scoring::score_candidates`. For budget 2 the selected single bucket contained 3 candidates, all mapped to its own external IDs and individually checked against the fixture's exact cosine scores. The test does not verify global top-k against an independent selection oracle, calibrated probabilities, filters, multi-segment visibility, concurrent publication or a geometric 2/4-bucket hierarchy. Output: `<experiment>/continuation-01/native-global-final.log`.

Command (from worktree): `CARGO_BUILD_JOBS=2 CARGO_TARGET_DIR=<experiment>/cargo-target LIBTORCH_USE_PYTORCH=1 PATH=$CONDA_ENV/lmi-rust-inspect/bin:$PATH LD_LIBRARY_PATH=$CONDA_ENV/lmi-rust-inspect/lib/python3.11/site-packages/torch/lib:$LD_LIBRARY_PATH cargo test --locked --offline -p segment --features 'testing,lmi-training' --test dli_native_topology -- --nocapture`. Source SHA256 `242e6230ac9264740513a33c8d821a59119ce1227deadaddc52b40d2f289588a`; debug test binary SHA256 `ced25ebecd51709a1ef57070f3091f6859b943dc07493427882ad537bb59cffa`. PyTorch 2.5.1 CPU, Rust 1.98.0. Target directory total was 8.5 GiB including previous builds; no peak RSS was measured. The initial 2.7.1 environment failed the required version check; the logs and later trait-import diagnostics are preserved.

## Holder/view continuation (continuation-02)

`lib/shard/tests/dli_view.rs`: 2 tests PASS. Fixed nine-vector 2D cosine fixture, trained two-bucket LMI seeds 17/29, replacement seeds 43/53, one Plain buffer. Registry captures original native Arcs under registry/holder locks and checks UUID, dimension, distance and loaded model/postings. Barrier read/replacement retains old G handles, fresh capture observes G+1; invalid view/UUID routes and bypassed holder replacement fail closed. All-candidate results match fixture cosine scores. Budget 2 returned 3 points (24/23/22). Native helper upserts ID11 to [0,1], inserts ID99, deletes ID21; old view queried after completion sees the expected single replacement and deletion.

Scope: native holder objects and update helpers, test-only registry; no WAL, LocalShard, optimizer publication, pending-upsert replacement, persistence or crash test. Proxy members rejected. Replacement assumes no writes during its private build. Route inputs are trusted internal test data; arbitrary forged bucket/offset membership is not validated.

Reproduce with existing target and PyTorch 2.5.1 environment: `CARGO_BUILD_JOBS=2 CARGO_TARGET_DIR=<experiment>/cargo-target LIBTORCH_USE_PYTORCH=1 PATH=$CONDA_ENV/lmi-rust-inspect/bin:$PATH LD_LIBRARY_PATH=$CONDA_ENV/lmi-rust-inspect/lib/python3.11/site-packages/torch/lib cargo test --locked --offline -p shard --features 'testing,segment/testing,segment/lmi-training' --test dli_view -- --nocapture`. Final log: `<experiment>/continuation-02/scope-fix.log`; failed import and thread-scope logs preserved. Source SHA256 `74c2ad06f8da216c136131b36453335635639b85bd8704a436a1aba8d989c792`; binary SHA256 `dd0e1897e5fca3550a6cd9c0a9b4104d769871f171d4a58a1c7a5ce81a988544`. Built from parent 67e63b615 plus new test source. Debug results only; no peak RSS measured.

## Native optimizer proxy/delta continuation (continuation-03)

Four holder integration tests PASS, including two new tests invoking real `execute_optimization` with a strategy paused after proxy installation at `create_segment_builder`. While paused, native upsert moves ID11 to [0,1], inserts ID99 [1,0], and delete removes ID12. Publication and cancellation both preserve the independently calculated final population and cosine scores. Cancellation leaves no output directory. Successful publication proves old source and output directories coexist before safe flush. Registry capture fails closed after the native swap; manual post-operation rebind is solely for oracle verification and is not atomic publication. No late-propagation writes, LocalShard WAL/reopen, crash, or durable DLI state tested.

Reproduction uses the continuation-02 command with `--test dli_view -- --nocapture`. Final log `<experiment>/continuation-03/recovery-boundary.log`: 4 passed, 0 failed, 0.04s debug runtime. Source SHA256 `c3dd3eb127512a7ae265a46eeff423615b62e5fdbfbbc13047a4e54af5836aab`; binary SHA256 `d8522f17b7ef6314739508617b5ebfe777794489525d2c66a1176e8ea0c78faf`. Failed constructor/permit logs preserved. Cargo target 12 GiB; no performance or peak RSS claim.

Derived recovery continuation: `stale_registry_falls_back_to_exact_search_over_holder` PASS 1/1; test-only current holder, two LMI segments and Plain buffer; exact per-segment native search matched nine-point oracle after stale registry rejection. No restart, WAL, proxy, overlap/dedup or persisted metadata tested. Log `<experiment>/continuation-04/fallback.log`. Command: continuation-03 Cargo command with `--test dli_view stale_registry_falls_back -- --nocapture`.

Collection clean-restart control: `tests::lmi_lifecycle::dli_recovery_control::dli_recovery_control` PASS 1/1 after native mutation, flush, Collection::load, optimizer rebuild and second reopen. Stale test-only UUID owner set differs from recovered owners; explicitly requested exact collection search matches 193 IDs/scores. Test source SHA256 `661b87ad82ab1c8aa1b1f913a69781b0c1a41e2ddf30c8685d9c1a8e110aca7c`, binary SHA256 `12e26943ab3a9401d970e328db5da7e9d169bb9d1c71f2042481bd8c83aefc2e`; logs `<experiment>/continuation-05/recovery.log` (initial timeout) and `recovery-retry.log` (pass). Command: `cargo test --locked --offline -p collection --features 'testing,lmi-training' dli_recovery_control -- --nocapture` with the existing isolated target and PyTorch 2.5.1 environment described above. This is not an automatic fallback, complete metadata coverage or crash test.

Full-holder descriptor research control: collection `dli_recovery_control` PASS 1/1, `continuation-06/automatic-control.log`; rejects truncated JSON, unsupported version, changed fixed generation, missing/duplicate members, changed artifact value and stale post-optimizer snapshot. Test-only dispatcher selects exact collection search and matches 193 expected IDs/scores. Clean restart only, quiescent topology; no production fallback or atomic invalidation tested. Source SHA256 `c8c7390b4d3f0a219734f0fc158b8c9943cd92ddd8b8c476f054cc0eef61e076`, binary `91ecb73d7f47edfa389fb84274e3c9e80beca03351687977c34da9a26402662a`. Initial digest-format compilation error preserved in `coverage.log`.

## Production snapshot seam (continuation-07)

Feature-enabled `collection_manager::segments_searcher::tests::` PASS 12/12 (`final-search.log`): includes the native captured-handle set, filtered exact fallback, matching/incomplete/duplicate UUID hints, appended empty segment mismatch and indexed-only rejection. Feature-enabled `dli_recovery_control` PASS 1/1 (`final-reopen.log`): explicit experimental entry point after clean collection reopen returns the 193-point exact oracle. Baseline native search/sampling tests without the feature passed 2/2 (`search-test.log`). The integration entry point is called explicitly in tests, not automatically by LocalShard. Source and binary hashes are recorded in the journal. No optimizer-interleaving, descriptor integrity, public configuration, WAL replay readiness, unclean crash or dynamic DLI correctness is claimed. Commands use `cargo test --locked --offline -p collection --features 'testing,lmi-training,dli-research'` followed by the corresponding test filter, with the established PyTorch 2.5.1 environment and isolated Cargo target.

## Temporal policy continuation-08

Production feature-gated arithmetic scheduler: 3/3 PASS, including 15 buffer drains through three geometric levels, partial/empty targets, oversized batch and invalid/overflow inputs. Production global bucket planner: 3/3 PASS, including cross-level ranking, overshoot, ties, empty buckets, duplicate/malformed and overflow inputs. Combined DLI-filtered collection suite PASS 8/8 (`continuation-08/all-dli.log`). The real-LMI fixture fed one loaded router/posting generation to the planner; budget 2 selected and natively scored 97 candidates with expected scores. This is not production DLI routing or automatic native compaction; physical-generation/coverage validation and concurrency are untested. Commands and hashes are recorded in the development journal.

## Continuation 09 native routing
Feature-gated collection tests cover real two-level router predictions, whole-bucket planning, native per-segment scores, one explicitly deleted ID and one manually updated ID in a Plain buffer; a private three-input native LMI build and its clean segment reopen are also checked. The existing 193-point clean collection reopen calls the primitive on the recovered holder. Details, commands, build failures and raw logs are in `continuation-09`; this is not a collection DLI search or concurrent optimizer test.

Final command and hashes are recorded in the journal: `cargo test --locked --offline -p collection --lib --features 'testing,lmi-training,dli-research' dli_ -- --nocapture` with the recorded environment: PASS 9/9; raw log `continuation-09/verified-final.log`. This includes the private multi-input build and explicit clean segment reload. No new production-search, crash-recovery, concurrent-compaction or dynamic-benchmark test is claimed.

## Continuation 10
Feature-gated collection DLI-filtered suite PASS 11/11, `continuation-10/verified.log`. Includes a native constructed stale-candidate counterexample, conservative fallback decision, same-captured-handle explicit native exact search versus nine-point oracle, and scheduler-selected private LMI build leaving an unrelated level untouched. No normal collection DLI dispatch, native concurrent optimizer transition, deferred/proxy/filter matrix or hierarchy reopen was tested. Command and hashes are in the journal.

Continuation 11: collection DLI-filtered suite PASS 11/11 (`continuation-11/final-retry2.log`). Includes normal collection/LocalShard search with two manually built LMI levels and Plain, learned route and duplicate-version fallback; 193-point recovered collection used deleted-state and topology fallback. Initial ambient scope and storage datatype failures are preserved. No optimizer-interleaving or DLI hierarchy recovery test.

Continuation 12: `continuation-12/suite.log` records 12/12 DLI-filtered collection tests on the immediately preceding source revision. The focused query/upsert run is `continuation-12/final.log`; it uses the journal's standard PyTorch/Cargo environment and filter `dli_query_guard_and_native_upsert`. This does not test concurrent optimizer replacement, deletes, pressure or crash recovery.

Continuation 13: DLI-filtered collection suite PASS 14/14 (`continuation-13/final.log`); strengthened cancellation variant is checked in `cancellation-check.log`. New controls exercise native delete ordering and dispatcher exact fallback during real proxy-backed optimization, with upsert/delete/insert preserved after publication and cancellation. Late propagation, before-proxy capture and concurrent final-publication query orderings remain untested.

Continuation 14 extends the collection recovery fixture: normal collection insert crosses threshold3, schedules private level2, builds seven live source points excluding level3, verifies native scores and manually reopens output. Repeated/concurrent trigger suppression is checked. Focused PASS is in `continuation-14/retry.log`; final combined test log is `continuation-14/final.log`. This is not published temporal compaction.

Continuation 15: native optimizer proxy/publication/cancellation control PASS 1/1 using the new LMI strategy adapter (`continuation-15/final.log`). It is manually invoked, has an existing Plain buffer and is not an automatic temporal transition. Initial E0502 failure preserved in `adapter.log`.

Continuation 16: DLI-targeted collection suite PASS 15/15 (`continuation-16/final.log`), including direct stale UUID rejection and the existing manually invoked native optimizer mutation/publication/cancellation control. No scheduled stale-plan optimizer rollback or automatic compaction tested.

Continuation 17: DLI-filtered suite PASS 15/15 (`continuation-17/final.log`), including an optimizer control asserting its source-validation hook ran and a separate direct stale-UUID adapter rejection. No stale scheduled-plan optimizer rollback, extra-COW or automatic publication test.

Continuation 18: collection DLI-filtered suite PASS 15/15 (`continuation-18/final.log`); includes direct appendable COW construction/native write and the ordinary-insert private build. No actual optimizer extra-COW, scheduled stale-plan rollback or automatic publication is established.

Continuation 19: DLI-filtered collection suite PASS 15/15 (`continuation-19/final.log`) on the source revision immediately before a warning-only variable rename; focused final source verification is `continuation-19/verified.log`. A normal insert requests a real native optimizer, selected old UUIDs are replaced, unrelated level remains, output has LMI state and an appendable COW exists; normal search uses exact fallback against an 11-point oracle. No concurrent automatic-job mutation, stale-plan cancellation, logical activation or reopen tested.

Continuation 20: the same native collection fixture now performs two ordinary-insert-triggered optimizer publications and updates a process-local UUID/level map after each native swap. Normal collection queries after both transitions execute learned routing; the second query verifies 14 unique IDs and cosine scores. A descriptor round trip against the active in-process holder passes; corrupt JSON clears learned membership, invokes exact fallback, and restoration resumes learned routing. The DLI-filtered collection suite command is the established `cargo test --locked --offline -p collection --lib --features 'testing,lmi-training,dli-research' dli_ -- --nocapture` with the recorded PyTorch/Cargo environment; raw output is under `continuation-20`. This is not full collection reopen, automatic-job concurrent mutation, cancellation, durable recovery or 300K evaluation.
Continuation 20 final run `continuation-20/current-final.log`: DLI-filtered suite PASS 15/15. It includes three ordinary-insert-triggered native optimizer executions: two successful publications, a third cancellation before native source protection, and a successful retry/publication after another insertion. The retry query returns 18 unique IDs and independently checked cosine scores. Active segments were flushed and individually reopened into a fresh holder; the generation-3 descriptor validated against those loaded handles. Cancellation after proxy installation, late propagation, and full collection/WAL recovery remain untested.
Continuation 20 additional focused controls in `stale-and-race.log`: the real optimizer rejects the old scheduled UUID/role map after physical replacement and installs no proxies; a barrier after the native validation callback permits a normal upsert to a selected buffer point before proxy installation, queries observe old then new vector scores, and publication retains the new value. This is one deterministic interleaving, not exhaustive mutation or final-propagation coverage.
Continuation 20 final verification: `complete-dli-final.log` PASS 15/15; `shard-optimizer-regression.log` PASS 5/5 for native optimizer propagation, cancellation cleanup and post-swap recovery tests. The new deterministic selected-source validation/proxy-gap and stale UUID/role tests pass in the DLI collection fixture.
The worker lifecycle control now registers its task handle before execution, propagates a stop flag, and allows cancellation/detach to await completion. `worker-barrier-final.log` confirms DLI suite PASS 15/15 after this change. Graceful native LocalShard shutdown integration is not demonstrated.
Continuation 21: production-feature `cargo check --locked --offline -p collection --features 'lmi-training,dli-research'` PASS. Injected worker-panic claim-release test PASS 1/1 (`continuation-21/panic-guard-test.log`); complete DLI-filtered collection suite PASS 16/16 (`continuation-21/dli-suite.log`). This verifies maintenance claim cleanup on panic, not production startup activation or graceful LocalShard lifecycle integration.

Continuation 22:

- Production feature check `cargo check --locked --offline -p collection --features 'dli-research'`: PASS; this feature now implies `lmi-training`.
- Configured LocalShard ordinary update lifecycle: PASS. Four automatic native publications build target levels 1, 1, 2, 1; descriptor contains levels 0, 1, 2; normal collection queries use DLI learned dispatch and match all 12 current IDs/scores.
- Full collection graceful close/reopen: PASS. Descriptor validation against recovered native UUID membership succeeds and a normal query executes learned routing with all 12 expected IDs/scores.
- Corrupt descriptor recovery: PASS. Malformed JSON disables learned membership; query automatically executes exact native fallback and matches the 12-point oracle. A later normal upsert triggers full native reconstruction, writes a new descriptor, reactivates learned routing and returns all 13 IDs/scores.
- Publication event instrumentation records selected source UUIDs, target level, destination UUID, planned and active output point counts, and optimizer wall time. Tiny-fixture times are not performance claims.
- Complete DLI-filtered suite `cargo test --locked --offline -p collection --lib --features 'testing,dli-research' dli_ -- --nocapture`: PASS 16, FAIL 0, 1 ignored 300K harness (`continuation-22/dli-suite-final.log`).
- Optimized benchmark binary is being built. The canonical 300K input files were hash-verified; no 300K performance result is claimed until the ignored benchmark run completes.

## Continuation 23 — candidate visibility after deletion

Removed whole-query rejection solely for nonzero deleted-point count. Native scoring already filters deleted offsets and native deletion removes external-ID mappings. Selected live identities still undergo complete captured-member lookup; deferred state, duplicate visible copies, and physical identity mismatches retain exact fallback. No tombstone authority or maximum-version winner was invented. Added learned-segment delete/reinsert score/version assertions; query/upsert and query/delete controls now require learned execution after completed native updates. The retained-old-copy counterexample still requires fallback when the newer copy is not selected.

DLI-filtered suite: **17 passed, 0 failed, 1 ignored**, `continuation-23/deletion-resolution-retry.log`. Initial failures were stale fallback-path assertions and a missing ambient metrics scope in the new test (`deletion-resolution.log`). The recovered 193-point fixture now learns after legitimate deletion; topology mismatch still falls back. Configured clean reopen/corrupt fallback/reconstruction and native optimizer publication/cancellation controls passed in this run. Benchmark post-update counters now report deltas and explicitly count learned queries; the revised full 300K run and fair-instrumentation/ablation phases are not yet results.

Continuation 23 full release 300K rerun PASS (1/1, 879.43 s), source `a1c891046`: six automatic native publications, 750K cumulative output vectors; post-update learned queries **100/100**, exact fallback **0/100** (previous 100/100 fallback). Post-update Recall@10/30 .784/.751667, p50/p95 6.873/9.907 ms. Raw outputs: `continuation-23/post-update-300k/{run.log,summary.json}`. See [post-update study](DLI_POST_UPDATE_STUDY.md). This establishes the narrow deleted-state fallback correction; shared maintenance accounting, scorer instrumentation, geometric/alternative-policy ablations and replication remain unimplemented. No geometric performance advantage is claimed.

## Continuation 24 — shared native accounting and policy ablation

Starting HEAD `06bce2a1d`. Added opt-in `QDRANT_OPTIMIZATION_EVENTS` JSONL events inside native execute_optimization (shared by static and DLI), measuring identical job wall, protected-source acquisition, build/first propagation, final propagation/publication boundaries, source UUID/live-point observations and destination points. Failure/unwind attempts are retained. These are wall time and point counts, not CPU time, training-only time, actual deduplicated copy input or per-stage clustering/posting times. The scorer counters enabled by `QDRANT_MEASURE_SCORING` count calls/attempted/successful vectors in native iterator and Plain chunk scoring. An exact-count fixture initially failed 7 vs expected8, locating the missing Plain path; after instrumentation correction it passed 1/1 (`continuation-24/scorer-fixture-fixed.log`). Instrumented DLI suite before the final Plain counter addition passed18/18 (`instrumented-suite.log`).

Introduced persisted `MaintenancePolicy::SizeTiered`: retain independent runs until arity runs exist, then merge the buffer with the smallest run. Reuse the lowest compatible vacant/selected logical slot, preserving existing geometric slot capacity validation. Descriptor policy must match configured policy. The deterministic 12-drain test proves ownership, capacity and smallest-run selection. It uses the same native protection/publication/search/recovery as Geometric. Logical routing priorities can differ because slots differ; this limits causal query claims. A 100K pilot has a fresh blocked cosine oracle; the full 300K campaigns use the existing verified canonical manifest. Runner: `continuation-24/run-study.sh`, runs pilot then size-tiered then geometric; static runs first inside each pair. RSS is combined, not isolated. Results pending execution.

Continuation24 complete executed comparison: 100K pilot and two300K runs PASS. Shared native events measure static1.30M output points/11 jobs vs geometric750K/6 and size-tiered600K/6. Native job wall sums: static678.706s vs D-G365.509s, and static670.471s vs D-N367.186s. Both DLI policies execute100/100 post-update learned queries, zero fallbacks. Actual successful vector evaluations per1000: static3,087,797, D-G2,489,314, D-N2,234,807; isolated known fixture verifies8/8 including Plain. Geometric rewrites25% more than size-tiered, with near-equal single-run wall cost: no geometric advantage over this alternative established. See [controlled maintenance study](DLI_CONTROLLED_MAINTENANCE_STUDY.md), raw `continuation-24/`, scripts/CSV/SVG curves. CPU/training splits, per-system RSS, recall matching, routing ablation, changed-vector stream and replication remain unmeasured. Earlier pending-run entries are superseded.

Continuation25: first complete geometric10M track PASS (1M/3M/full10120191 each1 test passed); native40 publications,31.75M destination vectors,100 learned/0 fallback queries, Recall10/30 .402/.391, p50/p95 3116/8779ms, peakRSS21271168KiB. Shared build decomposition measured; see sisap23_10m/SISAP23_10M_SCALING_STUDY.md and companion reports. Static/size-tiered full comparison and recall-matched conclusions remain pending. Source3393b4a3c; raw continuation-25. Classification remains functional experimental DLI, not complete scaling evaluation.

Continuation26: `dli_destination_storage_is_independent_of_source_order_and_reopens` PASS12 native destination builds/reopens; full feature-gated `dli_` suite19 PASS/3 ignored/0 FAIL, log `continuation-26/trained-storage-test.log`. Backend correction preserves existing native publication/mutation/recovery tests. No frozen10M latency improvement is inferred from tiny debug tests.

Continuation26 routing/top-k checkpoint: `cargo test --locked --offline -p collection --lib --features 'testing,lmi-training,dli-research' dli_ -- --nocapture`:20 PASS/3 ignored/0 FAIL (`continuation-26/topk-regression-tests.log`). Adds reserved-coverage cost-floor/dedup test; full-versus-bounded winner oracle for k1/3/100 after trained-level deletion and Plain reinsertion; configured native publication/recovery fixture now enables ReservedPerLevel and materialize_topk. Ambiguity/deferred/proxy controls remain unchanged. Frozen original10M scorer count/call reconstruction100/100; offline policy comparisons are not native search tests. Initial frozen profile failed missing ambient scope; fixed harness is a separate bounded ignored run.

Continuation26 bounded frozen native profiles: full/top-k rows0–2 PASS1/1,103.89s; reserved/top-k rows0–11 PASS1/1,161.71s; fault/CPU full/top-k rows20–22 PASS1/1,105.40s. Total48 learned queries,0 fallback across these three controls (12+24+12). Debug mechanism controls only. Access instrumentation regressions20 PASS/3 ignored/0 FAIL. Initial missing-ambient harness failure retained. Major-fault/CPU trace verifies first-pass native-access outliers; see search_optimization/04_NATIVE_SEARCH_PROFILE.md. No full ingestion or new training campaign.

Continuation26 final slot/top-k rows0–11 PASS1/1,134.30s. Across four completed bounded frozen tests72 learned/0 fallback (12+24+12+24); frozen10M physical publications remain40, no new maintenance was triggered. Same-row reserved/slot quality and actual work recorded separately; all timings are debug. No active experiment needs handoff.

Continuation27: adversarial top-k fixtures, production underfill exact fallback, deferred and three-copy ambiguity checks added. Updated bounded query/update and query/proxy/publication controls execute top-k. Targeted suite24 PASS/4 ignored/0 FAIL, command same validated testing,lmi-training,dli-research `dli_` filter; log continuation-27/safety-ready.log. Population-density ranking has physical-population/slot-invariance regression. Optimized frozen study is an explicit ignored test, not counted as a passed benchmark.

Continuation27 optimized gate: release safety24 PASS/4 ignored; frozen native matched-work study1 PASS421.06s,480 learned/0 fallback; untouched config/descriptor hashes and no native maintenance events. Independent score/version and executed-bucket coverage postprocessor PASS. Materialization pairs72/72 identical ID-score-version sets; four score-tied permutations obey native score-only comparator. Priority-cache optimization: 600 frozen-input +600 synthetic order/count equivalence cases, six alternating optimized microbenchmark repetitions, then24 native regressions PASS/4 ignored. Full-query release results are pre-priority-cache; do not conflate them with the isolated planner speedup.

Continuation28:25 PASS/6 ignored with testing,lmi-training,dli-research; log continuation28/frontier-safety.log. Adds cached/uncached complete-order/work equality, T1 density identity and invalid-temperature rejection. Existing delete/deferred/duplicate/Plain/proxy/update/publication/recovery/top-k tests retained. New frontier and private teacher-control ignored tests require explicit bounded execution, not counted as passed.

Continuation28 execution preparation: refined offline validation locks12 native cases across slot/reserved/density/temperature-density; release build complete, no new ingestion. Added strict native/exact oracle analysis, paired priority controls, bounded private65K teacher factorial, plotting and static10M preparation. Report search_optimization/08_RECALL_FRONTIER_AND_CALIBRATION.md distinguishes completed offline coverage from pending native results. Independent persistence unavailable (user-systemd denied); launcher records this explicitly.

Continuation29: offline locality replay covers 144 existing held-out member-query selections and confirms native candidate sorting; projection feasibility control uses 65,536 vectors/32 queries with a local exact Float32 oracle. These are experimental analyses, not native compressed-index correctness or concurrency tests.

Continuation30: segment candidate_scoring_v120 suite9 PASS/1 ignored; explicit ignored native65K scalar shortlist fixture1 PASS. Native create/load/missing-artifact/delete and exact rerank score equality checked; no cross-segment compressed-path or10M latency claim. Logs continuation30/regression.log and native-subset.log.

Continuation31: full feature-gated collection dli_ suite25 PASS/6 ignored after actual learned-posting quantized rerank/deletion/Plain reinsertion/missing-object fixture. Default-path concurrency/publication/reopen regressions retained; they do not establish quantized-specific persisted recovery or concurrent publication. Failed/corrected logs continuation31.

Continuation32: partition_oracle.py executed on32 queries/65K pool with actual saved postings and local Float32 oracle; Python compilation passes. Archive extraction paths validated and SHA256/ZIP comments recorded. Native scalar release experiment has been launched but is not counted PASS until completed. No new quantized-publication/recovery guarantee claimed.

Continuation33: completed prior release native scalar smoke1PASS verified from continuation32/release-quantized.log. New learned32-query fixture compilation pending (continuation33/learned-release.log); bucket override unexecuted, no model comparison PASS claimed. Python result analyzer executed on completed smoke and py_compile checks pass.

Continuation34: completed native learned32-query quantization fixture1PASS from prior run, analyzed without duplicateexecution. Python analyzers compile; bucket factorial is running, NOT counted PASS. Default quantization remains off and quantized-specific recovery/publication acceptance not asserted.

Continuation35: native128/256 complete; fresh548 still active at check. Refined250-step offline analysis uses explicitly labelled older548 baseline:95% coverage costs9825/7450/5827 entries for128/256/548. Python analysis and plotting executed; no duplicate training. Warm ABBA/BAAB scorer control implemented but release compilation pending, not PASS. No quantized promotion or scaling gate passes. Managed sessions79776 and38114 have no independently verified persistence. Raw continuation35.

Continuation36: fresh native128/256/548 factorial completed;548 byte-identical historicalrouter/postings/capture/curves. Warm optimized ABBA scalar12832queriesx8passes1PASS, exact conditionalRecall10/30, no majorfaults. New native cross-generation object swap rejection and configured quantized learned-segment reopen/deletion/Plain-reinsert/missing-object regressions included:26PASS/6ignored (final-regression.log). No claim of quantized-specific concurrent-publication or corrupt-persisted recovery;300K gate remains closed.

Continuation36 additional: quantized-publication.log1PASS covers native optimizer success/cancel with mutation and learned quantized cancellation recovery. closure-regression.log26PASS/6ignored includes native corrupted/missing quantizedmetadata and segment reopen. Explicitly excludes old learned query spanning finalswap and full Collection::load compressed-artifact reconstruction.

Continuation37: corrupt-recovery-regression.log26PASS/6ignored, includes barrier-pinned quantized learnedquery across final native optimizer swap, configured4publication/completeCollection reopen, mixed missing scalar metadata, corruptJSON and incompatibledimension recovery with exactfallback and zero learned attribution. Learned native loader corruption degrades safely; cancelled operation result preserved. Debug correctness only;65K fullCollection performance/resource gate still open.

Continuation38: full65K pool oracle preparation executed successfully for32 previously used diagnostic queries; input/output hashes recorded. No new native performance/correctness regression or collection-level quantized scoring test claimed.

Continuation39: segment candidate scorer9PASS/1ignored, collection dli_26PASS/6ignored, quantized scoring conservation control1PASS with DLI_REQUEST_SCORING_PROFILE=1. Learned-only request profile does not count Plain/exact fallback or assert complete query attribution.

Continuation40:
- `cargo test -p collection --features dli-research,testing --release --lib tests::lmi_lifecycle::dli_sisap_scaling_benchmark::sisap23_65k_multilevel_collection_s0_vs_s2 -- --ignored --exact --nocapture`: 1 PASS, release, actual Collection path, four automatic publications, 65,536 unique Float16 vectors, disjoint 16K level 1 + 48K level 2 + 1,536 Plain; 64 paired queries, S0/S2 identical plans, 0 fallback, exact full-pool oracle and clean reopen. Raw run `continuation-40/multilevel-native-retry1/build-and-run.log`; source `ceca71685743b7c3c66c57114faa3cde171d5f28`.
- The earlier 20K-batch benchmark attempt failed before search at the intended topology assertion: native state had roles {0,2}, not {0,1,2}. Preserved at `continuation-40/multilevel-native/`; fixture corrected and release rerun, not suppressed.
- `cargo test -p collection --features dli-research,testing --lib recursive_storage_measurement_includes_nested_mmap_chunks`: 1 PASS; validates recursive native mmap artifact accounting.
- `cargo test -p collection --features dli-research,testing --lib collection_manager::dli_native_route::tests`: 13 PASS; stale sources, native publication, mutations, quantized-generation rejection/reopen and visibility.
- Historical full DLI collection regression: 26 PASS, prior checkpoint `continuation-39` (unchanged by this continuation).
- Query rows 900–963 are unreported in logs for continuations26–38, but earlier use has not been excluded. Treat the 32 row932–963 test split as diagnostic, not proven untouched. No 300K run.

Continuation40 request-local fallback profile follow-up (PyTorch 2.5.1, shared research target, `--locked --offline`, features `testing,lmi-training,dli-research`): `collection_manager::dli_native_route::tests::dli_topk_underfill_uses_complete_native_fallback` PASS; verifies linked request ID, explicit underfill reason, nonzero exact scorer successes, fallback and whole DLI-shard timers, and native result count. `collection_manager::segments_searcher::tests::native_exact_profiles_are_request_local_under_concurrency` PASS; simultaneous full and ID-filtered holders retain independent successful scorer counts. Full native DLI routing module 13 PASS; `tests::lmi_lifecycle::dli_recovery_control` PASS. Existing global scorer counters are not used for request deltas. Latency not measured in these tests.

Continuation41 (independent audit; `--locked --offline`, features `testing,lmi-training,dli-research`, shared research target):
- At `7a499ea92`: `dli_` + `native_exact_profiles`: 32 PASS / 0 FAIL / 7 ignored (`continuation-41/commit2-accounting-suite.log`). New tests:
  - `dli_request_events_are_final_and_request_local_under_concurrency` (16 concurrent requests, exact fixture-derived Plain/learned counts, one event each)
  - `dli_request_events_cover_rejection_and_unavailable_quantization`
  - `dli_request_events_absent_when_profiling_disabled`
  - `invalid_quantized_shortlist_environment_selects_original_scoring`
  - Underfill and exact-concurrency tests strengthened from inequalities to equalities.
- At `277cf0d94`: `dli_`, `native_exact`, `destination_quantization`, `lmi_lifecycle`, `worker_lifecycle`: 35 PASS / 0 FAIL / 7 ignored (`lifecycle-fixes-suite.log`). Covers:
  - degraded quantization: route-level, plus Collection reopen with missing/corrupt/incompatible metadata giving `learned=1 exact=0 degraded=1`;
  - destination quantization derivation;
  - activation rejection with generic optimizers (`None`, `Some(1)`).
- Segment `candidate_scoring_v120` + `lmi_static_v120`: `lmi-research` 9+8 PASS; `lmi-scorer-profile` only 7+8 PASS (`segment-feature-split.log`). `cargo tree -e features` under `collection/dli-research` resolves segment `lmi-scorer-profile` + `lmi-training`, without `lmi-research`.
- Intermediate commits `593225584`/`74bb36b63` were not separately compiled; the final tree containing them was tested. Ignored release benchmarks and the workspace suite were not run.
- After lint fixes: same filter 35 PASS / 0 FAIL / 7 ignored (`final-suite.log`). Clippy (`collection`, DLI features) shows no warning on audit-changed lines; pre-existing research-code warnings remain (`clippy-collection.log`).

Continuation42–44 (`--locked --offline`, features `testing,lmi-training,dli-research`):
- **Segment** (`continuation-43/segment-static-suite.log`), with `lmi-research`: lmi_static_v120 9, lmi_shell_v120 3, lmi_training_v120 5, candidate_scoring_v120 9 + 1 ignored, dli_native_topology 1, all PASS. lmi_static_v120 also passes without `lmi-research` (9). New: `underfilled_learned_probe_widens_to_fill_top`.
- **Collection, dev:** `dli_`, `native_exact`, `destination_quantization`, `lmi_lifecycle`, `worker_lifecycle` — 35 PASS / 0 FAIL / 9 ignored (`collection-suite-f12.log`); `local_shard` 18 PASS. Includes the F7 runtime-update rejection and an unchanged `config.json`.
- **Concurrent workload** (ignored test, perf): readers 1/4/8 × 1,500 operations, all PASS, 0 violations, graceful reopen 16/16 learned (`continuation-43/workload/`). F12 fix verified 3/3 without a test-side flush.
- **Selection frontier** (ignored, perf): 65K, 320 queries × 11 budgets × 6 configurations, PASS in 166 s (`continuation-42/frontier-run.log`). 10M harness validation PASS (`frontier-10m-validation.log`).

Continuation45 (H-10M analysis, no new runs):
- PBS 25677858 (`dli-10m-frontier`, `072be2e0c`, binary `09224072…`, perf profile, features `testing,lmi-training,dli-research`):
  - ingestion `sisap23_scaling_static_lmi_vs_temporal_dli` exit 0, 40 publications;
  - `dli_65k_selection_frontier` 1 PASS (1,079 s), 8,064 rows complete.
- `analyze_10m.py` integrity checks: 0 violations on 10M and 65K data.
- Not run: HNSW, A2, latency, Collection search, replicates.
