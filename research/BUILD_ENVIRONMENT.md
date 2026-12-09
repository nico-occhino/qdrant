# Local build environment (WSL)

The LMI training path (`lmi-training` feature, `tch` 0.18) links against libtorch from a
Python PyTorch install. `tch` 0.18 requires **torch 2.5.x**.

The durable environment is the conda env `lmi-rust-inspect` (torch 2.5.1+cpu, Python 3.11).
Do not point builds at a Python venv inside a temporary scratch directory; one such venv was
lost when its scratch directory was cleared.

```bash
V=~/miniconda3/envs/lmi-rust-inspect
export PATH=$V/bin:$PATH
export LIBTORCH_USE_PYTORCH=1
export LD_LIBRARY_PATH=$V/lib/python3.11/site-packages/torch/lib
unset LIBTORCH LIBTORCH_BYPASS_VERSION_CHECK
```

Changing the torch environment rebuilds `torch-sys` and everything that depends on it.

**Updated 2026-12-03, 2026-12-05 and 2026-12-09** (A13 jobs, CLI batched placement, window flush; § A13 at the end). The sections below were added after the first version (2026-11-20). They record
how the benchmark binaries, the research server and the MetaCentrum builds are made, and (2026-12-05) the work
counters, parallel evaluation, resumable runs and the A10.3 multi-node server jobs.

## Profiles and features

| Build | Command (local, with the environment above) | Used for |
|---|---|---|
| Collection test binary, benchmark profile | `cargo test --profile perf -p collection --lib --features 'testing,lmi-training,dli-research' --no-run` | every benchmark harness run (`dli_phase3_workload`, `dli_a10_3_reference`, ...), locally and in PBS jobs |
| Research server | `cargo build --profile perf --bin qdrant --features dli-research` | A10.3 multi-node (about 9 min incremental, 164 MB binary) |
| Default server | `cargo build --release --bin qdrant` | upstream-compatible check; the public API is unchanged without the feature |

- **`perf` profile.** Qdrant's own profile for performance testing (`Cargo.toml`): it inherits `release`, with
  `opt-level = 3`, no LTO and 256 codegen units, so it builds faster than `release`. Every PBS script under `research/` that builds Rust uses it (13 scripts
  at 2026-12-03, from the IVF ablation to A10).
- **`dli-research` (root crate, since 2026-12-02).** Forwards to `storage/dli-research` and `collection/dli-research`.
  It adds, only in research builds:
  - `CreateCollection.dli_experimental`: the collection's DLI configuration as JSON text, carried by Raft to every
    peer;
  - per-shard DLI telemetry (`local.dli` in `/telemetry`).

  Additions present in every build, because they live below the feature boundary (`segment`, `api`, `common`), and
  inert unless a research build fills them:
  - `SearchParams.dli_budget` (REST; gRPC field 7);
  - `HardwareUsage.dli_scored` (gRPC field 12; REST `usage.hardware.dli_scored`): vectors scored by the DLI route;
  - `HardwareUsage.vectors_scored` (gRPC field 13; REST `usage.hardware.vectors_scored`, since A10.3): vectors scored
    by any segment search, filled from the per-segment `TaskScoringProfileGuard` (graph traversal, entry points,
    plain scans; index builds excluded). It is the final benchmark's HNSW work, now reported per request and summed
    over local and remote shards like `dli_scored`. Test:
    `tests::hw_metrics::test_vectors_scored_equals_guarded_segment_search`.
  - Why: A11 found its HNSW work field zero, because the process-wide `SCORING_SUCCESSES` counter counts only plain
    scans, and only with `QDRANT_MEASURE_SCORING`.
- **`lmi-training`** links libtorch (above). `dli-research` implies it for `collection`.
- **Runtime environment variables used by the benchmark binaries:**
  - `QDRANT_LMI_SAMPLE_BUDGET_BYTES=2000000000`: raises the LMI training-sample memory cap (the default refuses
    the E1 sample of 100K × 768 floats, "LMI build plan exceeds component budget");
  - `QDRANT_DLI_BUILD_CPUS=<n>`: threads for native DLI builds (the default was 1 CPU; 10M runs need it);
  - `DLI_BENCH_PUBLICATION_TIMEOUT_S=14400`: the harness's wait for a DLI publication (fresh 10,000-bucket levels
    can need 45 min).
  - `DLI_EVAL_THREADS=<n>` (A13 E-1): evaluates the queries of a **work pass** on n threads (`eval_map` in
    `dli_selection_frontier.rs`, rayon). Results come back in query order, so the files equal a sequential run's
    except the timing field `elapsed_ns`. Never used for timed passes. Default 1 (the sequential path).
  - `DLI_EVAL_PARITY=1` (A13.6a gate): re-evaluates the same flushed snapshot on one thread and requires every row of
    `rows.jsonl` and `reference_costs.jsonl` to equal the parallel pass's, timing removed
    (`assert_rows_equal_but_timing`). Any iteration over a `HashMap` on this path breaks it (fixed with a `BTreeMap`
    in `328d9ef72`).
  - `DLI_P3_COLLECTION_ROOT=<dir>` and `DLI_P3_BATCH_WINDOW=lo:hi` (A13 E-2, resumable runs across 24 h jobs): the
    collection lives at a fixed path; if one is already there it is loaded (WAL replay, then DLI recovery and
    validation), not created, and only plan batches lo ≤ t < hi run. The job checks the reopened live set against the
    plan's digest before continuing. Locally, DLI-best and IVF rows equal an uninterrupted run's exactly; HNSW reopens
    correctly but its rows differ, as between any two HNSW builds. Both unset: unchanged behaviour. The final
    benchmark's own runs never resume (A7.5: a killed job is not extended or resumed).
    **Since 2026-12-09 (`5210df07c`)** every window ends with `flush_and_ack_local_for_test()` (one pass of Qdrant's flush
    worker: flush the WAL and every segment, persist clocks, acknowledge the WAL). Before it, a reopened window replayed
    WAL operations its segments already held (deletes counted again, CLI inserts re-routed, the MLP CLI drift signal
    shifted); `stop_gracefully()` flushes nothing and a plain `full_flush()` does not acknowledge the WAL. A13 window
    jobs must use a commit with this fix.
- **Research server settings** (A10.3; environment variables, no config file edits):
  `QDRANT__CLUSTER__ENABLED=true`, `QDRANT__SERVICE__HARDWARE_REPORTING=true` (needed for `dli_scored`),
  `QDRANT__SERVICE__MAX_REQUEST_SIZE_MB=512` (one 5,000-point insert chunk is about 40 MB of JSON), and
  `QDRANT__TELEMETRY_DISABLED=true` (no usage reports leave the machine).
- **Protobuf.** `lib/api/build.rs` regenerates `lib/api/src/grpc/qdrant.rs` from the `.proto` files on build; commit
  the regenerated file with any proto change.

## MetaCentrum builds

Jobs never build from a working tree. Each campaign stages a read-only input directory under `$ROOT/<campaign>/`:
- `source.bundle` (a `git bundle` of the branch) and `native.commit` (the exact commit);
- `vendor.tar` (all crates, for `cargo --offline`) and `cargo-config.toml` (with `__VENDOR_DIR__` replaced at job
  start). Both are hard links to the staged copy of the A9 campaign, so they are not copied again;
- `inputs.sha256`, checked first by every job.

In the job:
1. `source $ROOT/development-search-timeout-24900597-20261026/sisap23-build-environment-v1.sh`, then
   `sisap23_export_build_environment`, `sisap23_load_build_modules` and `sisap23_check_build_environment` (the
   toolchain record is saved as `toolchain.txt`). Python for analysis is `$ROOT/envs/py312-torch251/bin/python`.
2. Clone the bundle with Git LFS disabled (`GIT_LFS_SKIP_SMUDGE=1`, empty LFS filters), check out the commit and
   require a clean tree.
3. **Binary cache.** The key is the first 24 hex digits of the SHA-256 of the tree hashes of `lib`, `src`,
   `Cargo.toml` and `Cargo.lock` at that commit, so commits that change only `research/` reuse the binary. The
   cache is `$ROOT/dli-emma-path-20261120/bin-cache/<key>/` (binary, its sha256 and a provenance JSON); a miss
   builds with `cargo test --locked --offline --profile perf ... --no-run` and publishes atomically
   (`mv` of a job-private directory).
4. Run the in-job unit tests (named `--exact` tests) and Python known-answer tests before any measurement.
- **Nodes.** `cpu_vendor=amd`, and the job checks AVX and FMA. `zenon*` nodes run about 2× slower than
  `alfrid`/`tyra`; size walltimes for them or exclude them (`cl_zenon=False`). Jobs that exit within seconds with empty
  logs have all started on zenon12 or zenon7 (26377809, 26400002, 26375333; other zenon nodes completed normally).
  The binaries are generic x86-64 (no `target-cpu` flags; SIMD chosen at run time), so a job that does not time
  anything may run on Intel nodes too (the A13 pilots, 2026-12-09).
- **Memory.** 96 GB per job (author rule), except the A10.2 memory-budget evaluation jobs, A13 (pilots 192 GB with
  400 GB SSD; windows up to 384 GB with 800 GB SSD; measured peaks: HNSW pilot 110 GB, IVF/5 pilot 144 GB in the
  cgroup) and the A14.3 runs lowered to 48 GB per node while queued (author's decision).
- **Walltime.** At most 24 h per job (author rule, 2026-11-29; IVF/5 windows of A13 up to 60 h, A13.10); a longer
  workload is split, never extended beyond the rule. Evaluation time grows with the live set, so project a split from the first batches (A10.3: about 8 s per
  1,000 live points for 250 queries on one node) rather than from the first batch alone.
- **Memory** is requested per node in multi-node jobs (A10.3b): `select=S:ncpus=8:mem=96gb:...` gives S × 96 GB.
- **Analysis jobs** also request 96 GB (three that did not are recorded as resource deviations, 2026-12-05).

## A10.3 multi-node server jobs (`a10/pbs/a10_3_run.pbs`)

- **Request.** `qsub -l select=S:ncpus=8:mem=96gb:scratch_ssd=100gb:cpu_vendor=amd:cl_turin=True -l place=scatter
  -l walltime=20:00:00 -v IN=<staged>,ARM=DLI-best|HNSW,S=<S>[,QUERIES=lo:hi] a10_3_run.pbs`. Nodes are not requested
  whole (A10.3a); one CPU model across the job's nodes is checked at start, and the job stops otherwise.
- **Two cached binaries,** keyed by the same source key: `<key>` (the collection test binary, which writes the arm's
  collection config with `DLI_A10_3_CONFIG_ONLY=1`) and `<key>-server` (the research server,
  `cargo build --profile perf --bin qdrant --features dli-research`).
- **Starting the cluster.** The job writes `start-node.sh` and starts it on each node with `pbsdsh`: node 1 first,
  then every other node with `--bootstrap http://<node 1>:<p2p port>`; it waits for `/readyz` on each node and for S
  peers in `/cluster`, and records `cluster.json`. Server settings are environment variables (§ Profiles and
  features) plus per-node storage and snapshot paths.
- **Shared nodes need three precautions** (each found by a failed or faulty job on 2026-12-05):
  1. **Scratch per node.** Each node finds its own `/scratch*/<user>/job_<id>` or `/scratch*/*/<user>/job_<id>`;
     the head node's `$SCRATCHDIR` is not valid on a sister node with another scratch layout (26295510; fixed in
     `fe1c14a24`).
  2. **Ports per job:** `PORT_BASE = 20000 + 3 * (job number mod 3000)` for HTTP, gRPC and p2p, written to
     `ports.txt` (A10.3a).
  3. **Stop the servers before persisting:** `stop-node.sh` on every node (TERM, up to 60 s, then KILL) before
     `SHA256SUMS` and the removal of `bin/`. A separate script, so that `pkill -f` cannot match its caller. Without
     it, `rm` met an NFS placeholder of the open binary and the node logs grew after hashing (26295517, 26296298;
     fixed in `42999be7a`).
- **The driver** (`a10_3_driver.py`) replays the plan over REST to node 1, queries every knob of the arm's grid
  (`--queries lo:hi` for a query range, `--timed` for the warm and timed passes), and takes work from
  `usage.hardware.dli_scored` (DLI-best) or `vectors_scored` (HNSW).
- **After the job:** `a10_3_run_gates.py` runs inside it (`gates.json`). The analysis input list is written by
  `a10_3_make_inputs.py` from the admitted jobs, and `pbs/a10_3_analyze.pbs` re-checks every run (checksums and
  gates on the published plan) before `a10_3_analyze.py`.

## CLI arms in the research builds (A11, A14; added 2026-12-06)

- **Features.** `cli-research` (root crate, `storage`, `collection`, `segment`) implies `dli-research`. Binaries built
  with it are cached under the source key with a suffix: `<key>-cli` (collection test binary,
  `--features 'testing,lmi-training,cli-research'`) and `<key>-server-cli` (`cargo build --profile perf --bin qdrant
  --features cli-research`). The DLI-only binaries keep `<key>` and `<key>-server`.
- **Collection setting** `cli_experimental` (JSON text in `CreateCollection`, carried by Raft): one appendable LMI-shell
  segment per shard, `max_optimization_threads = 0`, replication 1. Budget: `SearchParams.dli_budget`; work:
  `usage.hardware.dli_scored`.
- **Maintenance step through the server (A14.3):** `POST /collections/{c}/research/cli_step` runs one CLI step on
  every shard the peer holds and returns each shard's record (`LocalShard::cli_step`). Research builds only; the
  driver calls it on every node after each batch.
- **Filtered CLI search (A14.4):** a filtered dense query on a CLI shell takes `CliHost::filtered_search` (width from
  the budget, static LMI break-even between the exact plan through the payload index and the routed plan, doubling
  until min(k, live) hits). Test builds also record each request's plan choices in
  `cli_host::FILTERED_TRACE` (never compiled into a server); the harness drains it per request.
- **Harness `cli_collection_workload`** (one point per update, in plan order): `CLI_ROUTING` (mlp | centroid),
  `CLI_SIGNAL`, `CLI_BMAX` (500), `CLI_THREADS`, `CLI_SEED`; `DLI_P3_SETS` (filtered A10.1 sets included: payload
  inserted and indexed); `DLI_P3_TIMED`; `DLI_A11_QUERIES=lo:hi`; `DLI_P3_EVAL` and `DLI_P3_KEEP_COPY_DIR` (A10.2
  snapshot); `DLI_P3_SHARDS` (several local shards, each stepped per batch); `DLI_A10_3_CONFIG_ONLY=1` (write the REST
  collection body and stop). Set `OMP_NUM_THREADS` to the job's CPUs, as A11 did.
- **Tests:** `cargo test -p segment --features testing,lmi-training,cli-research --test cli_segment --test cli_filtered`.

## Regression suites

The LMI/DLI regression suites used before merging into `main`:

```bash
cargo test --offline --locked -p segment --features testing,lmi-training \
  --test lmi_filtered_v120 --test lmi_static_v120 --test lmi_shell_v120 \
  --test lmi_training_v120 --test dli_native_topology --test candidate_scoring_v120 \
  --test supervised_routing_v120
cargo check --offline --locked -p segment --features testing,lmi-research,lmi-training --tests
cargo test --offline --locked -p segment --lib --features testing,lmi-training lmi
cargo test --offline --locked -p collection --lib --features testing,dli-research -- lmi dli
cargo build --offline --locked --release --bin qdrant
```

Since the final benchmark (2026-11-26) and A10 (2026-12-02), also:

```bash
# collection DLI/LMI/hardware-usage tests in the benchmark profile (61 tests at 2026-12-03)
cargo test --profile perf -p collection --lib --features 'testing,lmi-training,dli-research' -- dli lmi hw
# the research server and the default server must both compile
cargo check --features dli-research --bin qdrant
cargo check --bin qdrant
# Python known-answer tests of the planners, gates and analyzers (run with `python3 -I`)
research/dli/final_benchmark/{test_fb_plan,test_oracle_check,test_analyze_final,test_a8_analyze}.py
research/dli/final_benchmark/a10/{test_a10_plan,test_a10_gates}.py
research/dli/final_benchmark/a10/{test_a10_3_run_gates,test_a10_3_analyze,test_a10_3_make_inputs,test_a10_3_gate_check}.py
research/dli/final_benchmark/a10/{test_a11_gates,test_a11_analyze}.py
research/dli/final_benchmark/a13/{test_a13_plan,test_a13_analyze,test_a13_windows,test_compare_runs}.py
research/dli/final_benchmark/a10/{test_a14_3_analyze,test_a14_4_analyze,test_a14_4_make_inputs}.py
research/dli/final_benchmark/pg_task43_independent/test_t43_independent.py
# CLI write path (2026-12-08/09): bit-identical batched placement, and every CLI suite
cargo test --release -p segment --features testing,lmi-training,cli-research --lib insert_speed_tests
cargo test --release -p segment --features testing,lmi-training,cli-research \
  --test cli_stage_a --test cli_stage_b --test cli_segment --test cli_filtered
```

- **Known pre-existing failures under features.** `cargo check -p storage --features dli-research --tests` fails on
  `VectorParamsDiff.lmi_config` in old storage tests; the storage test suite is run in the default build.
- **Known warning.** In the default build, `NativeExactSearchProfile` is unused (`dead_code`); it is used only with
  `dli-research`.

For an upstream sync, also run the full `segment`, `collection` and `shard` lib suites
(`cargo test --offline --locked -p <crate> --lib --features testing`; add `dli-research` for
`collection`).

## Upstream syncs

`main` follows upstream **release tags** (not `upstream/dev`) by merge, never rebase:
experiment provenance files cite exact commit SHAs, and a merge keeps them valid.

## A13 (100M) jobs and settings (added 2026-12-09)

- **Job script** `research/dli/final_benchmark/a13/pbs/a13.pbs`, modes `prepare` (HDF5 → flat Float16 corpus, plan and
  streamed G1 gold, `--rows 100000000`), `parity` (the A13.6a gate on the 1M W1 plan: each evaluated batch re-evaluated
  on one thread, rows must match), `pilot` (batches 0–5, validation panel at batches 0 and 5) and `window`
  (`WINDOW=lo:hi`, state on shared storage, atomic swap). Staging per commit: `$ROOT/a13-20261204/in-<sha12>/`
  (bundle, commit, hard-linked `vendor.tar` and `cargo-config.toml`) and `pbs-<sha12>/a13.pbs`.
- **A13.11 bucket sizes:** `E_BUFFER` (default 10000) → harness `DLI_E_BUFFER` (b of E1 and DLI-best; harness default
  5,000, so earlier studies are unchanged); `BMAX` (default 10240) → `CLI_BMAX`. Override with `-v E_BUFFER=…,BMAX=…`
  (the 1M code-equality gate uses `BMAX=500`).
- **`DLI_P3_SETTLE_LIMIT_S`** (harness, default 14400 = 4 h): how long a static rebuild may take. IVF/5 jobs set 180000
  (50 h); the first IVF/5 pilot (26394582) failed when its batch-5 rebuild of 32.5M points passed 4 h.
- **CLI placement in batches** (`cli_core.rs`, `routing.rs`, 2026-12-08): upserts are queued and placed in batches of up
  to 1,024 under one router; routing scores are bit-identical to one-at-a-time placement. `CLI_THREADS` (default 8)
  sizes the placement thread pool. `cli_core::set_pending_max(n)` changes the batch size (tests; 1 = the old
  behaviour); it never changes a result.
- **Gates for changed code:** `a13/compare_runs.py --ref <old run> --new <new run>` compares every row and maintenance
  record of two parity runs (timing fields and random segment UUIDs excluded). Run the new code on the reference run's
  CPU model: the MLP's SIMD path can differ between models.
- **Window planning:** `a13/a13_windows.py plan` projects every batch from a pilot's measured times and cuts windows
  under the target (20 h; 50 h for IVF/5); `chain` writes the `qsub` commands, each window `afterok` its predecessor.
- **Local builds** use `CARGO_TARGET_DIR=~/work/qdrant-cli-target`. The collection test binary's file name does not
  change with the feature set or the checkout (`collection-f7926829a1b14eb9` on 2026-12-09), so building another
  checkout into the same target directory overwrites it: rebuild before using it again.
