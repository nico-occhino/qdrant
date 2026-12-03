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

**Updated 2026-12-03.** The sections below were added after the first version (2026-11-20). They record how the
benchmark binaries, the research server and the MetaCentrum builds are made.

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

  Two additions are present in every build, because they live below the feature boundary (`segment`, `api`,
  `common`), and are inert unless a collection runs the DLI:
  - `SearchParams.dli_budget` (REST; gRPC field 7);
  - `HardwareUsage.dli_scored` (gRPC field 12; REST `usage.hardware.dli_scored`).
- **`lmi-training`** links libtorch (above). `dli-research` implies it for `collection`.
- **Runtime environment variables used by the benchmark binaries:**
  - `QDRANT_LMI_SAMPLE_BUDGET_BYTES=2000000000`: raises the LMI training-sample memory cap (the default refuses
    the E1 sample of 100K × 768 floats, "LMI build plan exceeds component budget");
  - `QDRANT_DLI_BUILD_CPUS=<n>`: threads for native DLI builds (the default was 1 CPU; 10M runs need it);
  - `DLI_BENCH_PUBLICATION_TIMEOUT_S=14400`: the harness's wait for a DLI publication (fresh 10,000-bucket levels
    can need 45 min).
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
  `alfrid`/`tyra`; size walltimes for them or exclude them (`cl_zenon=False`).
- **Memory.** 96 GB per job (author rule), except the A10.2 memory-budget evaluation jobs.
- **Walltime.** At most 24 h per job (author rule, 2026-11-29); a longer workload is split, never extended beyond
  24 h.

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
