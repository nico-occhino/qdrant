# A16 results: snapshots, restore and shard transfer of DLI and CLI collections (Qdrant)

**Date:** 2026-12-07. **Protocol:** `../PREREGISTRATION.md` A16 (written before any cluster run).
**Code:** commit `b27b02a1c` (fixes and tests); records in `../a16/`.
**Kind of result:** an engineering pass/fail test of Task 4.2's integration claim, like A15. There is no performance
estimand, and no number here enters a benchmark family. Every run is reported.

## 1. Question
`research/INTEGRATION_STATUS.md` (6 Dec) listed two gaps for the DLI (temporal, DLI-best configuration) and the
collection-level CLI:
1. **Snapshot / restore:** never tested. Only the static LMI was (E2).
2. **Shard transfer between nodes:** never exercised. Shards stayed on the node where they were created.

Does a DLI or CLI collection survive Qdrant's snapshot, restore and shard-transfer paths with its learned index, its
data and correct answers?

## 2. In-process tests and the two defects they found
**Tests:** `lib/collection/src/tests/lmi_lifecycle/snapshot_restore.rs`. Each test uses one engine (DLI or CLI) on
1,500 clustered 32-d points with 150 deletes, after maintenance. The answers are compared at budgets 64, 400 and
1,000,000 (exhaustive), with limit 10.

| Test | Before the fixes | After the fixes |
|---|---|---|
| CLI: full collection snapshot → restore → load; shard snapshot → restore into a new collection | pass | pass |
| DLI: the same | **fail**: the restored DLI was not installed (exact search only) | pass |
| CLI: three snapshots while a writer upserts | **fail**: 1 → 2 segments | pass (1 segment) |
| DLI: the same | **fail**: 3 → 5 segments | pass (3 segments) |

"Pass" means every answer (ids and score bits) and every work count (`dli_scored`) of the restored copy equals the
source's at every budget. It also requires that the restored DLI answers through its learned levels (learned-query
counter rises, no exact fallback) and that the copy keeps working: a further 300 points and maintenance, after which
the exhaustive budget still equals exact search. After the fixes all four tests passed in 3 of 3 repetitions. Qdrant's
existing snapshot (41), shard-holder (31), local-shard (18) and learned-index lifecycle (21) tests still pass, and a
build without the research features compiles.

### Defect 1: the DLI hierarchy did not travel with its segments
The DLI's hierarchy descriptor (`dli_hierarchy.json`) names the level of every segment. It lives in the shard directory
next to `segments/`. Shard snapshots archived the segments, the WAL and the clock maps, but not the descriptor, and
`LocalShard::move_data` and `LocalShard::clear` did not know about it. A restored DLI shard therefore found no
descriptor and took its fail-closed path: exact search until the next update, then a full retraining of every level.
A shard replaced by a restore could also keep the previous shard's descriptor. Validation rejects such a descriptor, so
the answers stayed correct, but the trained index was lost.

The CLI was not affected: its state is a file of its segment, already in the segment's snapshot file list.

### Defect 2: a snapshot under writes left a stray segment
To keep accepting writes while it copies, Qdrant wraps every segment in a proxy and sends new writes to a temporary
segment. After the copy, a non-empty temporary segment joins the shard. A DLI hierarchy names its members, and a CLI
collection is designed to keep one segment, so the extra segment was outside both designs.

### Fixes (dated engineering changes, commit `b27b02a1c`)
- **Descriptor in the snapshot.** The shard snapshot writes the descriptor built from the active in-memory hierarchy.
  It does so only if the hierarchy's generation is the same before and after the segments are copied; if a
  publication happened in between, it writes none, and the restored shard fails closed as before. On load, the
  restored shard validates the descriptor against its segments, as on any load.
- **Descriptor on restore.** `LocalShard::move_data` moves the descriptor into place, and `LocalShard::clear` removes
  it, so a replaced shard never keeps a stale one.
- **No stray segment.** For DLI and CLI collections only, the snapshot holds the read side of the shard's update lock
  while it copies the segments. Writes are still accepted and logged in the WAL, but are applied to segments only after
  the copy. The temporary segment then stays empty and is dropped. The cost is that writes stall for as long as the
  copy takes; that stall was not measured on a large collection.

## 3. Cluster runs
**Setup.**
- Two research-server nodes (`qdrant`, debug build, features `cli-research`, from `b27b02a1c`; binary sha256 prefix
  `cefd7ba0e6f17d5d`), in cluster mode on one machine, with local disk.
- Collections configured as the in-process tests (`../a16/config-dli.json`, `../a16/config-cli.json`): one shard,
  replication factor 1.
- Data: 3,000 points in 10 batches with maintenance, then 300 deletes, leaving 2,700 live; 12 queries.
- Each run moves the shard to the other node with `move_shard`.
- Driver: `../a10/shard_transfer_check.py`.

**Result: 8 of 8 runs pass every criterion.**

| Arm | Method | Writes during transfer | Transfer time | C1 transfer | C2 every acknowledged write present | C3 G1 = 10 at exhaustive budget | C4 learned routing on target | C5 identical to source |
|---|---|---|---|---|---|---|---|---|
| DLI | snapshot | no | 1.9 s | pass | pass | pass | pass | **pass** |
| DLI | snapshot | 3,360 points | 3.9 s | pass | pass | pass | pass | n/a |
| DLI | stream_records | no | 0.5 s | pass | pass | pass | pass | n/a |
| DLI | stream_records | 1,310 points | 0.5 s | pass | pass | pass | pass | n/a |
| CLI | snapshot | no | 0.7 s | pass | pass | pass | pass | **pass** |
| CLI | snapshot | 1,470 points | 0.9 s | pass | pass | pass | pass | n/a |
| CLI | stream_records | no | 0.5 s | pass | pass | pass | pass | n/a |
| CLI | stream_records | 1,200 points | 0.5 s | pass | pass | pass | pass | n/a |

How to read the columns:
- **C2:** the live set's count and the sha256 of the sorted ids equal the set implied by all acknowledged writes.
- **C3:** checked twice, right after the transfer and again after 300 more points and maintenance on the target.
- **C4:** after the first maintenance on the target, a budget-64 search scores fewer vectors than the live count, and
  telemetry reports no maintenance error.
- **C5:** every answer, score and work count right after the transfer equals the source's before it. It applies only
  to quiet snapshot transfers.
- **Transfer time:** includes the driver's 0.2 s polling. Under writes, the writer starts 0.5 s before the transfer
  and stops 0.5 s after it.

**Work at budget 64 on the target** (vectors scored per query; `a16/*/result.json`):

| Run | Right after the transfer | After maintenance on the target | Live on the target |
|---|---|---|---|
| DLI snapshot quiet | 1,489–1,492 (as the source) | 1,489–1,492 | 3,000 |
| CLI snapshot quiet | 66–110 (as the source) | 66–101 | 3,000 |
| CLI stream_records quiet | **0** (no CLI yet: the shell answers by exact search) | 65–128 | 3,000 |
| DLI stream_records quiet | 247–1,735 (hierarchy rebuilt from the streamed points) | 247–1,735 | 3,000 |

## 4. What it shows
- **Snapshot method.** A DLI or CLI shard moves to another node with its trained state, and answers exactly as before:
  every answer, score and work count is identical.
- **Stream-records method.** Only the points move. A DLI target rebuilds its hierarchy as the points stream in, so its
  answers differ from the source's but stay correct. A CLI target answers by exact search until its first maintenance
  step, then routes through its own newly built CLI.
- **Writes during a transfer.** No acknowledged write was lost under either method. In two runs under writes
  (CLI snapshot, DLI stream_records), Qdrant logged one transient warning at the moment the target took over: "Failed
  to update shard transfer … No target shard 0 found for update". Both writes concerned were acknowledged, and C2
  holds. This is upstream Qdrant behaviour, not a learned-index defect.

## 5. What it does not show
- **Not tested:**
  - replication factor above 1, and resharding;
  - partial snapshot recovery (a stale descriptor there is rejected by validation, so it fails closed, but this was not
    run);
  - cluster-wide snapshots;
  - nodes on separate machines.
- **Scale.** The collections are small (≤ 6,360 live points); the write stall that a snapshot of a large DLI or CLI
  collection causes was not measured.
- **Build.** The cluster runs used a debug build, so the transfer times only show that the transfers complete; they are
  not performance numbers.
- **Analysis.** One analyzer, as A15: these are pass/fail checks computed by the driver. The per-run records in `../a16/`
  allow an independent re-check.

## 6. Reproduce
```bash
# in-process tests (LibTorch from a PyTorch 2.5.1 environment: LIBTORCH_USE_PYTORCH=1, LD_LIBRARY_PATH to torch/lib)
cargo test -p collection --features testing,lmi-training,dli-research,cli-research --lib snapshot_restore
# REST configs, then the server and one cluster run
SNAPSHOT_RESTORE_CONFIG_DIR=$OUT/configs cargo test -p collection --features testing,lmi-training,dli-research,cli-research --lib write_rest_configs -- --ignored
cargo build --bin qdrant --features cli-research
python3 research/dli/final_benchmark/a10/shard_transfer_check.py --bin target/debug/qdrant --work $OUT/runs/dli-snapshot-quiet --config $OUT/configs/dli.json --arm dli --method snapshot
```
