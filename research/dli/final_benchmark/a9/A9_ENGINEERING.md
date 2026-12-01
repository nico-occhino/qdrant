# A9 engineering log (PREREGISTRATION.md A9.7)

This file records the A9 engineering as it happens. **No step reads A9 test results.** The A9 freeze is
`fba31b729`, and the dataset draw `cc62b6872` drew `arxiv-nomic-768`, `landmark-nomic-768` and `coco-nomic-768`
(OOD).

## Status
| Step (A9.7) | What | Status |
|---|---|---|
| 1 | HDF5 / NPY → Float16 converter (`a9_prepare.py`) | **done, tested** (2026-11-30) |
| 2 | Remove the 768-d constants | **done:** planner (`a9_plan.py`), Qdrant harness (geometry from `plan.json`), CLI Stage B harness (CLI branch), job scripts (`a9/pbs/a9.pbs`, `cli_primary.pbs` `DATASET=`) |
| 3 | G1 known-answer tests at d = 64, 128, 384, 512, 640, 768, 1,024 | **done for the planner model and the oracle** (`test_a9_plan.py`) |
| 4 | Smoke runs (100,100 non-test rows, 3 batches): DreaMS, and the Euclidean / inner-product VIBE train rows | **passed** (13 of 14 runs; llama HNSW still running, 2026-12-01) |
| 5 | Metric extension (Euclidean, inner product), gate by 8 December | **passed** (2026-12-01): unit, segment and corpus-row smoke gates for E1, DLI-best, S-LMI/4 (and HNSW on Euclidean) |
| 6 | S-LMI/4 (rebuild after batches 0, 4, 8, 12, 16, 20) | **passed** smoke gates on cosine, Euclidean and inner product |

## Step 1: `a9_prepare.py`
- **Input:** a VIBE HDF5 file (`train`, `test`, `neighbors`) or a NumPy `.npy` matrix (DreaMS).
- **The rules it implements** (all from A9.2–A9.3):
  - corpora above 1M rows become a uniform 1M subset (seed 20261208), in ascending source order;
  - the test panel is 1,000 queries drawn with seed 20261207 (a permutation of all of them when there are 1,000);
  - for DreaMS, 1,000 held-out rows (seed 20261207) that are never in the corpus;
  - Float32 → Float16 by round-to-nearest-even, with no normalisation.
- **Output:** `corpus.f16`, `queries.f32`, `vibe_neighbors.u64` (only when the whole VIBE train set is the corpus),
  and `meta.json` with every SHA-256.
- **The VIBE layout,** checked on `llama-128-ip.hdf5` (downloaded to MetaCentrum only): `train` (256,921 × 128),
  `test` (1,000 × 128), `neighbors` (1,000 × 100), with attributes `distance = ip` and `dimension = 128`.

## Step 2 (planner) and step 5 (gold): `a9_plan.py`
- **What it does:** the primary's batch streams (`fb_plan.uniform_batches`) over any n, for W1 (`insert_only`) and
  W2 (`constant_r`), with one panel, `test`.
- **G1 gold per metric:**
  - **cosine:** exactly the primary's model (`fb_plan.stored_rows` / `stored_queries`), ε = d · 2⁻²⁴;
  - **Euclidean and inner product:** Qdrant stores these vectors without preprocessing, so the stored row is the
    Float16 row and the query is the Float32 query.
    - **Scores:** −‖q − x‖² and q · x, in Float64.
    - **ε per query:** d · 2⁻²⁴ · ‖q‖ · M for dot, and d · 2⁻²⁴ · (‖q‖ + M)² for Euclidean, with M the largest
      stored row norm.
    - **Why:** these are the standard bounds on the f32 accumulation error of Qdrant's scoring.
- **The plan's `gold`** is the G1 top-30; A9 reports G1 only. Each batch also stores the per-query ε (`test.eps.f64`).
- **The VIBE known-answer gate** (A9.3) is computed at the last W1 batch when the whole VIBE train set is the
  corpus.
  - **Gate:** G1 top-30 against VIBE's top-30, mean overlap ≥ 0.99.
  - **Diagnostic, recorded beside it:** a raw Float64 top-30 on the Float16 rows. If the gate fails, this separates
    Float16 rounding from an id error.

## Tests (`test_a9_plan.py`, `python3 -I test_a9_plan.py`; all pass, 2026-11-30)
1. **Cosine at d = 768** reproduces `fb_plan.stored_top_ties` exactly: top-30, s30, tie set and offsets.
2. **Euclidean (d = 1,024), dot (d = 128) and cosine (d = 384, 512, 640)** match a brute-force Float64 ranking:
   - the top-30, with ties broken by id;
   - s30;
   - the tie set, recomputed independently;
   - each top-30 is a subset of its tie set.
3. **Euclidean and dot** store the Float16 bits unchanged, and **cosine** stores unit rows.
4. **The subset and query-draw rules** are deterministic, sized correctly, and a permutation when m = 1,000.
5. **End to end on a toy `.npy`:** prepare (100 held out), then plan (constant-R, 4 batches). Dimension and
   metric are carried; no query is a corpus row; every file hash in `plan.json` verifies.

## Step 2: the Qdrant harness (`dli_selection_frontier.rs`, `dli_sisap_scaling_benchmark.rs`)
- **A process-wide geometry** `(dimension, distance)` is set once by `dli_phase3_workload` from `plan.json`
  (`dim`, `metric`).
  - **Unset, it is 768-d Cosine,** so every earlier study's code path is unchanged.
  - **It is used by:** the collection's vector parameters, the corpus reader, the query reader, the stored-vector
    oracle dump, and the routed-query preprocessing (`distance().preprocess_vector`, the identity for Euclidean
    and inner product).
- **The CLI Stage B harness** (`research/cli-20261128`, `lib/segment/tests/cli_stage_b.rs`) reads `dim` from the
  plan and refuses a non-cosine plan.

## Step 5: the metric extension (segment crate)
- **`spherical_kmeans.rs`** gains a `Geometry` (Spherical, Euclid, InnerProduct) on the same parallel Lloyd loop:
  - **Euclid** assigns by the largest x · c − ‖c‖²/2 (the smallest squared distance), in the native f32 dot
    kernel;
  - **InnerProduct** assigns by the largest x · c;
  - **both** use plain means, and skip the unit-norm input check;
  - **Spherical** adds a zero bias, so the cosine path is bit-identical (tested).
- **`training.rs`:** Euclidean and Dot fields use this parallel teacher; Manhattan keeps the naive one. The router
  (MLP) is unchanged; non-cosine queries route without preprocessing, which is the existing
  `RouterPreprocessing::Identity`.
- **`build.rs`:** the "validated for Cosine only" guard stays for production. Euclidean and Dot are opted into per
  process with `LMI_RESEARCH_METRICS=1`, which `a9.pbs` sets only for those two datasets.
- **Unit tests:**
  - Euclid recovers three separated blobs with plain means, and the spherical path rejects the same raw rows;
  - Euclid and inner-product assignment match an independent full-table reference;
  - parallel runs are bit-identical to single-threaded ones for both geometries;
  - `Spherical` through the new entry point equals `cluster_with_centers_qdrant`.

## Step 6: S-LMI/4 (`DLI_P3_STATIC_REBUILD_EVERY=k`)
- **The mechanism.** Before each batch, the harness sets the static system's optimizer jobs to 1 on batches 0, k,
  2k, … and to 0 otherwise. It does so synchronously on the shard (`update_optimizer_params_from_diff`, then
  `on_optimizer_config_update`).
  - **Between rebuilds** no optimizer runs, so new points stay in the appendable plain segment, which is scanned
    in full and counted, and nothing is re-indexed or vacuumed.
  - **On rebuild batches** the ordinary optimizer re-indexes, retraining on all live points, and the harness
    settles as in the primary.
- **Recorded per batch:** `static_rebuild` (true or false).

## Test results (local, 2026-11-30)
- **`cargo test -p segment --lib --features testing,lmi-training spherical_kmeans`:** 9 passed, including the 4 new
  geometry tests.
- **`cargo test -p segment --features testing,lmi-training --test lmi_metric_research`:** passed. For both
  Euclidean and Dot:
  - the production guard refuses the build without `LMI_RESEARCH_METRICS=1`;
  - with it, the Float16 build puts every live point in exactly one bucket;
  - a full-probe search returns Qdrant's exact-search ids and scores, for 12 queries × top-20.
- **`--test lmi_training_v120`** (the existing cosine build tests): 3 passed.
- **`cargo check -p collection --features testing,lmi-training,dli-research --tests`:** no errors; only the
  pre-existing unused-constant warnings.
- **`python3 -I a9/test_a9_plan.py`:** 6 passed.

## Preparation and smoke results (MetaCentrum, 2026-11-30 / 12-01)
- **The 7 preparation jobs** (26175634–26175645) all completed, data and plans published read-only.
  - **The VIBE known-answer gate** (G1 top-30 against VIBE's top-30 at the last W1 batch, required ≥ 0.99):
    agnews-euclid 0.9998, coco-nomic 0.9986, landmark-nomic 0.9988, llama-ip 0.9963.
  - **Not applicable** to arxiv and imagenet-align (1M subsets) or DreaMS (no VIBE neighbours).
- **The first smoke round** (26175646–26175651): E1 and S-LMI/4 passed on DreaMS. S-LMI/4 also passed on llama (dot)
  and agnews (Euclidean).
  - **E1 failed (exit 101) on the two metric datasets:** the collection's DLI activation
    (`shards/local_shard/search.rs`) still required a cosine field.
  - **The fix:** it accepts Euclidean and Dot under the same `LMI_RESEARCH_METRICS=1` switch (`4d2f5d408`). This
    is exactly what the smoke gate exists to catch.
- **The second smoke round** (26183043–26183050): E1, DLI-best and HNSW on llama and agnews; DLI-best and HNSW on
  DreaMS. Every completed run passes:
  - every gate, with the G1 known answer 1.0 at the exhaustive budget;
  - the stored-vector oracle, bit-identical.

  llama HNSW was still running at the time of writing.
- **The 8 December metric gate is therefore met** for Euclidean and inner product.

## Post-submission checks (2026-12-01; no A9 result read)
### S-LMI/4 rebuild schedule
- **What was read:** only the `static_rebuild` flag and the segment layout in each run's `batches.jsonl`.
- **The flag is correct in every run:** true at batches 0, 4, …, 20 and only then.
- **On agnews, arxiv, DreaMS, imagenet and landmark:**
  - every rebuild replaces the learned segments and leaves no plain tail;
  - the plain tail grows between rebuilds as specified.
- **On llama-128-ip and coco-nomic-768:** Qdrant's `indexing_threshold` leaves the static arms partly unindexed,
  and never indexed on llama W2. The reporting rule is A9.6b.

### Cosine k-means bit identity (answers the independent review's "Low" finding)
- **Pre-change versus post-change:** the k-means at the parent of the metric change (`344a72c21`) and at
  `4d2f5d408` were run on the same inputs, both through `cluster_with_centers_qdrant`.
- **The test:** `cosine_bitcmp_test.rs.txt`, appended to `spherical_kmeans.rs` in each tree. It runs
  `cargo test --release -p segment --lib --features testing,lmi-training a9_bitcmp`. Each case writes its labels
  and the exact f64 bits of every centre.
- **The cases:**
  - normalised rows with exact-zero rows (every 997th) and duplicate rows;
  - n / d / buckets of 5,000 / 64 / 50, 20,000 / 128 / 200, 3,000 / 768 / 30 and 8,000 / 32 / 500;
  - 1 and 4 threads each.
- **Result:** the two outputs are **byte-identical**: 1,662,038 bytes, sha256 `cb4b584c…07b9`. The cosine
  teacher is therefore unchanged by the metric extension.
