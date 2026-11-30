# A9 engineering log (PREREGISTRATION.md A9.7)

This file records the A9 engineering as it happens. **No step reads A9 test results.** The A9 freeze is
`fba31b729`, and the dataset draw `cc62b6872` drew `arxiv-nomic-768`, `landmark-nomic-768` and `coco-nomic-768`
(OOD).

## Status
| Step (A9.7) | What | Status |
|---|---|---|
| 1 | HDF5 / NPY → Float16 converter (`a9_prepare.py`) | **done, tested** (2026-11-30) |
| 2 | Remove the 768-d constants (planner, harness, job script, CLI Stage B) | planner **done** (`a9_plan.py`); harness, job script and CLI pending |
| 3 | G1 known-answer tests at d = 384, 512, 640, 768 (and 64 end to end) | **done for the planner model** (`test_a9_plan.py`) |
| 4 | Smoke run on a 100K DreaMS prefix (E1, W1, 3 batches, no test panel) | pending (needs step 2) |
| 5 | Metric extension (Euclidean, inner product), gate by 8 December | planner gold **done**; Qdrant LMI/DLI build pending |
| 6 | S-LMI/4 (rebuild after batches 0, 4, 8, 12, 16, 20) | pending |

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
