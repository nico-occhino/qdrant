"""A9.7 step 1: convert one A9 dataset to the benchmark's input format (PREREGISTRATION.md A9.2–A9.3).

    a9_prepare.py --source FILE --name NAME --metric cosine|euclid|dot --out DIR
                  [--subset-rows 1000000] [--holdout 1000]

Inputs: a VIBE HDF5 file (`train`, `test`, `neighbors`) or a NumPy `.npy` matrix (DreaMS: no query set, so
`--holdout` rows are held out as queries).

Outputs in DIR (refuses to overwrite):
* `corpus.f16`  n × d little-endian Float16, rows in source order (or ascending subset order);
* `queries.f32` the test panel, m × d little-endian Float32;
* `vibe_neighbors.u64` (only when the whole VIBE train set is the corpus): VIBE's published top-k as point ids
  (source row + 1), m × k;
* `meta.json`   name, metric, n, d, query count, seeds, source SHA-256, and the SHA-256 of every output.

Rules (frozen in A9):
* corpora above 1,000,000 rows: a uniform random 1,000,000-row subset, seed 20261208, kept in ascending source
  order. The point id of corpus row r is r + 1;
* test panel: 1,000 queries drawn without replacement with seed 20261207 from the dataset's query set (all of them,
  permuted, when it has 1,000 or fewer); for a `.npy` source, 1,000 rows held out with the same seed and never part
  of the corpus;
* Float32 → Float16 by round-to-nearest-even (numpy astype), with no normalisation.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SUBSET_SEED = 20261208
QUERY_SEED = 20261207
SUBSET_ROWS = 1_000_000
TEST_QUERIES = 1_000


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def subset_rows(n, limit=SUBSET_ROWS, seed=SUBSET_SEED):
    """Ascending source rows kept in the corpus: all of them, or a seeded uniform subset of `limit`."""
    if n <= limit:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, limit, replace=False))


def query_pick(m, want=TEST_QUERIES, seed=QUERY_SEED):
    """Indices of the test panel within a query set of size m: `want` drawn without replacement (a permutation
    of all of them when m <= want)."""
    return np.random.default_rng(seed).choice(m, min(m, want), replace=False)


def write_f16(path, x, chunk=65_536):
    with open(path, "wb") as f:
        for lo in range(0, len(x), chunk):
            np.asarray(x[lo: lo + chunk], dtype=np.float32).astype("<f2").tofile(f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--metric", choices=["cosine", "euclid", "dot"], required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--subset-rows", type=int, default=SUBSET_ROWS)
    p.add_argument("--holdout", type=int, default=TEST_QUERIES)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    meta = {"name": a.name, "metric": a.metric, "source": a.source.name, "source_sha256": sha256_file(a.source),
            "subset_seed": SUBSET_SEED, "query_seed": QUERY_SEED}
    if a.source.suffix == ".npy":
        full = np.load(a.source, mmap_mode="r")
        n_all, d = full.shape
        held = np.sort(np.random.default_rng(QUERY_SEED).choice(n_all, a.holdout, replace=False))
        rest = np.setdiff1d(np.arange(n_all), held)
        keep = rest[subset_rows(len(rest), a.subset_rows)]
        queries = np.asarray(full[held], dtype=np.float32)
        meta.update({"query_source": f"{a.holdout} held-out rows (seed {QUERY_SEED})",
                     "held_out_source_rows_sha256": hashlib.sha256(held.astype("<u8").tobytes()).hexdigest()})
        neighbors = None
    else:
        import h5py
        f = h5py.File(a.source, "r")
        meta["hdf5_attrs"] = {k: (v.decode() if isinstance(v, bytes) else (v.item() if hasattr(v, "item") else v))
                              for k, v in f.attrs.items()}
        full = f["train"]
        n_all, d = full.shape
        keep = subset_rows(n_all, a.subset_rows)
        pick = query_pick(f["test"].shape[0])
        queries = np.asarray(f["test"][...], dtype=np.float32)[pick]
        meta["query_source"] = f"VIBE test set ({f['test'].shape[0]}), {len(pick)} drawn (seed {QUERY_SEED})"
        neighbors = None
        if len(keep) == n_all and "neighbors" in f:
            nb = np.asarray(f["neighbors"][...], dtype=np.int64)[pick]
            neighbors = (nb + 1).astype("<u8")
            meta["vibe_neighbors_k"] = int(nb.shape[1])
    assert d % 32 == 0, "A9.2: dimension must be divisible by 32"
    write_f16(a.out / "corpus.f16", full if len(keep) == n_all else _Rows(full, keep))
    queries.astype("<f4").tofile(a.out / "queries.f32")
    if neighbors is not None:
        neighbors.tofile(a.out / "vibe_neighbors.u64")
    meta.update({"n_source": int(n_all), "n": int(len(keep)), "d": int(d), "queries": int(len(queries)),
                 "subset": len(keep) != n_all,
                 "subset_rows_sha256": hashlib.sha256(np.asarray(keep, dtype="<u8").tobytes()).hexdigest()})
    meta["files"] = {f.name: sha256_file(f) for f in sorted(a.out.iterdir()) if f.name != "meta.json"}
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


class _Rows:
    """Ascending row subset of an array-like, sliced in chunks (h5py and memmap both accept sorted index lists)."""

    def __init__(self, base, rows):
        self.base, self.rows = base, rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, sl):
        return np.asarray(self.base[self.rows[sl]])


if __name__ == "__main__":
    main()
