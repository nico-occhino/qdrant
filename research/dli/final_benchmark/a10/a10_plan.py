"""A10.1 plan extension: payload fields and filtered query sets on top of a final-benchmark plan.

    a10_plan.py --base PLAN_DIR --corpus F16 --out DIR [--base-set test|val]

PREREGISTRATION.md A10.1 (and A10.6, the correlated family). The base plan (fb_plan.py output, e.g. the primary
W1/W2 plan of seed 20261201) is verified file by file and copied unchanged; this adds:

* **Payload fields** (one little-endian u16 per corpus row, row = point id - 1):
  - `payload_r.u16`: r = splitmix64(point id) mod 10,000, independent of the vector (the `ind` family);
  - `payload_rc.u16`: rc = rank of the row's cluster. Spherical k-means, k = 100, seed 20261211, fitted on the
    batch-0 rows; every row goes to its nearest centre; the ranks are a random order of the clusters (same seed).
* **Filtered sets per batch**, each on the `--base-set` queries (`test` for the A10 runs; `val`, never the test
  panel, for the smoke run, A10.7):
  - `<base>_ind_<s>`: filter r < 10,000·s for s in {1, 0.3, 0.1, 0.03, 0.01, 0.003};
  - `<base>_cor_<s>` (insert-only plans only): filter rc < c, with c the smallest rank count whose clusters hold at
    least s of the corpus rows, for s in {0.1, 0.01}.
  Gold is G1 (fb_plan.stored_top_ties) over the live rows that match. With m live matches, k_eff = min(30, m): the
  stored gold is padded to 30 with id 0 (never a point id), and the tie set holds every live match within eps of the
  rank-k_eff score. The set entry records the filter, the family, the selectivity and m.
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import fb_plan as F  # noqa: E402

K = F.K
R_RANGE = 10_000
IND_GRID = (1, 0.3, 0.1, 0.03, 0.01, 0.003)
COR_GRID = (0.1, 0.01)
KMEANS_K = 100
KMEANS_SEED = 20261211


def splitmix64(x):
    """SplitMix64 output for state x (vectorised, uint64 wrap-around)."""
    z = np.asarray(x, dtype=np.uint64)
    with np.errstate(over="ignore"):
        z = z + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def payload_r(n):
    return (splitmix64(np.arange(1, n + 1, dtype=np.uint64)) % np.uint64(R_RANGE)).astype("<u2")


def payload_rc(corpus, fit_rows, k=KMEANS_K, seed=KMEANS_SEED, chunk=65_536):
    """Cluster rank per row, and the per-rank cluster sizes over all rows."""
    rng = np.random.default_rng(seed)
    _, centers = F.P.spherical_kmeans(np.asarray(corpus[np.sort(fit_rows)], dtype=np.float32), k, 25, rng)
    labels = np.empty(len(corpus), dtype=np.int64)
    for lo in range(0, len(corpus), chunk):
        x = F.P.normalized(corpus[lo: lo + chunk])
        labels[lo: lo + chunk] = np.argmax(x @ centers.T, axis=1)
    order = rng.permutation(k)
    rank = np.empty(k, dtype=np.int64)
    rank[order] = np.arange(k)
    rc = rank[labels]
    return rc.astype("<u2"), np.bincount(rc, minlength=k)


def correlated_threshold(sizes, s):
    """Smallest c such that clusters of rank < c hold at least s of all rows; returns (c, fraction)."""
    cum = np.cumsum(sizes)
    c = int(np.searchsorted(cum, s * cum[-1], side="left")) + 1
    return c, float(cum[c - 1] / cum[-1])


def filtered_gold(stored_all, live_rows, match, queries, eps=F.EPS):
    """G1 over the live rows that match: (ids padded with 0 to K, score at k_eff, tie ids, tie offsets, m)."""
    rows = np.asarray(live_rows, dtype=np.int64)
    rows = rows[match[rows]]
    m, nq = len(rows), len(queries)
    if m >= K:
        top, s30, tie, off = F.stored_top_ties(stored_all, rows, queries, eps=eps, prestored=True)
        return top + 1, s30, tie + 1, off, m
    top = np.zeros((nq, K), dtype=np.int64)
    s30 = np.full(nq, np.nan)
    ties, off = [], [0]
    if m:
        s = F.stored_queries(queries) @ stored_all[rows].astype(np.float64).T
        for i in range(nq):
            o = np.lexsort((rows, -s[i]))
            top[i, :m] = rows[o] + 1
            s30[i] = s[i, o[m - 1]]
            t = rows[o][s[i, o] >= s30[i] - eps] + 1
            ties.append(t)
            off.append(off[-1] + len(t))
    else:
        off = [0] * (nq + 1)
    tie = np.concatenate(ties) if ties else np.empty(0, dtype=np.int64)
    return top, s30, tie, np.asarray(off, dtype=np.int64), m


def verify_plan(plan_dir):
    plan = json.loads((plan_dir / "plan.json").read_text())
    bad = [f for f, h in plan["files"].items() if F.P.sha256_file(plan_dir / f) != h]
    assert not bad, f"base plan files differ from plan.json: {bad[:5]}"
    return plan


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base-set", default="test")
    a = p.parse_args(argv)
    base = verify_plan(a.base)
    base_sha = F.P.sha256_file(a.base / "plan.json")
    shutil.copytree(a.base, a.out)
    # Published base plans are read-only (files and directories); the copy must be writable.
    a.out.chmod(0o755)
    for f in a.out.rglob("*"):
        f.chmod(0o755 if f.is_dir() else 0o644)
    n = base["rows"]
    mm = np.memmap(a.corpus, dtype="<f2", mode="r")
    assert mm.size % F.DIM == 0 and mm.size // F.DIM >= n
    corpus = mm.reshape(-1, F.DIM)[:n]
    stored_all = np.empty((n, F.DIM), dtype=np.float16)
    for lo in range(0, n, 65_536):
        stored_all[lo: lo + 65_536] = F.stored_rows(corpus[lo: lo + 65_536])

    r = payload_r(n)
    r.tofile(a.out / "payload_r.u16")
    fit = np.fromfile(a.base / "batch_00" / "insert.u32", "<u4").astype(np.int64) - 1
    rc, sizes = payload_rc(corpus, fit)
    rc.tofile(a.out / "payload_rc.u16")
    correlated = base["scenario"] == "insert_only"
    cor = {s: correlated_threshold(sizes, s) for s in COR_GRID} if correlated else {}

    entry0 = base["batches"][0]["sets"][a.base_set]
    queries_path = entry0["queries"]
    queries = np.fromfile(a.out / queries_path, "<f4").reshape(-1, F.DIM)
    filters = [(f"{a.base_set}_ind_{s:g}", "ind", s, {"key": "r", "lt": int(round(R_RANGE * s))}, r) for s in IND_GRID]
    filters += [(f"{a.base_set}_cor_{s:g}", "cor", s, {"key": "rc", "lt": cor[s][0]}, rc) for s in cor]
    live = np.zeros(n, dtype=bool)
    batches = []
    for meta in base["batches"]:
        b = meta["index"]
        d = a.out / f"batch_{b:02d}"
        live[np.fromfile(d / "insert.u32", "<u4").astype(np.int64) - 1] = True
        live[np.fromfile(d / "delete.u32", "<u4").astype(np.int64) - 1] = False
        live_rows = np.flatnonzero(live)
        assert F.P.live_digest(live_rows + 1) == (meta["live_count"], meta["live_sha256"]), f"batch {b} live set"
        sets = dict(meta["sets"])
        for name, family, s, flt, values in filters:
            match = values < flt["lt"]
            top, s30, tie, off, m = filtered_gold(stored_all, live_rows, match, queries)
            stem = f"batch_{b:02d}/{name}"
            top.astype("<u8").tofile(a.out / f"{stem}.sgold.u64")
            s30.astype("<f8").tofile(a.out / f"{stem}.s30.f64")
            tie.astype("<u8").tofile(a.out / f"{stem}.tie.u64")
            off.astype("<u8").tofile(a.out / f"{stem}.tie_off.u64")
            sets[name] = {"queries": queries_path, "gold": f"{stem}.sgold.u64", "stored_gold": f"{stem}.sgold.u64",
                          "s30": f"{stem}.s30.f64", "tie": f"{stem}.tie.u64", "tie_offsets": f"{stem}.tie_off.u64",
                          "n": int(len(queries)), "tie_max": int(np.diff(off).max()) if len(off) > 1 else 0,
                          "filter": flt, "family": family, "selectivity": s, "live_matches": int(m),
                          "k_eff": int(min(K, m))}
        batches.append({**meta, "sets": sets})
        print(json.dumps({"batch": b, "live": int(len(live_rows)),
                          "matches": {f[0]: int(sets[f[0]]["live_matches"]) for f in filters}}), flush=True)

    plan = dict(base)
    plan["batches"] = batches
    plan["payload_fields"] = [{"key": "r", "file": "payload_r.u16", "sha256": F.P.sha256_file(a.out / "payload_r.u16")},
                              {"key": "rc", "file": "payload_rc.u16", "sha256": F.P.sha256_file(a.out / "payload_rc.u16")}]
    plan["a10"] = {
        "planner": "final_benchmark/a10/a10_plan.py", "base_plan_sha256": base_sha, "base_set": a.base_set,
        "ind_rule": f"r = splitmix64(point id) mod {R_RANGE}; filter r < {R_RANGE}*s", "ind_grid": list(IND_GRID),
        "cor_rule": (f"rc = rank of the nearest of {KMEANS_K} spherical k-means centres (seed {KMEANS_SEED}, fitted on "
                     "batch-0 rows), ranks a random order of the clusters (same seed); filter rc < c"),
        "cor_thresholds": {f"{s:g}": {"lt": c, "corpus_fraction": frac} for s, (c, frac) in cor.items()},
        "cluster_sizes_by_rank": sizes.tolist(),
        "gold_rule": "G1 over the live rows that match; k_eff = min(30, m); stored gold padded to 30 with id 0",
    }
    plan.pop("files")
    plan["files"] = {str(f.relative_to(a.out)): F.P.sha256_file(f) for f in sorted(a.out.rglob("*"))
                     if f.is_file() and f.name != "plan.json"}
    (a.out / "plan.json").write_text(json.dumps(plan, indent=1))


if __name__ == "__main__":
    main()
