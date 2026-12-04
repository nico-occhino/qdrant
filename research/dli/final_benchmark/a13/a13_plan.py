"""A13 (PREREGISTRATION.md §A13, frozen 2026-12-04): the 100M W1 plan and its gold.

    a13_plan.py convert --h5 FILE --out CORPUS.f16 [--key KEY]          HDF5 matrix -> flat little-endian Float16 rows
    a13_plan.py plan --corpus CORPUS.f16 --queries-h5 Q.h5 --out DIR [--rows N] [--batches 20] [--eval 0,5,10,15,20]
                     [--test 1000] [--val 1000] [--panel-seed 20261213] [--chunk 65536]
    a13_plan.py check-official --plan DIR --gold-h5 GOLD.h5                 batch-20 gold against the official gold

W1-100M (A13.2): batch 0 inserts the first n/10 rows, then `--batches` batches of (n - n/10)/batches rows each, in
corpus order, insert-only. Point id = corpus row + 1. Queries: `--test` + `--val` rows drawn without replacement
(`--panel-seed`) from the official public query file, test first. Gold only at the evaluated batches (`--eval`).

The gold is fb_plan.py's, unchanged in definition, computed in one streaming pass over the corpus:
* source gold (`gold.u64`): float64 cosine, Float16 rows against float32 queries, ties by smaller id;
* stored gold G1 (`sgold.u64`, `s30.f64`, `tie.u64`, `tie_off.u64`): rows as Qdrant stores them (`stored_rows`),
  float64 dot with the preprocessed query, tie set = live ids with score >= s30 - eps.
Insert-only prefixes make streaming exact: a query's K-th best score can only rise as rows arrive, so a candidate
pruned below (K-th best - eps) at one prefix can never re-enter a later prefix's top-K or tie set. The tests check
the streamed gold against fb_plan's direct computation at every prefix.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("fbplan", HERE.parent / "fb_plan.py")
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)
P = F.P
DIM, K, EPS = F.DIM, F.K, F.EPS


def find_matrix(h5, key=None, rows=None):
    """The 2-D float dataset of width DIM (or `key`); with `rows`, the one with that many rows."""
    if key:
        return h5[key]
    found = []
    h5.visititems(lambda name, obj: found.append(name)
                  if hasattr(obj, "shape") and len(obj.shape) == 2 and DIM in obj.shape and obj.dtype.kind == "f"
                  else None)
    if rows is not None:
        found = [n for n in found if rows in h5[n].shape]
    assert len(found) == 1, f"cannot choose the vector matrix among {found}; pass --key"
    return h5[found[0]]


def rows_of(ds, lo, hi):
    """Rows lo..hi of a (rows, DIM) or column-major (DIM, rows) dataset, as (hi - lo, DIM)."""
    if ds.shape[1] == DIM:
        return np.asarray(ds[lo:hi])
    return np.asarray(ds[:, lo:hi]).T


def convert(h5_path, out, key=None, chunk=1_000_000):
    import h5py
    with h5py.File(h5_path, "r") as h5:
        ds = find_matrix(h5, key)
        n = ds.shape[0] if ds.shape[1] == DIM else ds.shape[1]
        digest = hashlib.sha256()
        with open(out, "wb") as f:
            for lo in range(0, n, chunk):
                block = np.ascontiguousarray(rows_of(ds, lo, min(n, lo + chunk)), dtype="<f2")
                b = block.tobytes()
                digest.update(b)
                f.write(b)
        info = {"h5": str(h5_path), "dataset": ds.name, "shape": list(ds.shape), "dtype": str(ds.dtype), "rows": n,
                "out": str(out), "out_sha256": digest.hexdigest()}
    print(json.dumps(info))
    return info


class StreamTop:
    """Per-query running top-K with a tie margin over rows arriving in increasing row order.

    `score(rows_f16)` gives (nq, m) float64 scores of a chunk; `margin` is 0 for the source gold (exact top-K, ties
    by smaller row) and EPS for G1. The pruning rule is fb_plan.stored_top_ties' (keep >= K-th best - margin)."""

    def __init__(self, score, nq, margin):
        self.score, self.margin = score, margin
        self.best_s = [np.empty(0) for _ in range(nq)]
        self.best_r = [np.empty(0, dtype=np.int64) for _ in range(nq)]
        self.thr = np.full(nq, -np.inf)

    def add(self, rows, block):
        s = self.score(block)
        nq = s.shape[0]
        kth = -np.partition(-s, K - 1, axis=1)[:, K - 1] if s.shape[1] >= K else np.full(nq, -np.inf)
        bound = np.maximum(self.thr, kth) - self.margin
        qi, cj = np.nonzero(s >= bound[:, None])
        cuts = np.searchsorted(qi, np.arange(nq + 1))
        for i in range(nq):
            sl = slice(cuts[i], cuts[i + 1])
            if sl.start == sl.stop:
                continue
            cs = np.concatenate([self.best_s[i], s[i, cj[sl]]])
            cr = np.concatenate([self.best_r[i], rows[cj[sl]]])
            if len(cs) >= K:
                t = -np.partition(-cs, K - 1)[K - 1]
                self.thr[i] = t
                keep = cs >= t - self.margin
                cs, cr = cs[keep], cr[keep]
            self.best_s[i], self.best_r[i] = cs, cr

    def snapshot(self):
        """(top rows (nq, K), K-th scores, tie rows concatenated, CSR offsets) for the rows added so far."""
        top, kth, ties, offs = [], np.empty(len(self.best_s)), [], [0]
        for i, (bs, br) in enumerate(zip(self.best_s, self.best_r)):
            order = np.lexsort((br, -bs))
            cs, cr = bs[order], br[order]
            assert len(cs) >= K, "fewer rows than K"
            top.append(cr[:K])
            kth[i] = cs[K - 1]
            t = cr[cs >= cs[K - 1] - self.margin]
            ties.append(t)
            offs.append(offs[-1] + len(t))
        return np.stack(top), kth, np.concatenate(ties), np.asarray(offs, dtype=np.int64)


def load_queries(path, key=None):
    if str(path).endswith(".f32"):
        return np.fromfile(path, dtype="<f4").reshape(-1, DIM)
    import h5py
    with h5py.File(path, "r") as h5:
        ds = find_matrix(h5, key)
        n = ds.shape[0] if ds.shape[1] == DIM else ds.shape[1]
        return rows_of(ds, 0, n).astype(np.float32)


def plan(corpus_path, queries, out, rows=None, batches=20, evaluated=(0, 5, 10, 15, 20), tq=1000, vq=1000,
         panel_seed=20261213, chunk=65_536, log=print):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    mm = np.memmap(corpus_path, dtype="<f2", mode="r")
    total = mm.size // DIM
    assert mm.size == total * DIM
    n = rows or total
    assert 0 < n <= total
    corpus = mm.reshape(total, DIM)
    initial = n // 10
    per = (n - initial) // batches
    assert initial + per * batches == n, "rows must split exactly into 10% + batches"
    bounds = [initial + per * b for b in range(batches + 1)]           # prefix size after batch b
    pick = np.random.default_rng(panel_seed).choice(len(queries), tq + vq, replace=False)
    panels = {"test": queries[pick[:tq]], "val": queries[pick[tq:]]}
    qpaths = {}
    for name, q in panels.items():
        qpaths[name] = out / f"{name}.queries.f32"
        np.asarray(q, dtype="<f4").tofile(qpaths[name])
    (pick.astype("<u8")).tofile(out / "query_indices.u64")
    allq = np.concatenate([panels["test"], panels["val"]])
    src_q = P.normalized(allq)
    sto_q = F.stored_queries(allq)
    source = StreamTop(lambda b: src_q @ P.normalized(b).T, len(allq), 0.0)
    stored = StreamTop(lambda b: sto_q @ F.stored_rows(b).astype(np.float64).T, len(allq), EPS)
    meta_batches = []
    done = 0
    for b in range(batches + 1):
        d = out / f"batch_{b:02d}"
        d.mkdir()
        lo, hi = (0 if b == 0 else bounds[b - 1]), bounds[b]
        np.arange(lo + 1, hi + 1, dtype=np.int64).astype("<u4").tofile(d / "insert.u32")
        np.array([], dtype="<u4").tofile(d / "delete.u32")
        sets = {}
        if b in evaluated:
            while done < hi:
                top = min(hi, done + chunk)
                rows = np.arange(done, top, dtype=np.int64)
                block = np.asarray(corpus[done:top])
                source.add(rows, block)
                stored.add(rows, block)
                done = top
            src_top = source.snapshot()[0]
            stop, s30, tie, off = stored.snapshot()
            for j, (name, sl) in enumerate((("test", slice(0, tq)), ("val", slice(tq, tq + vq)))):
                nq = sl.stop - sl.start
                np.asarray(src_top[sl] + 1).astype("<u8").tofile(d / f"{name}.gold.u64")
                np.asarray(stop[sl] + 1).astype("<u8").tofile(d / f"{name}.sgold.u64")
                np.asarray(s30[sl]).astype("<f8").tofile(d / f"{name}.s30.f64")
                o = off[sl.start: sl.stop + 1]
                np.asarray(tie[o[0]: o[-1]] + 1).astype("<u8").tofile(d / f"{name}.tie.u64")
                np.asarray(o - o[0]).astype("<u8").tofile(d / f"{name}.tie_off.u64")
                sets[name] = {"queries": f"{name}.queries.f32", "gold": f"batch_{b:02d}/{name}.gold.u64", "n": nq,
                              "stored_gold": f"batch_{b:02d}/{name}.sgold.u64", "s30": f"batch_{b:02d}/{name}.s30.f64",
                              "tie": f"batch_{b:02d}/{name}.tie.u64", "tie_offsets": f"batch_{b:02d}/{name}.tie_off.u64",
                              "tie_max": int(np.diff(o).max())}
        count, digest = P.live_digest(np.arange(1, hi + 1, dtype=np.int64))
        meta_batches.append({"index": b, "inserts": hi - lo, "deletes": 0, "live_count": count, "live_sha256": digest,
                             "sets": sets})
        log(json.dumps({"batch": b, "live": count, "evaluated": b in evaluated}), flush=True)
    manifest = {"scenario": "insert_only_100m", "rows": n, "batches": meta_batches, "evaluated": list(evaluated),
                "corpus": str(corpus_path), "planner": "final_benchmark/a13/a13_plan.py",
                "panels": {"kind": "official public queries", "panel_seed": panel_seed, "sizes": {"test": tq, "val": vq}},
                "gold_rule": "float64 cosine, Float16 rows vs float32 queries, ties by smaller id, top-30 over live set",
                "stored_gold_rule": ("G1 as fb_plan.py: rows stored as Qdrant Cosine (f32-normalised, cast to f16), float64 dot "
                                     f"with the f32-normalised query; tie set = live ids with score >= s30 - eps, eps = {EPS!r}"),
                "epsilon": EPS,
                "files": {str(f.relative_to(out)): P.sha256_file(f) for f in sorted(out.rglob("*")) if f.is_file()}}
    (out / "plan.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def check_official(plan_dir, gold_h5, key="knns"):
    """Descriptive: overlap of our last evaluated batch's G1 top-30 with the official gold (dot product on the raw
    vectors) for the test and val queries. The two gold rules differ (cosine of stored rows vs raw dot product), so
    this is a sanity check of indexing and identifiers, not an equality gate."""
    import h5py
    plan_dir = Path(plan_dir)
    m = json.loads((plan_dir / "plan.json").read_text())
    last = max(b["index"] for b in m["batches"] if b["sets"])
    pick = np.fromfile(plan_dir / "query_indices.u64", dtype="<u8").astype(np.int64)
    with h5py.File(gold_h5, "r") as h5:
        knn = np.asarray(h5[key])
    knn = knn if knn.shape[0] > knn.shape[1] else knn.T          # (queries, k)
    out = {}
    for name, sl in (("test", slice(0, m["panels"]["sizes"]["test"])), ("val", slice(m["panels"]["sizes"]["test"], None))):
        ours = np.fromfile(plan_dir / f"batch_{last:02d}/{name}.sgold.u64", dtype="<u8").reshape(-1, K)
        theirs = knn[pick[sl], :K]                                  # official ids are 1-based, like ours
        overlap = [len(set(a.tolist()) & set(b.tolist())) / K for a, b in zip(ours, theirs)]
        out[name] = {"batch": last, "mean_overlap_at_30": float(np.mean(overlap)), "min": float(np.min(overlap))}
    print(json.dumps(out))
    return out


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert")
    c.add_argument("--h5", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--key")
    q = sub.add_parser("plan")
    q.add_argument("--corpus", required=True)
    q.add_argument("--queries-h5", required=True)
    q.add_argument("--queries-key")
    q.add_argument("--out", required=True)
    q.add_argument("--rows", type=int)
    q.add_argument("--batches", type=int, default=20)
    q.add_argument("--eval", default="0,5,10,15,20")
    q.add_argument("--test", type=int, default=1000)
    q.add_argument("--val", type=int, default=1000)
    q.add_argument("--panel-seed", type=int, default=20261213)
    q.add_argument("--chunk", type=int, default=65_536)
    o = sub.add_parser("check-official")
    o.add_argument("--plan", required=True)
    o.add_argument("--gold-h5", required=True)
    a = p.parse_args()
    if a.cmd == "convert":
        convert(a.h5, a.out, a.key)
    elif a.cmd == "plan":
        plan(a.corpus, load_queries(a.queries_h5, a.queries_key), a.out, a.rows, a.batches,
             tuple(int(x) for x in a.eval.split(",")), a.test, a.val, a.panel_seed, a.chunk)
    else:
        check_official(a.plan, a.gold_h5)


if __name__ == "__main__":
    main()
