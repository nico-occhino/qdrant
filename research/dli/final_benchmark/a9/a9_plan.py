"""A9 workload planner (PREREGISTRATION.md A9.3–A9.4): any dimension divisible by 32, and three metrics.

    a9_plan.py --data DIR --scenario insert_only|constant_r --seed 20261206 --out DIR

DIR is an `a9_prepare.py` output (corpus.f16, queries.f32, meta.json). The batch streams are the primary's
(`fb_plan.uniform_batches`: 10% initial, then 20 batches), over the dataset's n rows. There is one panel, `test`
(the prepared queries), and no validation panel: nothing is selected in A9.

Gold is G1, the stored-representation gold with a tie set, per metric:
* cosine: rows preprocessed as Qdrant's AVX Cosine path does and cast to f16 (`fb_plan.stored_rows`), queries
  preprocessed the same way; score = dot product; ε = d · 2⁻²⁴;
* euclid, dot: Qdrant stores these vectors without preprocessing, so the stored row is the Float16 row itself and
  the query is the Float32 query; score = −‖q − x‖² (euclid) or q · x (dot), in Float64. ε bounds the f32
  accumulation error of Qdrant's scoring, per query: d · 2⁻²⁴ · ‖q‖ · M for dot and d · 2⁻²⁴ · (‖q‖ + M)² for
  euclid, with M the largest stored row norm of the corpus.
Per (batch, query): the top-30 ids, the rank-30 score s30 and the tie set {live id : score ≥ s30 − ε}, ties
ordered by (−score, id). The plan's `gold` is the G1 top-30 (A9 reports G1 only; there is no source gold).

The VIBE known-answer gate (A9.3): when the corpus is the whole VIBE train set (`vibe_neighbors.u64` present), the
last insert-only batch's G1 top-30 is compared with VIBE's top-30; the mean overlap is recorded in plan.json
(`vibe_check`), and the job script requires ≥ 0.99. The overlap of an exact Float32 top-30 on the raw rows is
recorded beside it, as a diagnostic that separates Float16 rounding from an id error.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("fb_plan", HERE.parent / "fb_plan.py")
FB = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(FB)
P = FB.P
K = 30
U = 2.0 ** -24


def stored(corpus_f16, queries, metric):
    """(stored rows as f64-ready f16, stored queries in f64) for one metric."""
    if metric == "cosine":
        return FB.stored_rows(corpus_f16), FB.stored_queries(queries)
    return np.asarray(corpus_f16, dtype=np.float16), np.asarray(queries, dtype=np.float32).astype(np.float64)


def scores(q, rows, metric):
    x = rows.astype(np.float64)
    if metric == "euclid":
        return 2.0 * (q @ x.T) - (x * x).sum(1)[None, :] - (q * q).sum(1)[:, None]
    return q @ x.T


def epsilons(q, max_norm, d, metric):
    qn = np.linalg.norm(q, axis=1)
    if metric == "cosine":
        return np.full(len(q), d * U)
    if metric == "dot":
        return d * U * qn * max_norm
    return d * U * (qn + max_norm) ** 2


def max_stored_norm(corpus, metric, chunk=65_536):
    m = 0.0
    for lo in range(0, len(corpus), chunk):
        rows, _ = stored(corpus[lo: lo + chunk], np.ones((1, corpus.shape[1]), np.float32), metric)
        m = max(m, float(np.sqrt((rows.astype(np.float64) ** 2).sum(1)).max()))
    return m


def top_ties(corpus, live_rows, queries, metric, max_norm, chunk=65_536):
    """G1 top-K, s30 and tie set per query over `live_rows` (0-based rows; returned ids are rows). The running
    per-query bound max(current K-th best, chunk K-th best) − ε never exceeds the final s30 − ε, so pruning below
    it loses no tie-set member (as `fb_plan.stored_top_ties`, with a per-query ε)."""
    d = corpus.shape[1]
    _, q = stored(corpus[:1], queries, metric)
    eps = epsilons(q, max_norm, d, metric)
    nq = len(q)
    live_rows = np.sort(np.asarray(live_rows, dtype=np.int64))
    best_s = [np.empty(0) for _ in range(nq)]
    best_r = [np.empty(0, dtype=np.int64) for _ in range(nq)]
    thr = np.full(nq, -np.inf)
    for lo in range(0, len(live_rows), chunk):
        rows = live_rows[lo: lo + chunk]
        x, _ = stored(corpus[rows], queries[:1], metric)
        s = scores(q, x, metric)
        kth = -np.partition(-s, K - 1, axis=1)[:, K - 1] if s.shape[1] >= K else np.full(nq, -np.inf)
        bound = np.maximum(thr, kth) - eps
        qi, cj = np.nonzero(s >= bound[:, None])
        cuts = np.searchsorted(qi, np.arange(nq + 1))
        for i in range(nq):
            sl = slice(cuts[i], cuts[i + 1])
            if sl.start == sl.stop:
                continue
            cs = np.concatenate([best_s[i], s[i, cj[sl]]])
            cr = np.concatenate([best_r[i], rows[cj[sl]]])
            if len(cs) >= K:
                t = -np.partition(-cs, K - 1)[K - 1]
                thr[i] = t
                keep = cs >= t - eps[i]
                cs, cr = cs[keep], cr[keep]
            best_s[i], best_r[i] = cs, cr
    top, s30, ties, offs = [], np.empty(nq), [], [0]
    for i in range(nq):
        order = np.lexsort((best_r[i], -best_s[i]))
        cs, cr = best_s[i][order], best_r[i][order]
        assert len(cs) >= K, "fewer live rows than K"
        top.append(cr[:K])
        s30[i] = cs[K - 1]
        t = cr[cs >= cs[K - 1] - eps[i]]
        ties.append(t)
        offs.append(offs[-1] + len(t))
    return np.stack(top), s30, np.concatenate(ties), np.asarray(offs, dtype=np.int64), eps


def raw_f32_top(corpus_f32_rows, queries, metric, live_rows, chunk=65_536):
    """Diagnostic: exact top-K on the raw rows in Float64 (no storage model), ids as rows."""
    q = np.asarray(queries, dtype=np.float64)
    if metric == "cosine":
        q = q / np.linalg.norm(q, axis=1, keepdims=True)
    best = None
    for lo in range(0, len(live_rows), chunk):
        rows = live_rows[lo: lo + chunk]
        x = np.asarray(corpus_f32_rows[rows], dtype=np.float64)
        if metric == "cosine":
            x = x / np.linalg.norm(x, axis=1, keepdims=True)
        s = scores(q, x, "euclid" if metric == "euclid" else "dot")
        cand = np.concatenate([best[0], s], axis=1) if best is not None else s
        ids = np.concatenate([best[1], np.broadcast_to(rows, s.shape)], axis=1) if best is not None else np.broadcast_to(rows, s.shape)
        part = np.argpartition(-cand, K - 1, axis=1)[:, :K]
        best = (np.take_along_axis(cand, part, 1), np.take_along_axis(ids, part, 1))
    return best[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--scenario", choices=["insert_only", "constant_r"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batches", type=int, default=P.BATCHES)
    p.add_argument("--max-batches", type=int, help="smoke runs only: stop after this many batches")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    meta = json.loads((a.data / "meta.json").read_text())
    n, d, metric = meta["n"], meta["d"], meta["metric"]
    assert d % 32 == 0
    corpus = np.memmap(a.data / "corpus.f16", dtype="<f2", mode="r").reshape(n, d)
    queries = np.fromfile(a.data / "queries.f32", dtype="<f4").reshape(-1, d)
    qpath = a.out / "test.queries.f32"
    queries.astype("<f4").tofile(qpath)
    max_norm = max_stored_norm(corpus, metric)
    plan_batches, bmeta = FB.uniform_batches(n, a.batches, a.seed, a.scenario)
    if a.max_batches:
        plan_batches = plan_batches[: a.max_batches]
    live = np.zeros(n, dtype=bool)
    batches, vibe_check = [], None
    for b, (ins, dels) in enumerate(plan_batches):
        bd = a.out / f"batch_{b:02d}"
        bd.mkdir()
        (ins.astype(np.int64) + 1).astype("<u4").tofile(bd / "insert.u32")
        (dels.astype(np.int64) + 1).astype("<u4").tofile(bd / "delete.u32")
        assert not live[ins].any(), "re-insert of a live row"
        live[ins] = True
        assert live[dels].all(), "delete of a non-live row"
        live[dels] = False
        live_rows = np.flatnonzero(live)
        count, digest = P.live_digest(live_rows + 1)
        top, s30, tie, off, eps = top_ties(corpus, live_rows, queries, metric, max_norm)
        files = {}
        for suffix, arr, dt in (("sgold", top + 1, "<u8"), ("s30", s30, "<f8"), ("tie", tie + 1, "<u8"),
                                ("tie_off", off, "<u8"), ("eps", eps, "<f8")):
            ext = {"<u8": "u64", "<f8": "f64"}[dt]
            path = bd / f"test.{suffix}.{ext}"
            np.asarray(arr).astype(dt).tofile(path)
            files[suffix] = str(path.relative_to(a.out))
        entry = {"queries": str(qpath.relative_to(a.out)), "gold": files["sgold"], "stored_gold": files["sgold"],
                 "s30": files["s30"], "tie": files["tie"], "tie_offsets": files["tie_off"], "eps": files["eps"],
                 "n": int(len(queries)), "tie_max": int(np.diff(off).max())}
        batches.append({"index": b, "inserts": int(len(ins)), "deletes": int(len(dels)), "live_count": count,
                        "live_sha256": digest, "sets": {"test": entry}})
        print(json.dumps({"batch": b, "live": count, "ins": int(len(ins)), "del": int(len(dels))}), flush=True)
        last = b == len(plan_batches) - 1
        vn = a.data / "vibe_neighbors.u64"
        if last and a.scenario == "insert_only" and vn.exists() and count == n:
            vk = meta["vibe_neighbors_k"]
            vibe = np.fromfile(vn, dtype="<u8").reshape(-1, vk)[:, :K].astype(np.int64)
            g1 = top + 1
            raw = raw_f32_top(corpus, queries, metric, live_rows) + 1
            ov = lambda a_, b_: float(np.mean([len(set(x) & set(y)) / K for x, y in zip(a_, b_)]))
            vibe_check = {"g1_overlap": ov(g1, vibe), "raw_f16_f64_overlap": ov(raw, vibe), "required": 0.99,
                          "pass": ov(g1, vibe) >= 0.99}
    manifest = {"planner": "final_benchmark/a9/a9_plan.py", "dataset": meta["name"], "metric": metric, "dim": d,
                "scenario": a.scenario, "rows": n, "seed": a.seed, "batches": batches, "meta": bmeta,
                "data_meta_sha256": P.sha256_file(a.data / "meta.json"), "max_stored_norm": max_norm,
                "stored_gold_rule": ("G1 per metric (a9_plan.py docstring): cosine as fb_plan with eps = d*2^-24; "
                                     "euclid/dot on the raw f16 rows with per-query eps"),
                "vibe_check": vibe_check}
    manifest["files"] = {str(f.relative_to(a.out)): P.sha256_file(f) for f in sorted(a.out.rglob("*")) if f.is_file()}
    (a.out / "plan.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
