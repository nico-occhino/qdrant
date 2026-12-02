"""Known-answer tests for a10_plan.py.    python3 -I test_a10_plan.py

1. splitmix64 against its published first output for state 0; r is in [0, 10,000) and deterministic.
2. The correlated threshold on hand-made cluster sizes.
3. Filtered gold against brute force (stored G1 scores over the live matches): m >= 30, 0 < m < 30, m = 0.
4. End to end on tiny fb_plan plans (insert_only and constant_r): every base file unchanged, payload files and
   plan file map consistent, every filtered set's gold live and matching, padding = 30 - k_eff, tie sets contain the
   gold, matches counted correctly; correlated sets on insert_only only.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import a10_plan as A  # noqa: E402

F, K, DIM = A.F, A.K, A.F.DIM


def test_payload_r():
    assert int(A.splitmix64(np.array([0], dtype=np.uint64))[0]) == 0xE220A8397B1DCDAF
    r = A.payload_r(50_000)
    assert r.dtype == np.dtype("<u2") and r.min() >= 0 and r.max() < 10_000
    assert np.array_equal(r, A.payload_r(50_000)) and len(np.unique(r)) > 9_000
    # roughly uniform: each tenth of the range holds 10% +- 1%
    frac = np.bincount(r // 1000, minlength=10) / len(r)
    assert np.all(np.abs(frac - 0.1) < 0.01), frac


def test_correlated_threshold():
    sizes = np.array([50, 30, 10, 10])  # by rank
    assert A.correlated_threshold(sizes, 0.5) == (1, 0.5)
    assert A.correlated_threshold(sizes, 0.6) == (2, 0.8)
    assert A.correlated_threshold(sizes, 0.01) == (1, 0.5)


def brute(stored_all, live_rows, match, q):
    rows = live_rows[match[live_rows]]
    s = F.stored_queries(q) @ stored_all[rows].astype(np.float64).T
    out = []
    for i in range(len(q)):
        o = np.lexsort((rows, -s[i]))
        k = min(K, len(rows))
        gold = rows[o[:k]] + 1
        tie = rows[o][s[i, o] >= s[i, o[k - 1]] - F.EPS] + 1 if k else np.empty(0, dtype=np.int64)
        out.append((gold, tie))
    return out, len(rows)


def test_filtered_gold():
    rng = np.random.default_rng(3)
    corpus = rng.standard_normal((600, DIM)).astype(np.float16)
    corpus[:5] = corpus[5]  # exact duplicates: a tie group
    stored_all = F.stored_rows(corpus)
    q = rng.standard_normal((4, DIM)).astype(np.float32)
    q[0] = corpus[5].astype(np.float32)
    live = np.sort(rng.choice(600, 500, replace=False))
    for keep in (400, 12, 0):
        match = np.zeros(600, dtype=bool)
        match[rng.choice(600, keep, replace=False)] = True
        match[:6] = keep > 0
        top, s30, tie, off, m = A.filtered_gold(stored_all, live, match, q)
        want, wm = brute(stored_all, live, match, q)
        assert m == wm and top.shape == (len(q), K)
        for i, (gold, wtie) in enumerate(want):
            k = len(gold)
            assert np.array_equal(top[i, :k], gold) and not top[i, k:].any(), (keep, i)
            assert np.array_equal(np.sort(tie[off[i]: off[i + 1]]), np.sort(wtie)), (keep, i)
            assert set(gold.tolist()) <= set(tie[off[i]: off[i + 1]].tolist())
        assert (np.isnan(s30).all()) == (m == 0)


def test_end_to_end():
    rng = np.random.default_rng(5)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        total, n = 5000, 3000
        corpus = rng.standard_normal((total, DIM)).astype("<f2")
        corpus.tofile(tmp / "c.f16")
        for scenario in ("insert_only", "constant_r"):
            base = tmp / f"base-{scenario}"
            subprocess.run([sys.executable, "-I", str(HERE.parent / "fb_plan.py"), "--corpus", str(tmp / "c.f16"),
                            "--rows", str(n), "--scenario", scenario, "--seed", "11", "--batches", "3",
                            "--out", str(base), "--query-floor", str(n), "--test-queries", "12",
                            "--val-queries", "6", "--calib-queries", "4"], check=True, capture_output=True)
            # Published plans are read-only, files and directories (fb.pbs: chmod -R a-w).
            for f in sorted(base.rglob("*"), reverse=True) + [base]:
                f.chmod(0o555 if f.is_dir() else 0o444)
            out = tmp / f"a10-{scenario}"
            A.main(["--base", str(base), "--corpus", str(tmp / "c.f16"), "--out", str(out), "--base-set", "val"])
            bplan = json.loads((base / "plan.json").read_text())
            plan = json.loads((out / "plan.json").read_text())
            for f, h in bplan["files"].items():
                assert plan["files"][f] == h, f"base file {f} changed"
            for f, h in plan["files"].items():
                assert F.P.sha256_file(out / f) == h, f
            r = np.fromfile(out / "payload_r.u16", "<u2")
            rc = np.fromfile(out / "payload_rc.u16", "<u2")
            assert len(r) == len(rc) == n and rc.max() < A.KMEANS_K
            assert [p["key"] for p in plan["payload_fields"]] == ["r", "rc"]
            stored_all = F.stored_rows(corpus[:n])
            q = np.fromfile(out / bplan["batches"][0]["sets"]["val"]["queries"], "<f4").reshape(-1, DIM)
            live = np.zeros(n, dtype=bool)
            names = None
            for meta in plan["batches"]:
                d = out / f"batch_{meta['index']:02d}"
                live[np.fromfile(d / "insert.u32", "<u4").astype(np.int64) - 1] = True
                live[np.fromfile(d / "delete.u32", "<u4").astype(np.int64) - 1] = False
                filtered = {k: v for k, v in meta["sets"].items() if "filter" in v}
                names = sorted(filtered)
                for name, e in filtered.items():
                    values = r if e["filter"]["key"] == "r" else rc
                    match = values < e["filter"]["lt"]
                    want, wm = brute(stored_all, np.flatnonzero(live), match, q)
                    assert e["live_matches"] == wm and e["k_eff"] == min(K, wm)
                    gold = np.fromfile(out / e["gold"], "<u8").reshape(-1, K)
                    tie = np.fromfile(out / e["tie"], "<u8")
                    off = np.fromfile(out / e["tie_offsets"], "<u8").astype(np.int64)
                    for i, (wg, wt) in enumerate(want):
                        k = e["k_eff"]
                        assert np.array_equal(gold[i, :k], wg) and not gold[i, k:].any(), (name, i)
                        got = tie[off[i]: off[i + 1]].astype(np.int64)
                        assert np.array_equal(np.sort(got), np.sort(wt)), (name, i)
                        assert live[got - 1].all() and match[got - 1].all()
            ind = [x for x in names if "_ind_" in x]
            cor = [x for x in names if "_cor_" in x]
            assert len(ind) == len(A.IND_GRID)
            assert len(cor) == (len(A.COR_GRID) if scenario == "insert_only" else 0), (scenario, cor)


if __name__ == "__main__":
    for fn in (test_payload_r, test_correlated_threshold, test_filtered_gold, test_end_to_end):
        fn()
        print("ok", fn.__name__)
