"""Known-answer tests for a9_prepare.py and a9_plan.py (A9.7 steps 1–3). Run: python3 -I test_a9_plan.py"""
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


A = load("a9_plan", HERE / "a9_plan.py")
O = load("a9_oracle_check", HERE / "a9_oracle_check.py")
PR = load("a9_prepare", HERE / "a9_prepare.py")


def brute(corpus, live, q, metric):
    rows, qq = A.stored(corpus[live], q, metric)
    s = A.scores(qq, rows, metric)
    order = np.lexsort((np.broadcast_to(live, s.shape), -s), axis=1)
    return live[order[:, :30]], np.take_along_axis(s, order[:, 29:30], 1)[:, 0], s


def test_cosine_matches_primary_planner_at_768():
    rng = np.random.default_rng(1)
    corpus = rng.standard_normal((3000, 768)).astype(np.float16)
    q = rng.standard_normal((7, 768)).astype(np.float32)
    live = np.sort(rng.choice(3000, 2000, replace=False))
    top, s30, tie, off, eps = A.top_ties(corpus, live, q, "cosine", 1.0, chunk=500)
    t2, s2, tie2, off2 = A.FB.stored_top_ties(corpus, live, q, chunk=500)
    assert (top == t2).all() and np.array_equal(s30, s2) and (tie == tie2).all() and (off == off2).all()
    assert np.allclose(eps, 768 * 2.0 ** -24)


def test_other_metrics_match_brute_force():
    rng = np.random.default_rng(2)
    for metric, d in (("euclid", 1024), ("dot", 128), ("cosine", 384), ("cosine", 512), ("cosine", 640)):
        corpus = (rng.standard_normal((2500, d)) * rng.uniform(0.5, 2.0, (2500, 1))).astype(np.float16)
        q = rng.standard_normal((5, d)).astype(np.float32)
        live = np.sort(rng.choice(2500, 1800, replace=False))
        m = A.max_stored_norm(corpus, metric)
        top, s30, tie, off, eps = A.top_ties(corpus, live, q, metric, m, chunk=400)
        bt, bs30, s = brute(corpus, live, q, metric)
        assert (top == bt).all(), metric
        assert np.allclose(s30, bs30, rtol=0, atol=1e-9 * np.abs(bs30).max()), metric
        for i in range(len(q)):
            want = np.sort(live[s[i] >= bs30[i] - eps[i]])
            assert np.array_equal(np.sort(tie[off[i]: off[i + 1]]), want), (metric, i)
            assert set(top[i]) <= set(tie[off[i]: off[i + 1]])
        assert (eps > 0).all()


def test_stored_representation_per_metric():
    rng = np.random.default_rng(3)
    x = (rng.standard_normal((4, 128)) * 3).astype(np.float16)
    for metric in ("euclid", "dot"):
        rows, _ = A.stored(x, np.ones((1, 128), np.float32), metric)
        assert np.array_equal(rows.view(np.uint16), x.view(np.uint16)), "no preprocessing for euclid/dot"
    rows, _ = A.stored(x, np.ones((1, 128), np.float32), "cosine")
    assert np.allclose(np.linalg.norm(rows.astype(np.float64), axis=1), 1, atol=2e-3)


def test_prepare_rules():
    assert np.array_equal(PR.subset_rows(10), np.arange(10))
    s = PR.subset_rows(2_000_000)
    assert len(s) == 1_000_000 and (np.diff(s) > 0).all() and np.array_equal(s, PR.subset_rows(2_000_000))
    p = PR.query_pick(1000)
    assert sorted(p.tolist()) == list(range(1000)) and not np.array_equal(p, np.arange(1000))
    assert len(PR.query_pick(5000)) == 1000


def test_end_to_end_npy_holdout_and_plan():
    rng = np.random.default_rng(4)
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        np.save(t / "x.npy", rng.standard_normal((3100, 64)).astype(np.float32))
        subprocess.run([sys.executable, "-I", HERE / "a9_prepare.py", "--source", t / "x.npy", "--name", "toy",
                        "--metric", "cosine", "--out", t / "data", "--holdout", "100"], check=True, capture_output=True)
        meta = json.loads((t / "data" / "meta.json").read_text())
        assert meta["n"] == 3000 and meta["d"] == 64 and meta["queries"] == 100
        subprocess.run([sys.executable, "-I", HERE / "a9_plan.py", "--data", t / "data", "--scenario", "constant_r",
                        "--seed", "7", "--out", t / "plan", "--batches", "4"], check=True, capture_output=True)
        plan = json.loads((t / "plan" / "plan.json").read_text())
        assert plan["dim"] == 64 and plan["metric"] == "cosine" and len(plan["batches"]) == 5
        held = set()
        raw = np.load(t / "x.npy")
        corpus = np.fromfile(t / "data" / "corpus.f16", dtype="<f2").reshape(-1, 64)
        q = np.fromfile(t / "data" / "queries.f32", dtype="<f4").reshape(-1, 64)
        for row in q:  # no query is a corpus row
            assert not (np.abs(corpus.astype(np.float32) - row.astype(np.float16).astype(np.float32)).max(1) == 0).any()
        for f, h in plan["files"].items():
            assert A.P.sha256_file(t / "plan" / f) == h


def test_oracle_passes_on_model_bits_and_fails_on_one_flipped_bit():
    rng = np.random.default_rng(5)
    for metric, d in (("cosine", 512), ("euclid", 1024), ("dot", 128)):
        corpus = (rng.standard_normal((200, d)) * 2).astype(np.float16)
        ids = np.arange(1, 201, 7, dtype=np.uint64)
        model, _ = A.stored(corpus[ids.astype(np.int64) - 1], np.ones((1, d), np.float32), metric)
        model = np.asarray(model, dtype=np.float16)
        with tempfile.TemporaryDirectory() as t:
            b = Path(t) / "batch_00"
            b.mkdir()
            rec = np.concatenate([ids.view(np.uint8).reshape(-1, 8), model.view(np.uint8).reshape(len(ids), -1)], 1)
            rec.tofile(b / "stored_sample.bin")
            assert O.check(corpus, t, metric)["pass"], metric
            bad = model.copy()
            bad.view("<u2")[3, 5] ^= 1
            rec = np.concatenate([ids.view(np.uint8).reshape(-1, 8), bad.view(np.uint8).reshape(len(ids), -1)], 1)
            rec.tofile(b / "stored_sample.bin")
            r = O.check(corpus, t, metric)
            assert not r["pass"] and r["batches"][0]["identical"] == len(ids) - 1, metric


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
