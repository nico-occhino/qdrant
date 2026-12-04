"""Tests for a13_plan.py: streamed gold equals fb_plan's direct gold at every evaluated prefix; HDF5 conversion in both
orientations; plan format.    python3 -I test_a13_plan.py"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import a13_plan as Z  # noqa: E402

F, P, DIM, K = Z.F, Z.P, Z.DIM, Z.K


def corpus_with_ties(n, rng):
    x = rng.standard_normal((n, DIM)).astype(np.float16)
    x[n // 2: n // 2 + 40] = x[7]          # exact duplicates of row 7: ties straddling chunk boundaries
    return x


def test_streamed_gold_equals_direct():
    rng = np.random.default_rng(3)
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        n = 4_000
        corpus = corpus_with_ties(n, rng)
        corpus.tofile(t / "c.f16")
        queries = rng.standard_normal((40, DIM)).astype(np.float32)
        queries[0] = corpus[7].astype(np.float32)                     # a query whose ties are the duplicates
        m = Z.plan(t / "c.f16", queries, t / "plan", rows=n, batches=4, evaluated=(0, 2, 4), tq=12, vq=8,
                   panel_seed=5, chunk=257, log=lambda *_, **__: None)
        pick = np.fromfile(t / "plan/query_indices.u64", dtype="<u8").astype(int)
        assert len(set(pick.tolist())) == 20
        for b in m["batches"]:
            assert (b["index"] in (0, 2, 4)) == bool(b["sets"])
            if not b["sets"]:
                continue
            live = np.arange(b["live_count"])
            for name, sl in (("test", slice(0, 12)), ("val", slice(12, 20))):
                q = queries[pick[sl]]
                d = t / "plan" / f"batch_{b['index']:02d}"
                src = np.fromfile(d / f"{name}.gold.u64", dtype="<u8").reshape(-1, K).astype(np.int64) - 1
                assert np.array_equal(src, P.exact_top(corpus, live, q)), (b["index"], name, "source gold")
                top, s30, tie, off = F.stored_top_ties(corpus, live, q)
                assert np.array_equal(np.fromfile(d / f"{name}.sgold.u64", dtype="<u8").reshape(-1, K) - 1, top)
                assert np.array_equal(np.fromfile(d / f"{name}.s30.f64", dtype="<f8"), s30)
                assert np.array_equal(np.fromfile(d / f"{name}.tie.u64", dtype="<u8") - 1, tie)
                assert np.array_equal(np.fromfile(d / f"{name}.tie_off.u64", dtype="<u8"), off)
        # live digest and insert files
        last = m["batches"][-1]
        assert last["live_count"] == n and last["live_sha256"] == P.live_digest(np.arange(1, n + 1))[1]
        ins = np.concatenate([np.fromfile(t / f"plan/batch_{b:02d}/insert.u32", dtype="<u4") for b in range(5)])
        assert np.array_equal(ins, np.arange(1, n + 1))
        assert len(np.fromfile(t / "plan/batch_00/insert.u32", dtype="<u4")) == n // 10
        assert json.loads((t / "plan/plan.json").read_text())["files"]


def test_convert_both_orientations():
    import h5py
    rng = np.random.default_rng(1)
    x = rng.standard_normal((1_000, DIM)).astype(np.float16)
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        for name, data in (("rows.h5", x), ("cols.h5", x.T)):
            with h5py.File(t / name, "w") as h5:
                h5.create_dataset("emb", data=data)
                h5.create_dataset("other", data=np.zeros((3, 4)))
            Z.convert(t / name, t / f"{name}.f16")
            back = np.fromfile(t / f"{name}.f16", dtype="<f2").reshape(-1, DIM)
            assert np.array_equal(back, x), name
        q = Z.load_queries(t / "rows.h5")
        assert q.dtype == np.float32 and q.shape == (1_000, DIM)


if __name__ == "__main__":
    test_streamed_gold_equals_direct()
    test_convert_both_orientations()
    print("ok 2")
