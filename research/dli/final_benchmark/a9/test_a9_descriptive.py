"""Tests for a9_descriptive.py on synthetic data.    python3 -I test_a9_descriptive.py"""
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a9_descriptive as D  # noqa: E402


def test_overhead():
    seg = {"appendable": False, "live": 90, "deleted": 10, "learned_buckets": 5}
    assert D.learned_bytes(seg, 4, 2) == 4 * (4 * 2 + 2 + 2 * 5 + 5) + 4 * 100 + 8 * 6
    assert D.learned_bytes({**seg, "appendable": True}, 4, 2) == 0
    assert D.learned_bytes({**seg, "learned_buckets": None}, 4, 2) == 0
    assert D.hnsw_bytes({"index": "hnsw", "live": 15, "deleted": 0}) == int(15 * (4 * (32 + 16 / 15) + 8))
    assert D.hnsw_bytes({"index": "plain", "live": 15, "deleted": 0}) == 0


def test_relative_contrast():
    avg = np.array([10.0, 4.0, -1.0, 3.0])
    dist = np.ones((4, 100))
    dist[:, 99] = [2.0, 4.0, 1.0, 0.0]
    rc, und = D.relative_contrast(avg, dist)
    assert und == 2 and rc[0] == 5.0 and rc[1] == 1.0 and np.isnan(rc[2]) and np.isnan(rc[3])
    s = D.rc_summary(rc, und)
    assert s["median"] == 3.0 and s["undefined"] == 2


def test_duplicates_and_live():
    rng = np.random.default_rng(1)
    corpus = rng.standard_normal((50, 8)).astype("<f2")
    corpus[30] = corpus[7]                        # a second copy of row 7
    q = np.stack([corpus[7].astype(np.float32),   # duplicate of rows 7 and 30
                  corpus[12].astype(np.float32) + np.float32(1e-2),   # near, not exact
                  corpus[40].astype(np.float32)])  # duplicate of row 40
    hits = D.duplicate_rows(corpus, q, chunk=16)
    assert hits == [[7, 30], [], [40]], hits
    with tempfile.TemporaryDirectory() as t:
        pd = Path(t)
        steps = [(range(0, 20), []), (range(20, 50), []), ([], [7, 40])]
        live = np.zeros(50, bool)
        batches = []
        for b, (ins, dels) in enumerate(steps):
            bd = pd / f"batch_{b:02d}"
            bd.mkdir()
            (np.asarray(list(ins), dtype=np.int64) + 1).astype("<u4").tofile(bd / "insert.u32")
            (np.asarray(list(dels), dtype=np.int64) + 1).astype("<u4").tofile(bd / "delete.u32")
            live[list(ins)] = True
            live[list(dels)] = False
            c, h = D.live_digest(np.flatnonzero(live))
            batches.append({"index": b, "live_count": c, "live_sha256": h})
        (pd / "plan.json").write_text(json.dumps({"batches": batches}))
        # batch 1: rows 7, 30, 40 live -> queries 0 and 2; batch 2: 7 and 40 deleted, 30 still live -> query 0 only
        assert D.duplicates_per_batch(pd, 50, hits) == {1: 2, 2: 1}
        batches[2]["live_sha256"] = "0" * 64
        (pd / "plan.json").write_text(json.dumps({"batches": batches}))
        try:
            D.duplicates_per_batch(pd, 50, hits)
        except AssertionError:
            pass
        else:
            raise AssertionError("a wrong live digest was accepted")


def test_checked():
    with tempfile.TemporaryDirectory() as t:
        run = Path(t) / "res"
        (run / "run").mkdir(parents=True)
        f = run / "run" / "x.json"
        f.write_text("{}")
        h = hashlib.sha256(b"{}").hexdigest()
        (run / "SHA256SUMS").write_text(f"{h}  ./run/x.json\n")
        killed = Path(t) / "killed-run.sha256"           # paths relative to run/, as the A7.5 gate job wrote them
        killed.write_text(f"{h}  ./x.json\n")
        for man in (run / "SHA256SUMS", killed):
            inp = {"path": "$ROOT/res", "checksum_path": "$ROOT/" + str(man.relative_to(t)),
                   "checksum_manifest_sha256": hashlib.sha256(man.read_bytes()).hexdigest()}
            assert D.checked(inp, t, "run/x.json").endswith("x.json")
            assert D.checked(inp, t, "run/absent.json") is None
        f.write_text("{ }")
        try:
            D.checked(inp, t, "run/x.json")
        except AssertionError:
            return
        raise AssertionError("a changed file passed its checksum")


if __name__ == "__main__":
    for fn in (test_overhead, test_relative_contrast, test_duplicates_and_live, test_checked):
        fn()
        print("ok", fn.__name__)
