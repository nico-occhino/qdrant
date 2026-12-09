"""Tests for compare_runs.py.    python3 -I test_compare_runs.py"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_runs as C  # noqa: E402


def write(d, rows, batches):
    (d / "batch_05" / "parity_sequential").mkdir(parents=True)
    for name in ("batch_05/rows.jsonl", "batch_05/parity_sequential/rows.jsonl"):
        (d / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "batches.jsonl").write_text("".join(json.dumps(b) + "\n" for b in batches))


def test():
    rows = [{"query": q, "budget": 1000, "scored_total": 1002 + q, "recall30_g1": 22, "elapsed_ns": 5} for q in range(3)]
    batches = [{"batch": 0, "live": 10, "writes_seconds": 1.0, "maintenance": {"buckets_after": 4, "train_seconds": 2.0}}]
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        write(t / "a", rows, batches)
        timing = [dict(r, elapsed_ns=99) for r in rows]
        write(t / "b", timing, [{"batch": 0, "live": 10, "writes_seconds": 9.0,
                                 "maintenance": {"buckets_after": 4, "train_seconds": 7.0}}])
        assert C.compare(t / "a", t / "b")["pass"], "timing fields must be ignored"
        seg = lambda u, live: [{"batch": 0, "live": 10, "segments": [{"uuid": u, "live": live}], "maintenance": {"buckets_after": 4}}]
        write(t / "s1", rows, seg("aaa", 10))
        write(t / "s2", rows, seg("bbb", 10))
        write(t / "s3", rows, seg("aaa", 9))
        assert C.compare(t / "s1", t / "s2")["pass"], "random segment uuids must be ignored"
        assert not C.compare(t / "s1", t / "s3")["pass"], "segment sizes must still match"
        work = [dict(r) for r in rows]
        work[1]["scored_total"] += 1
        write(t / "c", work, batches)
        r = C.compare(t / "a", t / "c")
        assert not r["pass"] and r["files"]["batch_05/rows.jsonl"]["first_differing"] == [1]
        write(t / "d", rows, [{"batch": 0, "live": 10, "maintenance": {"buckets_after": 5}}])
        assert not C.compare(t / "a", t / "d")["pass"], "maintenance records must match"
        write(t / "e", rows[:2], batches)
        assert not C.compare(t / "a", t / "e")["pass"], "row counts must match"
        (t / "f").mkdir()
        assert not C.compare(t / "a", t / "f")["pass"], "missing files fail"


if __name__ == "__main__":
    test()
    print("ok 1")
