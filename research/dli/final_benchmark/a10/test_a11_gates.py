"""Tests for a11_gates.py.    python3 -I test_a11_gates.py"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a11_gates as G  # noqa: E402


def make(root, arm, exhaustive=30, drop_timed=False, live_bad=False, queries=3):
    plan = {"batches": []}
    pol = G.POLICY[arm]
    with open(root / "batches.jsonl", "w") as log:
        for b in range(2):
            plan["batches"].append({"index": b, "live_count": 10 + b, "live_sha256": f"h{b}", "sets": {"test": {"n": queries}}})
            log.write(json.dumps({"batch": b, "live": 10 + b + (live_bad and b == 1), "live_sha256": f"h{b}"}) + "\n")
            d = root / f"batch_{b:02d}"
            d.mkdir()
            rows, timed = [], []
            for q in range(queries):
                for k in (100, 2000):
                    rec = exhaustive if (k == 2000 and arm != "HNSW") else 20
                    rows.append({"set": "test", "query": q, "policy": pol, "budget": k, "recall30_g1": rec, "scored_total": k})
                    timed.append({"set": "test", "query": q, "policy": pol, "budget": k, "recall30_g1": rec, "elapsed_ns": 1})
                if arm == "HNSW":
                    rows.append({"set": "test", "query": q, "policy": "hnsw_exact_collection", "budget": 0,
                                 "recall30_g1": exhaustive, "scored_total": 9})
            if drop_timed and b == 1:
                timed = timed[:-1]
            (d / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
            (d / "timed_rows.jsonl").write_text("\n".join(json.dumps(r) for r in timed) + "\n")
    return plan


def run(arm, **kw):
    with tempfile.TemporaryDirectory() as t:
        plan = make(Path(t), arm, **kw)
        return G.gates(t, plan, arm, "test")


def test_gates():
    for arm in ("CLI", "DLI-best", "HNSW"):
        g = run(arm)
        assert g["pass"], (arm, g)
    assert not run("CLI", exhaustive=29)["known_answer"]
    assert not run("HNSW", exhaustive=29)["known_answer"]
    assert not run("DLI-best", drop_timed=True)["completeness"]
    assert not run("HNSW", live_bad=True)["ledger"]
    # a query range: only queries 1..2 expected
    with tempfile.TemporaryDirectory() as t:
        plan = make(Path(t), "CLI", queries=3)
        assert G.gates(t, plan, "CLI", "test", (1, 3))["completeness"] is False  # rows hold query 0 too -> mismatch


def test_a8_report():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        plan = make(t, "CLI")
        a8 = t / "a8"
        a8.mkdir()
        rows = [{"batch": b, "set": "test", "query": q, "budget": k, "scored": k if q else k + 1,
                 "recall30_g1": 30 if k == 2000 else 20} for b in (0, 1) for q in range(3) for k in (100, 2000)]
        (a8 / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        g = G.gates(t, plan, "CLI", "test", a8=a8)
        assert g["a8_reported"] == {"shared_rows": 12, "equal_rows": 8, "equal_work": 8, "equal_recall": 12}, g


if __name__ == "__main__":
    for f in (test_gates, test_a8_report):
        f()
        print("ok", f.__name__)
