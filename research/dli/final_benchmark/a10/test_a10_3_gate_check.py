"""Tests for a10_3_gate_check.py.    python3 -I test_a10_3_gate_check.py"""
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import a10_3_gate_check as G  # noqa: E402


def write(run, rows):
    for (b, s, q, budget), (work, recall) in rows.items():
        d = run / f"batch_{b:02d}"
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "rows.jsonl", "a") as f:
            f.write(json.dumps({"set": s, "query": q, "budget": budget, "scored_total": work, "recall30_g1": recall}) + "\n")


def rows(exhaustive_recall=30, exhaustive_work=100, small_work=10):
    out = {}
    for b in (0, 1):
        for q in range(3):
            out[(b, "val", q, 1000)] = (small_work, 12)
            out[(b, "val", q, 2_000_000)] = (exhaustive_work, exhaustive_recall)
    return out


def run(ref, clu):
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        write(t / "ref", ref)
        write(t / "clu", clu)
        return G.check(t / "ref", t / "clu")


def test_pass_and_failures():
    g = run(rows(), rows())
    assert g["pass"] and g["exhaustive_budget"] == 2_000_000 and g["exhaustive_rows"] == 6, g
    assert g["grid_rows_work_equal"] == 12
    # work differs below the exhaustive budget: reported, not gated
    g = run(rows(), rows(small_work=11))
    assert g["pass"] and g["grid_rows_work_equal"] == 6
    # work differs at the exhaustive budget: fails (b)
    g = run(rows(), rows(exhaustive_work=99))
    assert not g["pass"] and not g["work_equal_at_exhaustive"]
    # known answer below 1.0 in the cluster: fails (a)
    g = run(rows(), rows(exhaustive_recall=29))
    assert not g["pass"] and not g["known_answer_cluster"]
    # a missing row: incomplete
    clu = rows()
    clu.pop((1, "val", 2, 1000))
    g = run(rows(), clu)
    assert not g["pass"] and not g["complete"]


if __name__ == "__main__":
    test_pass_and_failures()
    print("ok test_pass_and_failures")
