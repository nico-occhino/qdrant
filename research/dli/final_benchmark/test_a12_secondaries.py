"""Tests for a12_secondaries.py.    python3 -I test_a12_secondaries.py"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import a12_secondaries as Z  # noqa: E402


def batch(works, recalls, nq=4):
    return {"work": np.tile(np.array(works, float), (nq, 1)), "recall": np.tile(np.array(recalls, float), (nq, 1))}


def test_recall_at_fixed():
    v, k = Z.recall_at_fixed(batch([10_000, 40_000, 60_000], [0.5, 0.8, 0.9]))
    assert k == "interpolated" and abs(v - 0.85) < 1e-12, (v, k)
    assert Z.recall_at_fixed(batch([10_000, 50_000], [0.5, 0.88])) == (0.88, "exact")
    assert Z.recall_at_fixed(batch([10_000, 20_000], [0.5, 0.7])) == (0.7, "<= 50K")
    assert Z.recall_at_fixed(batch([60_000, 90_000], [0.9, 0.95])) == (None, "not reachable")
    # unsorted grid (work not monotone in budget order) is sorted by work first
    v, k = Z.recall_at_fixed(batch([60_000, 10_000, 40_000], [0.9, 0.5, 0.8]))
    assert k == "interpolated" and abs(v - 0.85) < 1e-12


def test_break_even():
    # DLI-best: slower search (SC 0.010 vs 0.002) but far cheaper maintenance (15 s vs 1500 s per batch).
    q, lab = Z.break_even({"SC": 0.010, "MC": 15.0}, {"SC": 0.002, "MC": 1500.0})
    assert lab == "DLI-best cheaper below QF*" and abs(q - (15 - 1500) / (Z.I * (0.002 - 0.010))) < 1e-15, (q, lab)
    # DLI-best slower and more maintenance: never cheaper
    assert Z.break_even({"SC": 0.010, "MC": 20.0}, {"SC": 0.002, "MC": 10.0}) == (None, "never cheaper")
    # DLI-best faster and cheaper: always cheaper
    assert Z.break_even({"SC": 0.001, "MC": 5.0}, {"SC": 0.002, "MC": 10.0}) == (None, "always cheaper")
    # faster search but more maintenance: cheaper above QF*
    q, lab = Z.break_even({"SC": 0.001, "MC": 20.0}, {"SC": 0.002, "MC": 10.0})
    assert lab == "DLI-best cheaper above QF*" and q > 0
    # AC at QF*: equal
    x, y = {"SC": 0.010, "MC": 15.0}, {"SC": 0.002, "MC": 1500.0}
    q, _ = Z.break_even(x, y)
    ac = lambda a: a["SC"] + a["MC"] / (q * Z.I)
    assert abs(ac(x) - ac(y)) < 1e-12


def write_run(root, arm, scale, lat_ms):
    run = Path(root) / arm / "run"
    pol = Z.A.ARM_POLICY[arm]
    for t in range(3):
        d = run / f"batch_{t:02d}"
        d.mkdir(parents=True)
        rows, timed = [], []
        for q in range(4):
            for i, b in enumerate([1000, 2000, 4000]):
                g1 = [24, 27, 30][i]
                rows.append({"set": "test", "query": q, "policy": pol, "budget": b, "recall30_g1": g1,
                             "recall30": g1 - 1, "scored_total": b * scale, "posting_entries": b,
                             "elapsed_ns": 1})
                timed.append({"set": "test", "query": q, "policy": pol, "budget": b, "recall30_g1": g1,
                              "elapsed_ns": int(lat_ms * 1e6 * (i + 1))})
        (d / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        (d / "timed_rows.jsonl").write_text("\n".join(json.dumps(r) for r in timed) + "\n")
    return str(run).replace(str(root), "$ROOT")


def test_end_to_end():
    with tempfile.TemporaryDirectory() as t:
        runs = [{"workload": "W1", "seed": 1, "arm": "DLI-best", "dir": write_run(t, "DLI-best", 10, 5.0)},
                {"workload": "W1", "seed": 1, "arm": "S-LMI", "dir": write_run(t, "S-LMI", 2, 1.0)}]
        maint = [{"workload": "W1", "seed": 1, "arm": "DLI-best", "maintenance_seconds_per_batch": 15.0},
                 {"workload": "W1", "seed": 1, "arm": "S-LMI", "maintenance_seconds_per_batch": 1500.0}]
        out = Z.analyze({"runs": runs}, t, maint, log=lambda *_, **__: None)
        cells = {c["arm"]: c for c in out["cells"]}
        d = cells["DLI-best"]
        assert d["batches"] == 2                                   # W1: batches t >= 1
        # grid point with mean G1 >= 0.90 is budget 2000 (27/30); its timed latency is 2 * 5 ms
        assert abs(d["SC_seconds"] - 0.010) < 1e-12, d["SC_seconds"]
        assert abs(d["at_w090"]["recall_g1"] - 0.9) < 1e-12 and abs(d["at_w090"]["recall_source_gold"] - 26 / 30) < 1e-12
        assert d["at_w090"]["counters"]["posting_entries"] == 2000 and d["at_w090"]["counters"]["dead_offsets"] == "unknown"
        # DLI-best work 10x budget: 10K..40K, all below 50K -> recall at the largest point
        assert d["recall_at_50k"]["kinds"] == {"<= 50K": 2} and d["recall_at_50k"]["mean"] == 1.0
        assert abs(d["translation"]["IPS"] - Z.I / 15.0) < 1e-9 and d["translation"]["DPS"] is None
        (be,) = out["break_even"]
        assert be["Y"] == "S-LMI" and be["reading"] == "DLI-best cheaper below QF*" and be["QF_star"] > 0


if __name__ == "__main__":
    test_recall_at_fixed()
    test_break_even()
    test_end_to_end()
    print("ok 3")
