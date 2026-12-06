"""Tests for a14_1_cli.py on synthetic A8 and A11 runs.    python3 -I test_a14_1_cli.py"""
import json
import math
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "a10"))
import a14_1_cli as M  # noqa: E402
from a11_gates import POLICY  # noqa: E402

BUDGETS = [1000, 50000, 100000]
NQ = 4


def a8_run(root, name, panels=("test",), batches=3):
    d = Path(root) / name
    d.mkdir(parents=True)
    rows = []
    for t in range(batches):
        for panel in panels:
            for q in range(NQ):
                # work at the three budgets: 30K, 60K, 120K; G1 hits 24, 27, 30 (recall 0.8, 0.9, 1.0)
                for b, w, g1 in zip(BUDGETS, (30000, 60000, 120000), (24, 27, 30)):
                    rows.append({"batch": t, "set": panel, "query": q, "budget": b, "scored": w,
                                 "recall30": g1 - 1, "recall30_g1": g1})
    (d / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return str(d)


def a11_part(root, name, arm, queries, mc_values, lat_ns, batches=3):
    run = Path(root) / name / "run"
    log = []
    for t in range(batches):
        bd = run / f"batch_{t:02d}"
        bd.mkdir(parents=True)
        rows = []
        for q in queries:
            for b, w, g1 in zip(BUDGETS, (500, 900, 2000), (24, 27, 30)):
                rows.append({"set": "test", "query": q, "policy": POLICY[arm], "budget": b, "scored_total": w,
                             "recall30_g1": g1, "elapsed_ns": lat_ns})
        (bd / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        (bd / "timed_rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        if arm in M.CLI_ARMS:
            log.append({"batch": t, "writes_seconds": mc_values[t] - 1.0, "maintenance_seconds": 1.0})
        else:
            log.append({"batch": t, "ingest_seconds": mc_values[t]})
    (run / "batches.jsonl").write_text("\n".join(json.dumps(x) for x in log) + "\n")
    return f"$ROOT/{name}/run"


def test_part1():
    with tempfile.TemporaryDirectory() as root:
        man = {"runs": [
            {"workload": "W1", "seed": 1, "arm": "CLI", "dir": f"$ROOT/{Path(a8_run(root, 'w1cli')).name}"},
            {"workload": "W3", "seed": 1, "arm": "C-CLI", "dir": f"$ROOT/{Path(a8_run(root, 'w3ood', ('ood',))).name}",
             "panel": "ood"},
            {"workload": "W1", "seed": 1, "arm": "E1", "dir": "$ROOT/unused"},
        ]}
        cells = M.part1(man, root)
        assert len(cells) == 2, cells
        w1, w3 = cells
        # 50K lies between 30K (0.8) and 60K (0.9): 0.8 + 0.1 * 20/30
        assert math.isclose(w1["recall_at_50k"]["mean"], 0.8 + 0.1 * 2 / 3), w1["recall_at_50k"]
        assert w1["batches"] == 2 and w3["batches"] == 3, (w1["batches"], w3["batches"])  # W1: t >= 1; W3: all
        assert w1["at_w090"]["recall_g1"] == 0.9 and math.isclose(w1["at_w090"]["recall_source_gold"], 26 / 30)
        assert w1["at_w090"]["scored"] == 60000 and "counters" not in w1["at_w090"] and "SC_seconds" not in w1
        assert w3["panel"] == "ood" and w3["arm"] == "C-CLI"


def test_part2():
    with tempfile.TemporaryDirectory() as root:
        runs = []
        spec = {"CLI": (4e6, [9, 20, 40]), "C-CLI": (2e6, [9, 30, 50]), "DLI-best": (3e6, [9, 10, 12]),
                "HNSW": (0.5e6, [9, 14, 16])}
        for wl in ("W1", "W2"):
            for arm, (lat, mc) in spec.items():
                for k, qs in enumerate((range(0, 2), range(2, 4))):
                    path = a11_part(root, f"{wl}-{arm}-{k}", arm, list(qs), mc, lat)
                    runs.append({"workload": wl, "arm": arm, "path": path, "queries": f"{qs[0]}:{qs[-1] + 1}",
                                 "admission": "A11 gates passed"})
        cells, be = M.part2({"runs": runs}, root)
        c = {(x["workload"], x["arm"]): x for x in cells}
        assert len(cells) == 8 and len(be) == 12
        cli = c[("W1", "CLI")]
        assert cli["parts"] == 2 and math.isclose(cli["SC_seconds"], 4e-3)
        assert math.isclose(cli["MC_seconds_per_batch"], 30.0), cli  # batches 1, 2 only (t >= 1)
        assert math.isclose(cli["AC_seconds"]["1"], 4e-3 + 30.0 / 45000)
        hn = c[("W2", "HNSW")]
        assert math.isclose(hn["MC_seconds_per_batch"], 15.0) and hn["translation"]["DPS"] == 45000 / 15.0
        # DLI-best (SC 3 ms, MC 11 s) against HNSW (SC 0.5 ms, MC 15 s): cheaper below QF* = 4 / (45000 * -0.0025)?
        row = [r for r in be if r["workload"] == "W1" and r["X"] == "DLI-best" and r["Y"] == "HNSW"][0]
        assert math.isclose(row["QF_star"], (11 - 15) / (45000 * (0.5e-3 - 3e-3))) and "below" in row["reading"]
        # CLI (SC 4 ms, MC 30 s) against C-CLI (SC 2 ms, MC 40 s): CLI cheaper below QF* = -10 / (45000 * -0.002)
        row = [r for r in be if r["workload"] == "W1" and r["X"] == "CLI" and r["Y"] == "C-CLI"][0]
        assert math.isclose(row["QF_star"], 10 / 90) and row["reading"] == "CLI cheaper below QF*", row


if __name__ == "__main__":
    test_part1()
    test_part2()
    print("ok 2")
