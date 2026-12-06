"""Tests for a14_4_analyze.py on synthetic rows.    python3 -I test_a14_4_analyze.py"""
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import a14_4_analyze as M  # noqa: E402

N, BATCHES, BUDGETS = 6, 3, [1000, 2000, 4000]


def plan():
    sets = {M.F.set_name("ind", s): {"k_eff": 30, "n": N} for s in (1, 0.3, 0.1, 0.03, 0.01, 0.003)}
    return {"batches": [{"index": b, "sets": sets} for b in range(BATCHES)]}


def write(run, policy, sets, queries, work_scale):
    for b in range(BATCHES):
        d = Path(run) / f"batch_{b:02d}"
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "rows.jsonl", "a") as f:
            for st in sets:
                for q in queries:
                    for i, k in enumerate(BUDGETS):
                        hits = (24, 28, 30)[i] if q % 2 == 0 else (25, 27, 30)[i]
                        f.write(json.dumps({"set": st, "query": q, "policy": policy, "budget": k, "recall30_g1": hits,
                                            "scored_total": work_scale * k * (1 + q / 10)}) + "\n")


def setup(root, split):
    runs, a10 = [], []
    allsets = [M.F.set_name("ind", s) for s in (1, 0.3, 0.1, 0.03, 0.01, 0.003)]
    for wl in ("W1", "W2"):
        sets = allsets if wl == "W1" else allsets[:5]
        dli = f"{root}/dli-{wl}"
        write(dli, "proportional_native", sets, range(N), 1.0)
        a10.append({"workload": wl, "arm": "DLI-best", "sets": sets, "path": dli, "admission": M.ADMITTED})
        for arm, scale in (("CLI", 0.5), ("C-CLI", 0.3)):
            for st in sets:
                ranges = [(0, 3), (3, N)] if split else [(0, N)]
                for lo, hi in ranges:
                    path = f"{root}/{wl}-{arm}-{st}-{lo}"
                    write(path, M.POLICY, [st], range(lo, hi), scale)
                    e = {"workload": wl, "arm": arm, "set": st, "path": path, "admission": M.ADMITTED}
                    if split:
                        e["queries"] = f"{lo}:{hi}"
                    runs.append(e)
    return {"runs": runs}, {"runs": a10}


def test_split_equals_whole_and_schedule():
    plans = {"W1": plan(), "W2": plan()}
    with tempfile.TemporaryDirectory() as r1, tempfile.TemporaryDirectory() as r2:
        whole = M.analyze(*setup(r1, False), "", plans, resamples=200, log=lambda *a, **k: None)
        split = M.analyze(*setup(r2, True), "", plans, resamples=200, log=lambda *a, **k: None)
    assert len(whole) == len(split) == 22 == len(M.schedule())
    for a, b in zip(whole, split):
        assert (a["workload"], a["set"], a["X"]) == (b["workload"], b["set"], b["X"])
        assert a["R"] == b["R"] and a["ci95"] == b["ci95"] and a["decision"] == b["decision"], (a["R"], b["R"])
        assert a["family_size"] == 22 and a["metric"] == "work" and a["Y"] == "DLI-best"
    assert b["parts"] == 2
    cli = [c for c in whole if c["X"] == "CLI"]
    assert all(abs(c["R"] - 0.5) < 1e-12 for c in cli), [c["R"] for c in cli]  # CLI does half DLI-best's work


def test_gap_refused():
    with tempfile.TemporaryDirectory() as root:
        parts = [{0: {"budgets": [1], "queries": [0, 1], "recall": [[1], [1]], "work": [[1], [1]], "latency": [[1], [1]]}},
                 {0: {"budgets": [1], "queries": [3], "recall": [[1]], "work": [[1]], "latency": [[1]]}}]
        try:
            M.merge_parts(parts, 4)
        except AssertionError as e:
            assert "do not cover" in str(e)
        else:
            raise AssertionError("a coverage gap must be refused")
        del root


if __name__ == "__main__":
    test_split_equals_whole_and_schedule()
    test_gap_refused()
    print("ok 2")
