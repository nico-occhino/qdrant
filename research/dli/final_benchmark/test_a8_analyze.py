"""Known-answer test for a8_analyze.py: a CLI run that scores exactly half the vectors of a primary run at the same
recall curve has R = 0.5 and is "better"; the gate budget is excluded. Run: python3 -I test_a8_analyze.py"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a8_analyze as B  # noqa: E402

BUDGETS = [1000, 2000, 4000, B.GATE_BUDGET]


def write(tmp):
    cli, prim = Path(tmp, "cli"), Path(tmp, "prim")
    cli.mkdir()
    rows = []
    for t in range(4):
        (prim / f"batch_{t:02d}").mkdir(parents=True)
        pr = []
        for q in range(20):
            for i, b in enumerate(BUDGETS):
                hit = [20, 26, 30, 30][i] if q % 2 else [22, 28, 30, 30][i]
                rows.append({"batch": t, "set": "test", "query": q, "budget": b, "scored": b // 2 if i < 3 else 10 ** 9,
                             "recall30": hit, "recall30_g1": hit})
                pr.append({"batch": t, "set": "test", "query": q, "budget": b, "policy": "mdn_code",
                           "scored_total": b, "recall30_g1": hit})
        (prim / f"batch_{t:02d}" / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in pr))
    (cli / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    return {"runs": [{"kind": "cli", "workload": "W2", "seed": 1, "arm": "CLI", "dir": str(cli)},
                     {"kind": "primary", "workload": "W2", "seed": 1, "arm": "E1", "dir": str(prim)}]}


with tempfile.TemporaryDirectory() as t:
    res = B.analyze(write(t), 200)
    (c,) = res["comparisons"]
    assert c["X"] == "CLI" and c["Y"] == "E1" and abs(c["R"] - 0.5) < 1e-9 and c["decision"] == "better", c
    data = B.load_cli(Path(t, "cli"), "test")
    assert B.GATE_BUDGET not in data[0]["budgets"]
print("ok test_a8_analyze")
