"""Known-answer test for compare_stage_ab.py. Three batches; budgets 1,000 / 50,000 plus the gate budget.

A: G1 recall 0.8 then 1.0 at 50K; W@0.90 = 1,000 + 0.5 · 49,000 = 25,500.
B identical to A: every criterion passes (ratio 1.0, paths 2 of 2).
B (bad): R50K = 0.9, so |Δ| = 0.1 fails criterion 1, and a reload is false, which fails criterion 4.
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_stage_ab as C  # noqa: E402


def run(root, name, r1, r2, reload=True):
    d = root / name
    d.mkdir()
    rows = []
    for t in range(3):
        for q in (0, 1):
            for b, r in ((1000, r1), (50000, r2), (2_000_000, 1.0)):
                rows.append(json.dumps({"batch": t, "set": "val", "query": q, "budget": b, "scored": min(b, 60000),
                                        "recall30": 0, "recall30_g1": round(r * 30)}))
    (d / "rows.jsonl").write_text("\n".join(rows) + "\n")
    recs = [{"batch": t, "buckets": 100, "maintenance": {"path": "split"},
             "reload_identical": (reload if t == 1 else None)} for t in range(3)]
    (d / "batches.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    return str(d)


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    a = run(root, "a", 0.8, 1.0)
    same = C.compare(a, run(root, "d", 0.8, 1.0), "val")
    assert same["pass"] and same["c2_w090_ratio_b_over_a"] == 1.0 and same["c3_path_agreement"] == [2, 2], same
    bad = C.compare(a, run(root, "c", 0.8, 0.9, reload=False), "val")
    assert not bad["c1_pass"] and abs(bad["c1_delta_r50k_max"] - 0.1) < 1e-9 and not bad["c4_pass"], bad
    assert not bad["pass"]
print("compare_stage_ab known-answer test: OK")
