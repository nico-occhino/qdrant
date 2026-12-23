"""Tests for a11_topk.py on synthetic runs.    python3 -I test_a11_topk.py"""
import json
import math
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import a11_topk as K  # noqa: E402
import test_a14_1_cli as T  # noqa: E402

LAT = {"CLI": (4e6, [9, 20, 40]), "C-CLI": (2e6, [9, 30, 50]), "DLI-best": (3e6, [9, 10, 12]), "HNSW": (0.5e6, [9, 14, 16])}
with tempfile.TemporaryDirectory() as root:
    def runs(tag, spec):
        out = []
        for wl in ("W1", "W2"):
            for arm, (lat, mc) in spec.items():
                p = T.a11_part(root, f"{tag}-{wl}-{arm}", arm, range(4), mc, lat)
                out.append({"workload": wl, "arm": arm, "path": p, "admission": "A11 gates passed"})
        return {"runs": out}
    old = runs("old", LAT)
    rerun = runs("new", {"DLI-best": (1e6, [9, 100, 300])})      # faster search, other maintenance times
    new = {"runs": [r for r in old["runs"] if r["arm"] != "DLI-best"] + rerun["runs"]}
    e = K.equality(new, old, root)["W1"]
    assert e["rows"] == e["equal_both"] == 3 * 3 * 4 and e["relative_difference"] == 0 and not e["investigate_before_release"]
    # one changed work row in the rerun: counted, and the mean W moves by more than 1%
    f = Path(rerun["runs"][0]["path"].replace("$ROOT", root)) / "batch_01/rows.jsonl"
    keep = f.read_text()
    rows = [json.loads(x) for x in keep.splitlines()]
    next(r for r in rows if r["budget"] == T.BUDGETS[1])["scored_total"] += 400
    f.write_text("\n".join(map(json.dumps, rows)) + "\n")
    e = K.equality(new, old, root)["W1"]
    assert e["equal_work"] == e["rows"] - 1 and e["equal_recall_g1"] == e["rows"] and e["investigate_before_release"]
    f.write_text(keep)
    (cn, _), (co, bo) = K.C.part2(new, root), K.C.part2(old, root)
    cells, be = K.combine(cn, co)
    d = next(c for c in cells if (c["workload"], c["arm"]) == ("W1", "DLI-best"))
    assert math.isclose(d["SC_seconds"], 1e-3) and d["MC_seconds_per_batch"] == 11 and d["MC_rerun_seconds_per_batch"] == 200
    assert math.isclose(d["AC_seconds"]["1"], 1e-3 + 11 / 45000) and math.isclose(d["SC_superseded_seconds"], 3e-3)
    assert [b for b in be if "DLI-best" not in (b["X"], b["Y"])] == [b for b in bo if "DLI-best" not in (b["X"], b["Y"])]
    q = next(b for b in be if (b["workload"], b["X"], b["Y"]) == ("W1", "DLI-best", "HNSW"))   # 1e-3 + 11/(45000 q) = 5e-4 + 15/(45000 q)
    assert math.isclose(q["QF_star"], 4 / (45000 * 5e-4)) and q["reading"] == "DLI-best cheaper below QF*"
    bad = [dict(c) for c in cn]
    next(c for c in bad if c["arm"] == "HNSW")["SC_seconds"] *= 2
    try:
        K.combine(bad, co)
        raise SystemExit("a changed HNSW cell was accepted")
    except AssertionError:
        pass
print("a11_topk: OK")
