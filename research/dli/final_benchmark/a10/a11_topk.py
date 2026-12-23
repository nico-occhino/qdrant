"""A17 (PREREGISTRATION.md), after a11_analyze.py has run on the rerun list: the row-equality check and A14.1 part 2.

    a11_topk.py --new a11_inputs_topk.json(resolved) --old a11_inputs.json --root ROOT --out-equality E.json --out-a14 A.json

Equality (A17 rule 2, clarification 1): over the (batch, query, budget) rows of DLI-best, test panel, the share with the
same `scored_total` and `recall30_g1` in the original and the rerun; and mean W@0.90 of both (a difference above 1% must
be investigated before release).
A14.1 part 2 (clarification 3): DLI-best's SC comes from the rerun, its MC stays the released one; the rerun's MC is
reported beside it. `a14_1_cli.part2` is run unchanged on both lists; the other arms' cells must be identical in both. AC,
the translations and every break-even are recomputed from the combined cells with the same functions."""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import a14_1_cli as C  # noqa: E402
import a11_analyze as B  # noqa: E402

S = C.S


def arm(inputs, wl, root):
    return B.Arm("DLI-best", [e["path"].replace("$ROOT", root) for e in inputs["runs"]
                              if (e["workload"], e["arm"]) == (wl, "DLI-best")])


def equality(new, old, root):
    out = {}
    for wl in C.PROD_WORKLOADS:
        x, y = arm(new, wl, root), arm(old, wl, root)
        assert sorted(x.work) == sorted(y.work) and all(x.work[t]["budgets"] == y.work[t]["budgets"] for t in x.work)
        n = sum(d["work"].size for d in x.work.values())
        same = {k: [x.work[t][k] == y.work[t][k] for t in x.work] for k in ("work", "recall")}
        w = [a.describe(wl)["mean_W"] for a in (x, y)]
        out[wl] = {"rows": n, "equal_work": int(sum(m.sum() for m in same["work"])),
                   "equal_recall_g1": int(sum(m.sum() for m in same["recall"])),
                   "equal_both": int(sum((a & b).sum() for a, b in zip(same["work"], same["recall"]))),
                   "mean_W_rerun": w[0], "mean_W_original": w[1], "relative_difference": w[0] / w[1] - 1,
                   "investigate_before_release": bool(abs(w[0] / w[1] - 1) > 0.01)}
    return out


def combine(new_cells, old_cells):
    old = {(c["workload"], c["arm"]): c for c in old_cells}
    cells = {}
    for c in new_cells:
        key, was = (c["workload"], c["arm"]), old[(c["workload"], c["arm"])]
        if c["arm"] != "DLI-best":
            assert c == was, (key, "a cell without DLI-best changed")
        else:
            sc, mc = c["SC_seconds"], was["MC_seconds_per_batch"]
            c = {**c, "source": "SC: rerun (A17); MC: released A11 runs", "MC_seconds_per_batch": mc, "MC_per_part": was["MC_per_part"],
                 "MC_rerun_seconds_per_batch": c["MC_seconds_per_batch"], "MC_rerun_per_part": c["MC_per_part"],
                 "SC_superseded_seconds": was["SC_seconds"], "AC_seconds": {str(q): sc + mc / (q * S.I) for q in S.QF_GRID},
                 "translation": {"QPS_single_thread": 1 / sc, "IPS": S.I / mc,
                                 "DPS": (S.DELETES[c["workload"]] / mc) if S.DELETES[c["workload"]] else None}}
        cells[key] = c
    be = []
    for wl in C.PROD_WORKLOADS:
        for i, xa in enumerate(C.PROD_ARMS):
            for ya in C.PROD_ARMS[i + 1:]:
                x, y = ({"SC": cells[(wl, a)]["SC_seconds"], "MC": cells[(wl, a)]["MC_seconds_per_batch"]} for a in (xa, ya))
                q, label = C.break_even(x, y, xa)
                be.append({"workload": wl, "X": xa, "Y": ya, "QF_star": q, "reading": label})
    return list(cells.values()), be


def main():
    p = argparse.ArgumentParser()
    for x in ("new", "old", "root", "out-equality", "out-a14"):
        p.add_argument("--" + x, required=True)
    a = p.parse_args()
    new, old = (json.loads(Path(f).read_text()) for f in (a.new, a.old))
    Path(a.out_equality).write_text(json.dumps(equality(new, old, a.root), indent=1) + "\n")
    (cn, _), (co, bo) = C.part2(new, a.root), C.part2(old, a.root)
    cells, be = combine(cn, co)
    Path(a.out_a14).write_text(json.dumps({"a14_1": "PREREGISTRATION.md A14.1 with A17", "I": S.I, "QF_grid": S.QF_GRID,
        "production_path_cells": cells, "production_path_break_even": be, "recomputed_original_cells": co,
        "recomputed_original_break_even": bo}, indent=1) + "\n")


if __name__ == "__main__":
    main()
