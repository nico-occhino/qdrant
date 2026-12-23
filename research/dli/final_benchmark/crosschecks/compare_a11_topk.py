"""Compare this side's A11 and A14.1 rerun outputs with the PostgreSQL side's (A9.6d: 1e-9 relative, equal labels).

    compare_a11_topk.py --mine derived/a11_topk --pg-a11 a11_topk_independent.json --pg-a14 a14_1_topk_independent.json
"""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser()
for x in ("mine", "pg-a11", "pg-a14"):
    p.add_argument("--" + x, required=True)
a = p.parse_args()
load = lambda f: json.loads(Path(f).read_text())  # noqa: E731
m, eq, m14 = (load(f"{a.mine}/{n}.json") for n in ("A11_topk", "equality", "A14_1_topk"))
g, g14 = load(a.pg_a11), load(a.pg_a14)
n, worst, bad = 0, 0.0, []


def num(name, x, y):
    global n, worst
    n += 1
    r = 0.0 if x == y else abs(x - y) / max(abs(x), abs(y))
    worst = max(worst, r)
    if r > 1e-9:
        bad.append((name, x, y))


def same(name, x, y):
    global n
    n += 1
    if x != y:
        bad.append((name, x, y))


assert len(m["comparisons"]) == len(g["ratios"]) == 10 and set(m["arms"]) == set(g["arms"])
for r in m["comparisons"]:
    k = f"{r['workload']}/{r['X']}/{r['Y']}"
    q = g["ratios"][k]
    num(k, r["R"], q["R"])
    for f in ("ci95", "ci_bonferroni"):
        for x, y in zip(r[f], q[f], strict=True):
            num(k + f, x, y)
    same(k + "attained", r["attained_both"], q["attained"])
    for t, v in r["per_batch"].items():
        for side in "XY":
            b = g["arms"][f"{r['workload']}/{r[side]}"]["per_batch"][t]
            num(f"{k} t={t} {side}", v[side], next(y for z, y in b.items() if "latency" in z))
for k, v in m["arms"].items():
    for f in ("mean_W", "mean_latency_ns"):
        num(k + f, v[f], g["arms"][k][f])
for wl, v in eq.items():
    q = g["row_equality"][f"{wl}/DLI-best"]
    for f, h in (("rows",) * 2, ("equal_work",) * 2, ("equal_recall_g1", "equal_recall"), ("equal_both",) * 2):
        same(wl + f, v[f], q[h])
for c in m14["production_path_cells"]:
    k = f"{c['workload']}/{c['arm']}"
    q = g14["cells"][k]
    num(k + "SC", c["SC_seconds"], q["SC"])
    num(k + "MC", c["MC_seconds_per_batch"], q["MC"])
    num(k + "QPS", c["translation"]["QPS_single_thread"], q["QPS"])
    for f, x in c["AC_seconds"].items():
        num(k + "AC" + f, x, q["AC"][f])
    if c["arm"] == "DLI-best":
        num(k + "MC rerun", c["MC_rerun_seconds_per_batch"], g14["dli_best_rerun_MC"][k])
be = {(b["workload"], b["X"], b["Y"]): b for b in g14["break_even"]}
assert len(be) == len(m14["production_path_break_even"]) == 12
for b in m14["production_path_break_even"]:
    q = be[b["workload"], b["X"], b["Y"]]
    # Labels: the other side writes the arm's name before "never cheaper" / "always cheaper"; the reading is the same.
    mine = b["reading"] if b["reading"].startswith(b["X"]) else f"{b['X']} {b['reading']}"
    same(str(b) + "reading", mine, q["reading"])
    same(str(b) + "none", b["QF_star"] is None, q["qf_star"] is None)
    if b["QF_star"] is not None:
        num(str(b), b["QF_star"], q["qf_star"])
print(json.dumps({"checks": n, "largest_relative_difference": worst, "mismatches": bad, "agree": not bad}, indent=1))
