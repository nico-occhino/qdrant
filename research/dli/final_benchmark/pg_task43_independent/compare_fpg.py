"""Compare the independent F-PG output (t43_independent.py) with the PostgreSQL side's FPG.json: 1e-9 relative on
every value, identical decisions. Comparisons are matched by (workload, set, X, Y, metric).
Usage: python3 -I compare_fpg.py FPG_independent.json FPG.json"""
import json
import sys

TOL = 1e-9


def main(mine_p, theirs_p):
    key = lambda r: (r["workload"], r["set"], r["X"], r["Y"], r["metric"])
    m = {key(r): r for r in json.load(open(mine_p))["results"]}
    t = {key(r): r for r in json.load(open(theirs_p))["comparisons"]}
    n, bad = 0, []

    def cmp(label, a, b):
        nonlocal n
        n += 1
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
            ok = a == b or abs(a - b) <= TOL * max(abs(a), abs(b))
        else:
            ok = a == b
        if not ok:
            bad.append((label, a, b))

    only_m, only_t = sorted(set(m) - set(t)), sorted(set(t) - set(m))
    for k in sorted(set(m) & set(t)):
        a, b = m[k], t[k]
        lab = "/".join(map(str, k)) + "/"
        cmp(lab + "decision", a["decision"], b["decision"])
        cmp(lab + "decision_before_bound_rule", a.get("decision_before_bound_rule"), b.get("decision_before_bound_rule"))
        if a.get("R") is None and b.get("R") is None:
            continue
        cmp(lab + "R", a.get("R"), b.get("R"))
        for c in ("ci95", "ci_bonferroni"):
            for i in (0, 1):
                cmp(lab + f"{c}[{i}]", (a.get(c) or [None, None])[i], (b.get(c) or [None, None])[i])
        cmp(lab + "attained", a.get("attained_both"), b.get("attained"))
        cmp(lab + "batches", a.get("batches"), b.get("batches"))
        ub = a.get("upper_bound_batches") or {"A": [], "B": []}
        cmp(lab + "upper_x", sorted(ub["A"]), sorted(b.get("upper_bound_x") or []))
        cmp(lab + "upper_y", sorted(ub["B"]), sorted(b.get("upper_bound_y") or []))
        cmp(lab + "rejected", a.get("resamples_not_reached"), b.get("resamples_rejected"))
        for bt in sorted(set(a.get("per_batch") or {}) | set(b.get("per_batch") or {}), key=int):
            for s in ("X", "Y"):
                cmp(lab + f"b{bt}/{s}", (a["per_batch"].get(bt) or {}).get(s), (b["per_batch"].get(bt) or {}).get(s))
        ia, ib = a.get("index_only"), b.get("index_only")
        if ia or ib:
            cmp(lab + "index_only/R", (ia or {}).get("R"), (ib or {}).get("R"))
            for i in (0, 1):
                cmp(lab + f"index_only/ci95[{i}]", ((ia or {}).get("ci95") or [None, None])[i], ((ib or {}).get("ci95") or [None, None])[i])
    by_fam = {}
    for lab, _, _ in bad:
        k = tuple(lab.split("/")[:5])
        f = m[k]["family"] if k in m else "?"
        fld = lab.split("/", 5)[5]
        fld = "per_batch" if fld.startswith("b") and "/" in fld else fld.split("[")[0]
        by_fam.setdefault(f, {}).setdefault(fld, 0)
        by_fam[f][fld] += 1
    print(json.dumps({"mine": len(m), "theirs": len(t), "matched": len(set(m) & set(t)), "values": n,
                      "disagreements": len(bad), "by_family_and_field": by_fam, "first": bad[:6],
                      "only_mine": only_m, "only_theirs": only_t}, indent=1, default=str))
    return 0 if not bad and not only_m and not only_t else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
