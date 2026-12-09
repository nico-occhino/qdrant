"""Compare the independent D-PG output (t43_independent.py) with the PostgreSQL side's DPG.json: 1e-9 relative on
every value, identical decisions. Usage: python3 -I compare_dpg.py DPG_independent.json DPG.json"""
import json
import sys

TOL = 1e-9


def main(mine_p, theirs_p):
    m = {(r["X"], r["Y"], r["metric"]): r for r in json.load(open(mine_p))["results"]}
    t = {(r["X"], r["Y"], r["metric"]): r for r in json.load(open(theirs_p))["comparisons"]}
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

    for key in sorted(set(m) | set(t)):
        lab = "%s/%s/%s/" % key
        if key not in m or key not in t:
            bad.append((lab + "missing", key in m, key in t))
            continue
        a, b = m[key], t[key]
        cmp(lab + "decision", a["decision"], b.get("decision"))
        if a.get("R") is None and b.get("R") is None:
            continue
        cmp(lab + "R", a["R"], b["R"])
        for c in ("ci95", "ci_bonferroni"):
            for i in (0, 1):
                cmp(lab + f"{c}[{i}]", (a.get(c) or [None, None])[i], (b.get(c) or [None, None])[i])
        cmp(lab + "attained", a["attained_both"], b["attained"])
        cmp(lab + "batches", a["batches"], b["batches"])
        cmp(lab + "upper_x", sorted(a["upper_bound_batches"]["A"]), sorted(b["upper_bound_x"]))
        cmp(lab + "upper_y", sorted(a["upper_bound_batches"]["B"]), sorted(b["upper_bound_y"]))
        cmp(lab + "rejected", a.get("resamples_not_reached"), b.get("resamples_rejected"))
        for bt in sorted(set(a["per_batch"]) | set(b["per_batch"]), key=int):
            for s in ("X", "Y"):
                cmp(lab + f"b{bt}/{s}", a["per_batch"].get(bt, {}).get(s), b["per_batch"].get(bt, {}).get(s))
    dec = {}
    for r in t.values():
        dec[r["decision"]] = dec.get(r["decision"], 0) + 1
    print(json.dumps({"comparisons": len(t), "values": n, "disagreements": len(bad), "first": bad[:12],
                      "their_decisions": dec}, indent=1))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
