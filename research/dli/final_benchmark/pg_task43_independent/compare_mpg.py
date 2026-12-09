"""Compare the independent M-PG output (t43_independent.py) with the PostgreSQL side's MPG.json: 1e-9 relative on
every value, identical flags. Usage: python3 -I compare_mpg.py MPG_independent.json MPG.json"""
import json
import sys

TOL = 1e-9


def main(mine_p, theirs_p):
    m = json.load(open(mine_p))["results"]
    t = json.load(open(theirs_p))
    n, bad = 0, []

    def cmp(label, a, b):
        nonlocal n
        n += 1
        if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
            ok = a == b
        else:
            ok = abs(a - b) <= TOL * max(abs(a), abs(b), 1e-300) or a == b
        if not ok:
            bad.append((label, a, b))

    cmp("B", m["B_bytes"], t["B_bytes"])
    for r in m["base"]:
        tb = t["base_runs"][r["arm"]]
        cmp(f"base/{r['arm']}/anon", max(x["cgroup_peak"]["anonymous"] for x in r["recorded"]), tb["anonymous_peak"])
        cmp(f"base/{r['arm']}/shared", max(x["cgroup_peak"]["shared"] for x in r["recorded"]), tb["shared_peak"])
    for b in m["builds"]:
        tb = t["builds"][b["arm"]]
        cmp(f"build/{b['arm']}/F", b["F_bytes"], tb["F_bytes"])
        cmp(f"build/{b['arm']}/knob", b["knob"]["budget"], tb["knob"])
        cmp(f"build/{b['arm']}/knob_recall", b["knob"]["mean_recall_g1"], tb["knob_recall"])
        for f in ("1", "0.5", "0.25"):
            mk = {"1": "1.0"}.get(f, f)
            cmp(f"build/{b['arm']}/budget{f}", b["budgets_mib"][mk], tb["budgets_mib"][f])
    tev = {(e["arm"], float(e["f"]), e["pass"]): e for e in t["evaluations"]}
    seen = set()
    for e in m["evals"]:
        rec = {x["pass"]: x for x in e["recorded"]}
        for p in e["passes"]:
            key = (e["arm"], float(e["f"]), p["pass"])
            seen.add(key)
            te = tev[key]
            lab = "eval/%s/f%s/p%d/" % key
            cmp(lab + "queries", p["queries"], te["queries"])
            cmp(lab + "recall", p["mean_recall_g1"], te["recall"])
            cmp(lab + "p50", p["p50_client_ms"], te["p50_ms"])
            cmp(lab + "p95", p["p95_client_ms"], te["p95_ms"])
            cmp(lab + "consistent", e["consistent"], te["consistent"])
            cmp(lab + "budget_mib", e["cap"]["budget_bytes"] // 2 ** 20, te["budget_mib"])
            cmp(lab + "limit", e["cap"]["limit_bytes"], te["limit"])
            cmp(lab + "major_faults", rec[p["pass"]]["server_major_faults"], te["major_faults"])
            cmp(lab + "read_bytes", rec[p["pass"]]["server_read_bytes"], te["read_bytes"])
            for k, v in te["cgroup_peak"].items():
                cmp(lab + "peak_" + k, rec[p["pass"]]["cgroup_peak"][k], v)
    missing = set(tev) - seen
    flags = {"admitted": m["admitted"], "all_consistent": all(e["consistent"] for e in m["evals"]),
             "all_caps_enforced": all(e["cap_enforced"] for e in m["evals"]),
             "all_budgets_match_list": all(e["budget_matches_list"] for e in m["evals"]),
             "base_knobs_equal_builds": all(r["knob_equals_build"] for r in m["base"])}
    print(json.dumps({"compared": n, "disagreements": len(bad), "first": bad[:10],
                      "theirs_not_in_mine": sorted(map(str, missing)), "my_flags": flags}, indent=1))
    return 0 if not bad and not missing and all(flags.values()) else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
