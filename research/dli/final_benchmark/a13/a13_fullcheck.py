#!/usr/bin/env python3
"""Full-search known answer on a saved A13 state, and miss attribution on finished windows (A13 E-18; DRAFT A13.16).

    a13_fullcheck.py full --run FULL_DIR --ref WINDOW/run/batch_20 --plan plan.json --batch 20 --policy P [--control DIR] --out OUT.json
    a13_fullcheck.py attribution --batch-dir WINDOW/run/batch_NN --plan plan.json --batch NN --policy P --out OUT.json

full: FULL_DIR holds a `dli_65k_selection_frontier` replay of the saved state at the window's last budget and at a budget of at
least twice the live count. Passes iff (1) the topology (uuid, level, live count, bucket sizes) equals the window's and its
live count is the plan's; (2) at the last budget every test query scored every live point; (3) mean G1 recall there
is >= 0.999 (section 6 gate 4, as written); (4) the rows at the window's last budget equal the window's rows in every field but the
time, so the state is the one that was measured. With --control (DLI-best): (5) section 6 gate 5, `proportional_native` and the offline
`proportional` control score the same number of vectors in every row.
attribution: every lost G1 neighbour must be accounted for: in each row, 30 - recall30_g1 <= source-gold neighbours whose bucket was not
searched + source-gold ids of that query outside its G1 tie set (the harness attributes misses on the source gold)."""
import argparse
import json
import struct
import sys
from pathlib import Path

KNOWN, TOP = 0.999, 30


def rows(d, policy=None):
    out = {}
    for ln in open(Path(d) / "rows.jsonl"):
        r = json.loads(ln)
        if r["set"] == "test" and policy in (None, r["policy"]):
            key = (r["policy"], r["budget"], r["query"])
            assert key not in out, f"duplicate row {key}"
            out[key] = r
    return out


def topology(d):
    t = json.loads((Path(d) / "topology.json").read_text())
    return t["total_live"], sorted((m["uuid"], m["level"], m["live"], m["bucket_sizes"]) for m in t["members"])


def no_time(r):
    return {k: v for k, v in r.items() if k != "elapsed_ns"}


def full(run, ref, plan, batch, policy, control=None):
    meta = plan["batches"][batch]
    n, live = meta["sets"]["test"]["n"], meta["live_count"]
    a, b = rows(run, policy), rows(ref, policy)
    top, last = max(k[1] for k in a), max(k[1] for k in b)
    at = [a.get((policy, top, q)) for q in range(n)]
    present = None not in at
    g1 = sum(r["recall30_g1"] for r in at) / (TOP * n) if present else None
    same = [q for q in range(n) if (policy, last, q) in a and (policy, last, q) in b
            and no_time(a[policy, last, q]) == no_time(b[policy, last, q])]
    tr, tw = topology(run), topology(ref)
    c = {"topology equals the window's": tr == tw, "live count is the plan's": tr[0] == live,
         "budget at least twice the live count": top >= 2 * live,
         "every query scored every live point": present and all(r["scored_total"] == live for r in at),
         "known answer >= 0.999 at full search": present and g1 >= KNOWN,
         "window's last-budget rows reproduced": len(same) == n}
    out = {"policy": policy, "batch": batch, "live": live, "full_budget": top, "window_last_budget": last, "recall30_g1_full": g1,
           "queries_below_30": sum(r["recall30_g1"] < TOP for r in at) if present else None, "rows_reproduced": len(same)}
    if control is not None:
        k = rows(control)
        native = {x[1:]: r for x, r in k.items() if x[0] == "proportional_native"}
        offline = {x[1:]: r for x, r in k.items() if x[0] == "proportional"}
        grid = {x[1] for x in b}
        diff = [x for x in native if x not in offline or native[x]["scored_total"] != offline[x]["scored_total"]]
        c["native equals control in every row (gate 5)"] = (
            not diff and set(native) == set(offline) == {(g, q) for g in grid for q in range(n)})
        out |= {"control_rows": len(native), "control_differences": len(diff)}
    return out | {"checks": c, "pass": all(c.values())}


def attribution(batch_dir, plan, plan_dir, batch, policy):
    s = plan["batches"][batch]["sets"]["test"]
    u64 = lambda f: (lambda b: struct.unpack(f"<{len(b) // 8}Q", b))((Path(plan_dir) / f).read_bytes())
    gold, tie, off, n = u64(s["gold"]), u64(s["tie"]), u64(s["tie_offsets"]), s["n"]
    outside = [len(set(gold[q * TOP:(q + 1) * TOP]) - set(tie[off[q]:off[q + 1]])) for q in range(n)]
    r = rows(batch_dir, policy)
    short, unexplained = 0, []
    for (_, budget, q), x in r.items():
        loss = TOP - x["recall30_g1"]
        short += loss > 0
        if loss > x["miss_bucket_unselected"] + x["miss_plain_unselected"] + outside[q]:
            unexplained.append([budget, q])
    complete = len(r) == n * len({k[1] for k in r}) > 0
    reached = {}     # queries whose whole source gold was searched at some budget: recall at the largest such budget
    for (_, budget, q), x in sorted(r.items()):
        if x["miss_bucket_unselected"] + x["miss_plain_unselected"] == 0:
            reached[q] = x["recall30_g1"]
    return {"policy": policy, "batch": batch, "rows": len(r), "rows_short_of_30": short, "unexplained": unexplained,
            "source_gold_ids_outside_ties": sum(outside), "queries_with_all_source_gold_searched": len(reached),
            "of_these_recall_30_of_30": sum(v == TOP for v in reached.values()), "pass": complete and not unexplained}


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    f, g = sub.add_parser("full"), sub.add_parser("attribution")
    f.add_argument("--run", required=True)
    f.add_argument("--ref", required=True)
    f.add_argument("--control")
    g.add_argument("--batch-dir", required=True)
    for q in (f, g):
        for x in ("plan", "policy", "out"):
            q.add_argument("--" + x, required=True)
        q.add_argument("--batch", type=int, required=True)
    a = p.parse_args()
    plan = json.loads(Path(a.plan).read_text())
    res = full(a.run, a.ref, plan, a.batch, a.policy, a.control) if a.cmd == "full" else \
        attribution(a.batch_dir, plan, Path(a.plan).parent, a.batch, a.policy)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
