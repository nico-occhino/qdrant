"""A11 gates (PREREGISTRATION.md §A11) for one (workload, arm[, query range]) job.

    a11_gates.py --run RUN_DIR --plan PLAN_JSON --arm CLI|C-CLI|DLI-best|HNSW --set test [--queries lo:hi]
                 [--a8 A8_RUN_DIR] --out G.json

Gates: ledger (live count and live-set sha256 per batch equal the plan's), completeness (every query of the range has a
work row and a timed row at every knob), known answer (per batch, mean G1 recall >= 0.999 at the exhaustive knob; for
HNSW at Qdrant's exact search). Timed answers equal to the work rows are asserted in the harness.
Reported, not gated (CLI arms): the share of (batch, query, budget) rows whose work and recall equal A8's Stage B rows.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

TOP = 30
KNOWN = 0.999
POLICY = {"CLI": "cli_budget", "C-CLI": "cli_budget", "DLI-best": "dli_collection", "HNSW": "hnsw_collection"}


def read(path):
    return [json.loads(line) for line in open(path)] if Path(path).exists() else []


def gates(run, plan, arm, set_name, queries=None, a8=None):
    run = Path(run)
    policy = POLICY[arm]
    exact_policy = "hnsw_exact_collection" if arm == "HNSW" else policy
    log = read(run / "batches.jsonl")
    g = {"batches_logged": len(log)}
    g["ledger"] = len(log) == len(plan["batches"]) and all(
        x["live"] == m["live_count"] and x["live_sha256"] == m["live_sha256"] for x, m in zip(log, plan["batches"]))
    lo, hi = queries or (0, 10 ** 9)
    missing, known, known_fail = [], [], []
    for meta in plan["batches"]:
        b = meta["index"]
        n = meta["sets"][set_name]["n"]
        want_q = set(range(lo, min(hi, n)))
        rows = [r for r in read(run / f"batch_{b:02d}" / "rows.jsonl") if r["set"] == set_name]
        timed = [r for r in read(run / f"batch_{b:02d}" / "timed_rows.jsonl") if r["set"] == set_name]
        knobs = sorted({r["budget"] for r in rows if r["policy"] == policy})
        for name, rs in (("rows", rows), ("timed", timed)):
            got = collections.defaultdict(set)
            for r in rs:
                if r["policy"] == policy:
                    got[r["budget"]].add(r["query"])
            if not knobs or any(got[k] != want_q for k in knobs):
                missing.append([b, name])
        top_knob = 0 if arm == "HNSW" else (max(knobs) if knobs else None)
        ex = [r["recall30_g1"] / TOP for r in rows if r["policy"] == exact_policy and r["budget"] == top_knob]
        if len(ex) != len(want_q):
            missing.append([b, "known_answer_rows"])
            continue
        m = sum(ex) / len(ex)
        known.append(m)
        if m < KNOWN:
            known_fail.append([b, m])
    g["completeness"] = not missing
    g["missing"] = missing[:20]
    g["known_answer"] = bool(known) and not known_fail
    g["known_answer_min"] = min(known) if known else None
    g["known_answer_failures"] = known_fail
    g["pass"] = g["ledger"] and g["completeness"] and g["known_answer"]
    if a8 is not None:
        ref = {}
        for r in read(Path(a8) / "rows.jsonl"):
            if r["set"] == set_name:
                ref[(r["batch"], r["query"], r["budget"])] = (r["scored"], r["recall30_g1"])
        mine = {}
        for meta in plan["batches"]:
            b = meta["index"]
            for r in read(run / f"batch_{b:02d}" / "rows.jsonl"):
                if r["set"] == set_name and r["policy"] == policy:
                    mine[(b, r["query"], r["budget"])] = (r["scored_total"], r["recall30_g1"])
        shared = [k for k in mine if k in ref]
        g["a8_reported"] = {"shared_rows": len(shared), "equal_rows": sum(mine[k] == ref[k] for k in shared),
                            "equal_work": sum(mine[k][0] == ref[k][0] for k in shared),
                            "equal_recall": sum(mine[k][1] == ref[k][1] for k in shared)}
    return g


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--plan", required=True)
    p.add_argument("--arm", required=True, choices=sorted(POLICY))
    p.add_argument("--set", default="test")
    p.add_argument("--queries")
    p.add_argument("--a8")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    q = tuple(int(x) for x in a.queries.split(":")) if a.queries else None
    g = gates(a.run, json.loads(Path(a.plan).read_text()), a.arm, a.set, q, a.a8)
    Path(a.out).write_text(json.dumps(g, indent=1))
    print(json.dumps({k: v for k, v in g.items() if not isinstance(v, list)}))
    sys.exit(0 if g["pass"] else 1)


if __name__ == "__main__":
    main()
