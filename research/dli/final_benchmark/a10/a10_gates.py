"""A10.1 gates for one filtered run (PREREGISTRATION.md A10.1 item 4 and A10.4: "Gates as §6 per job, plus the
A10.1 filtered known answer").

    a10_gates.py --run RUN_DIR --plan PLAN_JSON --workload W1 --arm E1|DLI-best|S-LMI4|HNSW|CLI|C-CLI --sets a,b,... --out G.json

The primary gates (`analyze_final.gates`) run unchanged, on rows loaded by `load_rows_keff`: G1 recall of a query is
recall30_g1 / k_eff (A10.1: k_eff = min(30, live matches)), and a batch whose filter has no live match (k_eff = 0)
carries no recall and is left out of the recall-based gates. Added:
  * completeness over every evaluated (batch, set): rows for every query and knob, k_eff in the rows = the plan's;
  * the filtered known answer at the exhaustive knob, per batch and set, recall = 1 for every query (k_eff > 0);
  * payload indexes: every recorded segment lists both `r` and `rc` as indexed.
A10.8 (frozen 2026-12-02): on a filtered set with s < 1, a batch-mean work drop left by the primary gate is accepted
as a filtered plan transition when every query whose work falls on that step either switched toward the exact plan
at the higher knob or widened at the lower one (`transition_reason`); accepted drops are listed in
`filtered_transition_points`, the others stay in `non_monotone_points` and fail the gate.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import analyze_final as A  # noqa: E402

GATE_ARM = {"S-LMI4": "S-LMI"}
# A14.4 (frozen 2026-12-06): the CLI arms' rows carry policy `cli_budget` (collection-level CLI). Registered here, as
# this module already redirects `A.load_rows`; analyze_final.py itself is unchanged.
A.ARM_POLICY.setdefault("CLI", "cli_budget")
A.ARM_POLICY.setdefault("C-CLI", "cli_budget")
# (batch, set) -> the plan's k_eff. Timed rows (timed_rows.jsonl) do not carry k_eff; it is a property of the plan.
PLAN_KEFF = {}


def load_rows_keff(run_dir, name, policy, panel):
    """As analyze_final.load_rows, with recall = recall30_g1 / k_eff; batches with k_eff = 0 are dropped.
    k_eff comes from the row, else from the plan (PLAN_KEFF, set by `gates`), else 30."""
    out = {}
    for f in sorted(Path(run_dir).glob(f"batch_*/{name}")):
        t = int(f.parent.name.split("_")[1])
        cells = defaultdict(dict)
        for line in open(f):
            r = json.loads(line)
            if r["policy"] == policy and r["set"] == panel:
                cells[r["budget"]][r["query"]] = r
        if not cells:
            continue
        budgets = sorted(cells)
        queries = sorted(cells[budgets[0]])
        for b in budgets:
            assert sorted(cells[b]) == queries, (f, b, "incomplete query set")
        default = PLAN_KEFF.get((t, panel), A.K)
        keff = {cells[b][q].get("k_eff", default) for b in budgets for q in queries}
        assert len(keff) == 1, (f, panel, "k_eff differs within a batch", keff)
        k = keff.pop()
        if k == 0:
            continue
        g1 = np.array([[cells[b][q]["recall30_g1"] for b in budgets] for q in queries], dtype=float)
        out[t] = {"budgets": budgets, "recall": g1 / k, "k_eff": k,
                  "work": np.array([[cells[b][q].get("scored_total", np.nan) for b in budgets] for q in queries],
                                   dtype=float),
                  "latency": np.array([[cells[b][q].get("elapsed_ns", np.nan) for b in budgets] for q in queries],
                                      dtype=float)}
    return out


def exact_share(row):
    """A10.8: the query's exact-plan share. S-LMI: filtered_exact_plans; DLI: exact members per widening step."""
    if "filtered_route" in row:
        f = row["filtered_route"]
        return f["exact_members"] / (f["widenings"] + 1)
    return row.get("filtered_exact_plans")


def widened(row):
    if "filtered_route" in row:
        return row["filtered_route"]["widenings"] > 0
    return row.get("widened", 0) > 0


def transition_reason(lo, hi):
    """Why a query's work falls from knob lo to knob hi (A10.8), or None if neither condition holds."""
    a, b = exact_share(lo), exact_share(hi)
    if a is not None and b is not None and b > a:
        return "plan_switch"
    if widened(lo):
        return "widening_restart"
    return None


def filtered_transitions(run_dir, plan, policy, points):
    """Split the primary gate's non-monotone points into A10.8 transitions and the rest."""
    accepted, rest = [], []
    for pt in points:
        e = plan["batches"][pt["batch"]]["sets"].get(pt["panel"], {})
        if "filter" not in e or e.get("selectivity", 1) >= 1:
            rest.append(pt)
            continue
        lo_b, hi_b = pt["knobs"]
        rows = defaultdict(dict)
        for line in open(Path(run_dir) / f"batch_{pt['batch']:02d}" / "rows.jsonl"):
            r = json.loads(line)
            if r["set"] == pt["panel"] and r["policy"] == policy and r["budget"] in (lo_b, hi_b):
                rows[r["query"]][r["budget"]] = r
        counts = defaultdict(int)
        for q, d in rows.items():
            if d[lo_b]["scored_total"] > d[hi_b]["scored_total"]:
                counts[transition_reason(d[lo_b], d[hi_b])] += 1
        if counts and None not in counts:
            accepted.append({**pt, "queries": dict(counts)})
        else:
            rest.append({**pt, "unexplained_queries": counts.get(None, 0)})
    return accepted, rest


def gates(run_dir, plan_path, workload, arm, sets, queries=None):
    """`queries` = (lo, hi): a query-range part (A14.4); completeness then expects exactly the range's queries."""
    plan = json.loads(Path(plan_path).read_text())
    PLAN_KEFF.clear()
    PLAN_KEFF.update({(m["index"], s): m["sets"][s]["k_eff"] for m in plan["batches"] for s in sets})
    A.load_rows = load_rows_keff  # the primary gates read rows through this module-level name
    g = A.gates({"workload": workload, "seed": plan["seed"], "arm": GATE_ARM.get(arm, arm), "dir": str(run_dir),
                 "plan": str(plan_path)}, sets)
    policy = A.ARM_POLICY[GATE_ARM.get(arm, arm)]
    accepted, rest = filtered_transitions(run_dir, plan, policy, g["non_monotone_points"])
    g["filtered_transition_points"] = accepted
    g["non_monotone_points"] = rest
    g["monotone_work"] = not rest
    missing, keff_bad, known_fail, known_checked = [], 0, 0, 0
    for meta in plan["batches"]:
        b = meta["index"]
        f = Path(run_dir) / f"batch_{b:02d}" / "rows.jsonl"
        got = defaultdict(dict)
        if f.exists():
            for line in open(f):
                r = json.loads(line)
                if r["set"] in sets:
                    got[(r["set"], r["policy"], r["budget"])][r["query"]] = r
        for s in sets:
            e = meta["sets"][s]
            keys = [k for k in got if k[0] == s and k[1] == policy]
            want = set(range(*queries)) if queries else set(range(e["n"]))
            if not keys or any(set(got[k]) != want for k in keys):
                missing.append([b, s])
                continue
            keff_bad += sum(r["k_eff"] != e["k_eff"] for k in keys for r in got[k].values())
            ex = [k for k in got if k[0] == s and k[1] == "hnsw_exact"] if arm == "HNSW" else [max(keys, key=lambda k: k[2])]
            for k in ex:
                for r in got[k].values():
                    known_checked += 1
                    known_fail += int(r["recall30_g1"] != e["k_eff"])
    unindexed = 0
    for rec in (json.loads(x) for x in open(Path(run_dir) / "batches.jsonl")):
        unindexed += sum(not {"r", "rc"} <= set(s.get("indexed_payload", [])) for s in rec["segments"])
    g["completeness"] = not missing and g["ledger"]
    g["a10_missing_batch_sets"] = missing
    g["a10_k_eff_consistent"] = keff_bad == 0
    g["a10_known_answer_checked"] = known_checked
    g["a10_known_answer"] = known_checked > 0 and known_fail == 0
    g["a10_known_answer_failures"] = known_fail
    g["a10_payload_indexed"] = unindexed == 0
    g["a10_unindexed_segment_records"] = unindexed
    g["pass"] = all(v for k, v in g.items() if isinstance(v, bool) and k != "pass")
    return g


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--plan", required=True)
    p.add_argument("--workload", required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--sets", required=True)
    p.add_argument("--queries", default=None, help="lo:hi, a query-range part (A14.4)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    q = tuple(int(x) for x in a.queries.split(":")) if a.queries else None
    g = gates(a.run, a.plan, a.workload, a.arm, a.sets.split(","), q)
    Path(a.out).write_text(json.dumps(g, indent=1))
    print(json.dumps({k: v for k, v in g.items() if not isinstance(v, list)}))
    sys.exit(0 if g["pass"] else 1)


if __name__ == "__main__":
    main()
