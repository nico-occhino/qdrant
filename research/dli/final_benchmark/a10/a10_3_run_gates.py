"""A10.3 main-run gates (PREREGISTRATION.md A10.3, §6) for one (arm, S[, query range]) job of the server driver.

    a10_3_run_gates.py --run RUN_DIR --plan PLAN_JSON --arm DLI-best|HNSW|CLI|C-CLI [--set test] [--queries lo:hi] --out G.json

CLI and C-CLI (A14.3): known answer at the largest budget, as DLI-best; no route check applies (no fallbacks logged).

* ledger: one log line per plan batch, live count and live-set sha256 equal to the plan's (the driver also asserts it);
* completeness: every query of the range has a work row and a timed row at every knob (and the exact row for HNSW);
* known answer: per batch, mean G1 recall >= 0.999 at the exhaustive knob (DLI-best: the largest budget; HNSW: Qdrant's
  exact search, policy `server_hnsw_exact`);
* work recorded: for the learned/graph rows, `scored_total` > 0 in every row (a zero means the counter did not reach the
  response, as in A11's HNSW rows);
* DLI-best only: no query left the learned route except `no_learned_member` / `no_learned_bucket` (asserted by the
  driver, re-checked from the log).
Timed answers equal to the work rows are asserted by the driver.
"""
import argparse
import collections
import json
from pathlib import Path

TOP = 30
KNOWN = 0.999
POLICY = {"DLI-best": "server", "HNSW": "server_hnsw", "CLI": "server_cli", "C-CLI": "server_cli"}  # CLI: A14.3
EXACT = {"DLI-best": None, "HNSW": "server_hnsw_exact", "CLI": None, "C-CLI": None}
ALLOWED_FALLBACKS = {"no_learned_member", "no_learned_bucket"}


def read(path):
    return [json.loads(line) for line in open(path)] if Path(path).exists() else []


def gates(run, plan, arm, set_name="test", queries=None, batches=None):
    """`batches` = (lo, hi): the evaluated batch range of a part (default all). The ledger always covers every logged
    batch from 0: a resumed part replays batches 0..lo-1 (logged, not evaluated); a part cut short logs 0..hi-1."""
    run = Path(run)
    log = read(run / "batches.jsonl")
    blo, bhi = batches or (0, len(plan["batches"]))
    g = {"batches_logged": len(log), "evaluated_batches": [blo, bhi]}
    g["ledger"] = len(log) == bhi and all(
        x["live"] == m["live_count"] and x["live_sha256"] == m["live_sha256"] for x, m in zip(log, plan["batches"]))
    lo, hi = queries or (0, 10 ** 9)
    missing, known, known_fail, zero_work = [], [], [], 0
    for meta in plan["batches"]:
        b = meta["index"]
        if not blo <= b < bhi:
            if (run / f"batch_{b:02d}" / "rows.jsonl").exists():
                if b == bhi and len(log) == bhi:
                    # The batch the run was killed in: rows partly written, never logged; not admitted (the
                    # analysis reads only the part's batch range) and recorded.
                    g["incomplete_batch_excluded"] = b
                else:
                    missing.append([b, "rows outside the evaluated range"])
            continue
        want = set(range(lo, min(hi, meta["sets"][set_name]["n"])))
        rows = [r for r in read(run / f"batch_{b:02d}" / "rows.jsonl") if r["set"] == set_name]
        timed = [r for r in read(run / f"batch_{b:02d}" / "timed_rows.jsonl") if r["set"] == set_name]
        knobs = sorted({(r["policy"], r["budget"]) for r in rows})
        for name, rs in (("rows", rows), ("timed", timed)):
            got = collections.defaultdict(set)
            for r in rs:
                got[(r["policy"], r["budget"])].add(r["query"])
            if not knobs or any(got[k] != want for k in knobs):
                missing.append([b, name])
        zero_work += sum(1 for r in rows if r["policy"] == POLICY[arm] and r["scored_total"] <= 0)
        if EXACT[arm]:
            ex = [r["recall30_g1"] / TOP for r in rows if r["policy"] == EXACT[arm]]
        else:
            top = max((k for p, k in knobs if p == POLICY[arm]), default=None)
            ex = [r["recall30_g1"] / TOP for r in rows if r["policy"] == POLICY[arm] and r["budget"] == top]
        if len(ex) != len(want):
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
    g["work_recorded"] = zero_work == 0
    g["zero_work_rows"] = zero_work
    bad = [x["batch"] for x in log if set(x.get("fallbacks") or {}) - ALLOWED_FALLBACKS]
    g["route"] = not bad
    g["route_failures"] = bad
    g["pass"] = all(g[k] for k in ("ledger", "completeness", "known_answer", "work_recorded", "route"))
    return g


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--plan", required=True)
    p.add_argument("--arm", choices=sorted(POLICY), required=True)
    p.add_argument("--set", default="test")
    p.add_argument("--queries")
    p.add_argument("--batches", help="lo:hi, the evaluated batch range of a part (default all)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    q = tuple(int(x) for x in a.queries.split(":")) if a.queries else None
    bt = tuple(int(x) for x in a.batches.split(":")) if a.batches else None
    g = gates(a.run, json.loads(Path(a.plan).read_text()), a.arm, a.set, q, bt)
    Path(a.out).write_text(json.dumps(g, indent=1))
    print(json.dumps(g))
    raise SystemExit(0 if g["pass"] else 1)


if __name__ == "__main__":
    main()
