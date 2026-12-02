"""A10.1 smoke checks (100K plans, validation panel; never the test panel).

    a10_smoke_check.py --root SMOKE_OUT --out checks.json

SMOKE_OUT holds plan-W1/, plan-W2/ (a10_plan.py output) and run-<W>-<ARM>/run/ (harness output). Checks:
  1. filtered known answer: at the exhaustive knob (DLI budget 2,000,000; S-LMI/4 nprobe = buckets; HNSW exact
     row) every filtered set has recall30_g1 == k_eff for every query and evaluated batch (0 when k_eff = 0);
  2. s = 1 against the unfiltered set (descriptive, not gated): per (batch, query, knob), how often recall30_g1 of
     <base>_ind_1 differs from <base>. They may differ legitimately: the filtered route widens until 30 hits (the
     unfiltered DLI route does not), and the break-even rule may take the exact plan once a member's planned postings,
     which include deleted entries, reach its live count;
  3. payload indexes: every segment of every recorded batch lists both `r` and `rc` as indexed;
  4. every (batch, filtered set) has rows for every query, and k_eff in the rows equals the plan's;
  5. A10.7, s = 0.003 under W2: the minimum live matches over all batches of the smoke W2 plan (recorded; the rule
     drops s = 0.003 under W2 if it is below 30);
  6. timing per evaluated batch (frontier and timed replay), for projecting the A10 job lengths.
Prints the summary and exits 1 if any gated check fails.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

EXHAUSTIVE = {"E1": 2_000_000, "DLI-best": 2_000_000, "S-LMI4": 10_000}


def rows(path):
    return [json.loads(x) for x in open(path)] if path.exists() else []


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    out = {"runs": {}, "fail": []}
    plans = {w: json.loads((a.root / f"plan-{w}" / "plan.json").read_text()) for w in ("W1", "W2")}
    for run in sorted(a.root.glob("run-*")):
        w, arm = run.name.split("-", 2)[1:]
        plan = plans[w]
        rd = run / "run"
        res = {"known_answer_fail": 0, "known_answer_checked": 0, "s1_mismatch": 0, "s1_checked": 0,
               "payload_unindexed_segments": 0, "missing_rows": 0, "k_eff_mismatch": 0, "batches": []}
        if not (rd / "summary.json").exists():
            out["fail"].append(f"{run.name}: no summary.json (run did not complete)")
        for rec in rows(rd / "batches.jsonl"):
            b = rec["batch"]
            res["batches"].append({"batch": b, "frontier_seconds": rec.get("frontier_seconds"),
                                   "timed_seconds": rec.get("timed_seconds"), "ingest_seconds": rec["ingest_seconds"]})
            for s in rec["segments"]:
                if not {"r", "rc"} <= set(s.get("indexed_payload", [])):
                    res["payload_unindexed_segments"] += 1
            sets = plan["batches"][b]["sets"]
            got = rows(rd / f"batch_{b:02d}" / "rows.jsonl")
            by = defaultdict(dict)
            for r in got:
                by[(r["set"], r["policy"], r["budget"])][r["query"]] = r
            filtered = [n for n, e in sets.items() if "filter" in e and any(k[0] == n for k in by)]
            for name in filtered:
                e = sets[name]
                exhaustive = [k for k in by if k[0] == name and
                              (k[1] == "hnsw_exact" if arm == "HNSW" else k[2] == EXHAUSTIVE[arm])]
                if not exhaustive:
                    res["missing_rows"] += 1
                for key in exhaustive:
                    for qi in range(e["n"]):
                        r = by[key].get(qi)
                        if r is None:
                            res["missing_rows"] += 1
                            continue
                        res["known_answer_checked"] += 1
                        if r["k_eff"] != e["k_eff"]:
                            res["k_eff_mismatch"] += 1
                        if r["recall30_g1"] != e["k_eff"]:
                            res["known_answer_fail"] += 1
            base = plan["a10"]["base_set"]
            for key, qs in by.items():
                if key[0] != f"{base}_ind_1":
                    continue
                ref = by.get((base, key[1], key[2]))
                if ref is None:
                    continue
                for qi, r in qs.items():
                    res["s1_checked"] += 1
                    if ref.get(qi, {}).get("recall30_g1") != r["recall30_g1"]:
                        res["s1_mismatch"] += 1
        gated = ["known_answer_fail", "payload_unindexed_segments", "missing_rows", "k_eff_mismatch"]
        for g in gated:
            if res[g]:
                out["fail"].append(f"{run.name}: {g} = {res[g]}")
        if not res["known_answer_checked"]:
            out["fail"].append(f"{run.name}: no known-answer rows")
        out["runs"][run.name] = res
    w2 = plans["W2"]
    name = f"{w2['a10']['base_set']}_ind_0.003"
    m = [bt["sets"][name]["live_matches"] for bt in w2["batches"]]
    out["a10_7_s0003_w2"] = {"min_live_matches": min(m), "per_batch": m, "drop": min(m) < 30}
    out["pass"] = not out["fail"]
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({"pass": out["pass"], "fail": out["fail"], "a10_7_s0003_w2": out["a10_7_s0003_w2"]}))
    sys.exit(0 if out["pass"] else 1)


if __name__ == "__main__":
    main()
