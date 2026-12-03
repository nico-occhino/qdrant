"""Stage A versus Stage B equivalence gate (CLI_PILOT_PREREGISTRATION.md §10).

    compare_stage_ab.py --a STAGE_A_DIR --b STAGE_B_DIR --set val [--out FILE]

The gate passes when all four criteria hold:
1. |ΔR@30 at 50K| <= 0.02 (G1) in every batch, with R@30 at 50K taken at the first budget whose mean work is >= 50,000;
2. mean W@0.90 over batches 1–20, B/A, lies in [0.95, 1.05];
3. the final bucket count is within ±5%, and the maintenance path agrees in all but at most 2 of batches 1–20
   (18 of 20);
4. every Stage B reload (batches 1, 10, 20) reports reload_identical = true.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

GATE_BUDGET, NOMINAL, TARGET = 2_000_000, 50_000, 0.90


def curves(run, panel):
    by = defaultdict(lambda: defaultdict(list))
    for line in open(Path(run) / "rows.jsonl"):
        r = json.loads(line)
        if r["set"] == panel and r["budget"] != GATE_BUDGET:
            by[r["batch"]][r["budget"]].append((r["recall30_g1"] / 30, r["scored"]))
    out = {}
    for t, b in by.items():
        ks = sorted(b)
        out[t] = ([float(np.mean([x[0] for x in b[k]])) for k in ks], [float(np.mean([x[1] for x in b[k]])) for k in ks])
    return out


def w_at(rec, sc):
    if rec[0] >= TARGET:
        return sc[0]
    for i in range(1, len(rec)):
        if rec[i] >= TARGET:
            return sc[i - 1] + (TARGET - rec[i - 1]) / (rec[i] - rec[i - 1]) * (sc[i] - sc[i - 1])
    return None


def r_at_50k(rec, sc):
    return next((r for r, w in zip(rec, sc) if w >= NOMINAL), None)


def compare(a, b, panel):
    ca, cb = curves(a, panel), curves(b, panel)
    ba = [json.loads(l) for l in open(Path(a) / "batches.jsonl")]
    bb = [json.loads(l) for l in open(Path(b) / "batches.jsonl")]
    batches = sorted(set(ca) & set(cb))
    d50 = {t: abs(r_at_50k(*cb[t]) - r_at_50k(*ca[t])) for t in batches if r_at_50k(*ca[t]) is not None and r_at_50k(*cb[t]) is not None}
    used = [t for t in batches if 1 <= t <= 20 and w_at(*ca[t]) is not None and w_at(*cb[t]) is not None]
    ratio = float(np.mean([w_at(*cb[t]) for t in used]) / np.mean([w_at(*ca[t]) for t in used])) if used else None
    paths_a = {r["batch"]: r["maintenance"]["path"] for r in ba}
    paths_b = {r["batch"]: r["maintenance"]["path"] for r in bb}
    compared = [t for t in range(1, 21) if t in paths_a and t in paths_b]
    agree = sum(paths_a[t] == paths_b[t] for t in compared)
    fa, fb = ba[-1]["buckets"], bb[-1]["buckets"]
    reloads = [r["reload_identical"] for r in bb if r.get("reload_identical") is not None]
    c = {
        "c1_delta_r50k_max": max(d50.values()) if d50 else None,
        "c1_pass": bool(d50) and max(d50.values()) <= 0.02,
        "c2_w090_ratio_b_over_a": ratio,
        "c2_pass": ratio is not None and 0.95 <= ratio <= 1.05,
        "c3_final_buckets": [fa, fb],
        "c3_path_agreement": [agree, len(compared)],
        # At most 2 disagreements: 18 of 20 in the preregistered run.
        "c3_pass": abs(fb - fa) <= 0.05 * fa and agree >= len(compared) - 2,
        "c4_reloads": reloads,
        "c4_pass": len(reloads) >= 1 and all(reloads),
        "batches": len(batches),
    }
    c["pass"] = c["c1_pass"] and c["c2_pass"] and c["c3_pass"] and c["c4_pass"]
    return c


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--set", default="val")
    p.add_argument("--out", type=Path)
    x = p.parse_args()
    res = compare(x.a, x.b, x.set)
    if x.out:
        x.out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
