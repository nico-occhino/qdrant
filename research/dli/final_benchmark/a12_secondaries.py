"""A12 (PREREGISTRATION.md, frozen 2026-12-04): the promised §4 secondaries, amortized cost, translation table.

    a12_secondaries.py --inputs a12_inputs.json --root ROOT --maintenance primary_space_maintenance.json --out A12.json

INPUTS: `runs`, one per admitted primary run (the union of the primary analysis manifests): workload, seed, arm,
dir (`$ROOT/...`, the run directory), optional `descriptive` (A7.5). Panels per workload as `analyze_final.PANELS`.

Per (run, panel), over the primary's eligible batches (`analyze_final.eligible`):
* A12.1a  Recall@30 (G1) at 50K vectors scored: per batch, mean recall and mean work per grid point; linear
          interpolation of recall in work between the two grid points bracketing 50,000; "not reachable" when every
          grid point does more than 50K; "<= 50K" (recall at the largest grid point) when none reaches 50K.
* A12.1b  At the W@0.90 grid point (first grid point whose mean G1 recall >= 0.90): mean source-gold recall
          (recall30 / 30) beside the mean G1 recall.
* A12.1d  Counters at that grid point, where rows carry them; "unknown" otherwise.
* A12.2   SC = mean over batches of the median timed latency (s) at that grid point (`analyze_final.latency_at`);
          MC = maintenance seconds per batch (space_maintenance.py); AC(QF) = SC + MC / (QF * I), I = 45,000;
          break-even QF* of DLI-best against E1, S-LMI, IVF, HNSW on the same (workload, seed, panel).
* A12.3   QPS = 1 / SC (single thread); IPS = I / MC; DPS = deletes per batch / MC (W2, W4, W5). MC covers the whole
          batch's ingest (inserts and deletes), so IPS and DPS share one denominator; stated with the table.
A12.1c: per-job peak RSS was not recorded by the primary jobs (no /usr/bin/time); PBS peak job memory is in the
maintenance file and is passed through.
"""
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_final as A  # noqa: E402

FIXED_WORK = 50_000
I = 45_000
DELETES = {"W1": 0, "W2": 45_000, "W3": 0, "W4": 4_500, "W5": 22_500}
QF_GRID = [0.001, 0.01, 0.1, 1, 10, 100, 1000]
COUNTERS = ("posting_entries", "unique_offsets", "dead_offsets", "original_scored", "plain_scored")
BASELINES = ("E1", "S-LMI", "IVF", "HNSW")


def load(run_dir, name, policy, panel):
    """{batch: dict(budgets, recall (G1), recall_src, work, counters{c: array or None})}."""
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
        g = lambda key: np.array([[cells[b][q].get(key, np.nan) for b in budgets] for q in queries], float)
        d = {"budgets": budgets, "recall": g("recall30_g1") / A.K, "recall_src": g("recall30") / A.K,
             "work": g("scored_total"), "latency": g("elapsed_ns")}
        d["counters"] = {c: (g(c) if all(c in cells[b][q] for b in budgets for q in queries) else None)
                         for c in COUNTERS}
        out[t] = d
    return out


def recall_at_fixed(d, fixed=FIXED_WORK):
    """(value, kind) for one batch: kind in {interpolated, exact, <=50K, not reachable}."""
    w = np.nanmean(d["work"], axis=0)
    r = np.nanmean(d["recall"], axis=0)
    order = np.argsort(w, kind="stable")
    w, r = w[order], r[order]
    if w[0] > fixed:
        return None, "not reachable"
    if w[-1] < fixed:
        return float(r[-1]), "<= 50K"
    j = int(np.searchsorted(w, fixed))
    if w[j] == fixed:
        return float(r[j]), "exact"
    w0, w1, r0, r1 = w[j - 1], w[j], r[j - 1], r[j]
    return float(r0 + (r1 - r0) * (fixed - w0) / (w1 - w0)), "interpolated"


def knob_index(d):
    """Index of the first grid point whose full-panel mean G1 recall >= 0.90 (the W@0.90 grid point), or None."""
    hit = np.flatnonzero(d["recall"].mean(axis=0) >= A.TARGET)
    return int(hit[0]) if hit.size else None


def per_run(work, timed, workload):
    ts = A.eligible(workload, sorted(work))
    fixed, kinds, src, g1, sc, cnt = [], defaultdict(int), [], [], [], defaultdict(list)
    for t in ts:
        d = work[t]
        v, kind = recall_at_fixed(d)
        kinds[kind] += 1
        if v is not None:
            fixed.append(v)
        j = knob_index(d)
        if j is None:
            continue
        src.append(float(np.nanmean(d["recall_src"][:, j])))
        g1.append(float(np.nanmean(d["recall"][:, j])))
        for c, arr in d["counters"].items():
            if arr is not None:
                cnt[c].append(float(np.nanmean(arr[:, j])))
        lat = A.latency_at(work, timed, t)
        if lat is not None:
            sc.append(lat / 1e9)
    mean = lambda xs: float(np.mean(xs)) if xs else None
    return {
        "batches": len(ts),
        "recall_at_50k": {"mean": mean(fixed), "min": min(fixed) if fixed else None,
                          "max": max(fixed) if fixed else None, "kinds": dict(kinds)},
        "at_w090": {"batches_attained": len(g1), "recall_g1": mean(g1), "recall_source_gold": mean(src),
                    "counters": {c: (mean(cnt[c]) if cnt[c] else "unknown") for c in COUNTERS}},
        "SC_seconds": mean(sc), "SC_batches": len(sc),
    }


def break_even(x, y):
    """QF* where AC_X = AC_Y, X = DLI-best. Returns (value or None, label)."""
    if x["SC"] is None or y["SC"] is None or x["MC"] is None or y["MC"] is None:
        return None, "missing"
    dsc, dmc = y["SC"] - x["SC"], x["MC"] - y["MC"]
    if dsc == 0:
        return None, ("always cheaper" if dmc < 0 else "never cheaper" if dmc > 0 else "equal")
    q = dmc / (I * dsc)
    if q > 0 and math.isfinite(q):
        return q, ("DLI-best cheaper above QF*" if dsc > 0 else "DLI-best cheaper below QF*")
    # q <= 0: one arm dominates at every QF > 0
    return None, ("always cheaper" if (dsc > 0 and dmc <= 0) else "never cheaper")


def analyze(inputs, root, maintenance, log=print):
    maint = {(m["workload"], m["seed"], m["arm"]): m for m in maintenance}
    cells = {}
    for r in inputs["runs"]:
        wl, seed, arm = r["workload"], r["seed"], r["arm"]
        d = r["dir"].replace("$ROOT", root)
        m = maint.get((wl, seed, arm))
        for panel in A.PANELS[wl]:
            work = load(d, "rows.jsonl", A.ARM_POLICY[arm], panel)
            if not work:
                continue
            timed = load(d, "timed_rows.jsonl", A.ARM_POLICY[arm], panel)
            res = per_run(work, timed, wl)
            mc = m["maintenance_seconds_per_batch"] if m else None
            res.update({"workload": wl, "seed": seed, "arm": arm, "panel": panel,
                        "descriptive": bool(r.get("descriptive")), "MC_seconds_per_batch": mc,
                        "peak_rss": "not recorded (primary jobs ran without /usr/bin/time)",
                        "pbs_peak_job_memory_kb": m.get("pbs_peak_job_memory_kb") if m else None})
            sc = res["SC_seconds"]
            res["AC_seconds"] = ({str(q): sc + mc / (q * I) for q in QF_GRID} if sc is not None and mc is not None
                                 else None)
            res["translation"] = {"QPS_single_thread": (1 / sc) if sc else None, "IPS": (I / mc) if mc else None,
                                  "DPS": (DELETES[wl] / mc) if (mc and DELETES[wl]) else None,
                                  "deletes_per_batch": DELETES[wl]}
            cells[(wl, seed, panel, arm)] = res
            log(json.dumps({k: res[k] for k in ("workload", "seed", "panel", "arm")} |
                           {"r50k": res["recall_at_50k"]["mean"], "SC": sc, "MC": mc}), flush=True)
    be = []
    for (wl, seed, panel, arm), x in cells.items():
        if arm != "DLI-best":
            continue
        for y_arm in BASELINES:
            y = cells.get((wl, seed, panel, y_arm))
            if y is None:
                continue
            q, label = break_even({"SC": x["SC_seconds"], "MC": x["MC_seconds_per_batch"]},
                                  {"SC": y["SC_seconds"], "MC": y["MC_seconds_per_batch"]})
            be.append({"workload": wl, "seed": seed, "panel": panel, "X": "DLI-best", "Y": y_arm, "QF_star": q,
                       "reading": label, "descriptive": x["descriptive"] or y["descriptive"]})
    return {"a12": "PREREGISTRATION.md A12 (frozen 2026-12-04)", "fixed_work": FIXED_WORK, "I": I,
            "QF_grid": QF_GRID, "cells": list(cells.values()), "break_even": be,
            "not_run": "concurrent service runs (A12.1e, option ii: deviation from §4)"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--maintenance", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    maint = json.loads(Path(a.maintenance).read_text())
    maint = maint["runs"] if isinstance(maint, dict) else maint
    out = analyze(json.loads(Path(a.inputs).read_text()), a.root, maint)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
