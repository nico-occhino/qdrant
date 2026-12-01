"""A8 analysis: the CLI arms against the primary's arms (PREREGISTRATION.md A8.4), work only.

    a8_analyze.py --manifest M.json --out OUT.json [--resamples 10000]

The manifest lists runs: {"kind": "cli"|"primary", "workload", "seed", "arm", "panel" (cli W3 only), "dir", "plan"}.
* CLI rows come from the Stage B harness (`rows.jsonl`: batch, set, query, budget, scored, recall30_g1). The
  gate-only budget 2,000,000 is excluded from W@0.90 (A8.3 "Grid"), as in `cli/analyze_pilot.py`.
* Primary rows are read exactly as `analyze_final.load_rows` reads them, with its ARM_POLICY.
* W@0.90, the paired batch-stratified query bootstrap (seed 20261204), the Family B rule (0.95 / 1.05) and the A2
  upper-bound rule are `analyze_final`'s own functions, unchanged.
Estimands (A8.4): R(X, Y) for X in {CLI, CLI-I, C-CLI} and Y in {E1, DLI-best, S-LMI, IVF, HNSW}, and the variant
ratios R(CLI-I, CLI) and R(C-CLI, CLI), per (workload, panel, seed). The Bonferroni interval uses the number of
decisions in the output as the family size. Latency is not compared (A8.4).
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_final as A  # noqa: E402

GATE_BUDGET = 2_000_000
CLI_ARMS = ["CLI", "CLI-I", "C-CLI"]
BASELINES = ["E1", "DLI-best", "S-LMI", "IVF", "HNSW"]


def load_cli(run_dir, panel):
    """{batch: {budgets, recall[q, b], work[q, b]}} from one CLI run, one panel."""
    cells = defaultdict(lambda: defaultdict(dict))
    for line in open(Path(run_dir) / "rows.jsonl"):
        r = json.loads(line)
        if r["set"] != panel or r["budget"] == GATE_BUDGET:
            continue
        cells[r["batch"]][r["budget"]][r["query"]] = r
    out = {}
    for t, by in cells.items():
        budgets = sorted(by)
        queries = sorted(by[budgets[0]])
        for b in budgets:
            assert sorted(by[b]) == queries, (run_dir, t, b, "incomplete query set")
        recall = np.array([[by[b][q]["recall30_g1"] for b in budgets] for q in queries], dtype=float) / A.K
        work = np.array([[by[b][q]["scored"] for b in budgets] for q in queries], dtype=float)
        out[t] = {"budgets": budgets, "recall": recall, "work": work, "latency": np.full_like(work, np.nan)}
    return out


def analyze(manifest, resamples, family_size=None):
    data = {}
    for r in manifest["runs"]:
        panel = r.get("panel", "test")
        key = (r["workload"], panel, r["seed"], r["arm"])
        if r["kind"] == "cli":
            data[key] = load_cli(r["dir"], panel)
        else:
            data[key] = A.load_rows(r["dir"], "rows.jsonl", A.ARM_POLICY[r["arm"]], panel)
    cells = sorted({k[:3] for k in data})
    pairs = [(x, y) for x in CLI_ARMS for y in BASELINES] + [("CLI-I", "CLI"), ("C-CLI", "CLI")]
    todo = [(c, x, y) for c in cells for x, y in pairs if c + (x,) in data and c + (y,) in data]
    # When the manifest is one part of a split run, the caller passes the whole family's size.
    family = family_size or len(todo)
    out = {"resamples": resamples, "family_size": family, "comparisons": []}
    for (w, panel, seed), x, y in todo:
        rng = np.random.default_rng(A.SEED)
        r = A.ratio(data[(w, panel, seed, x)], data[(w, panel, seed, y)], w, resamples, rng, family_size=family)
        r["decision"] = A.family_b(r)
        r["decision"] = A.bound_adjust(r)
        r.pop("per_batch", None)
        out["comparisons"].append({"workload": w, "panel": panel, "seed": seed, "X": x, "Y": y, **r})
        print(json.dumps({k: out["comparisons"][-1].get(k) for k in ("workload", "panel", "seed", "X", "Y", "R", "ci95",
                                                                     "decision")}), flush=True)
    return out


def count(manifest):
    keys = {(r["workload"], r.get("panel", "test"), r["seed"], r["arm"]) for r in manifest["runs"]}
    cells = sorted({k[:3] for k in keys})
    pairs = [(x, y) for x in CLI_ARMS for y in BASELINES] + [("CLI-I", "CLI"), ("C-CLI", "CLI")]
    return sum(1 for c in cells for x, y in pairs if c + (x,) in keys and c + (y,) in keys)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--manifest", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--resamples", type=int, default=A.RESAMPLES)
    a.add_argument("--family-size", type=int, help="Bonferroni family size when this manifest is one part of a split")
    a.add_argument("--count-only", action="store_true", help="print the number of comparisons and exit")
    args = a.parse_args()
    if args.count_only:
        print(count(json.loads(args.manifest.read_text())))
        return
    res = analyze(json.loads(args.manifest.read_text()), args.resamples, args.family_size)
    args.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
