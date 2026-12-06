"""A14.1 (PREREGISTRATION.md, frozen 2026-12-07): A12 for the CLI arms. No new runs.

    a14_1_cli.py --a8 derived/primary_A8_cli_manifest.json --a11 a10/a11_inputs.json --root ROOT --out A14_1.json

Part 1, A12.1 for CLI and C-CLI from the A8 rows (Stage B), every A8 workload, seed and panel, with A12's own
functions unchanged (`a12_secondaries.recall_at_fixed`, `knob_index`, `per_run`): Recall@30 (G1) at 50K vectors scored,
source-gold recall at the W@0.90 grid point, and the mean vectors scored there. A8 rows carry no latency and no posting
counters, so SC and the A12.1d counters are absent for these cells.

Part 2, A12.2 on the production path (new cells, descriptive), from the A11 runs, for CLI, C-CLI, DLI-best and HNSW on
W1 and W2 (seed 20261201):
* SC = mean over batches 1-20 of the median latency at the arm's W@0.90 grid point (A11's `Arm.describe`, parts merged);
* MC = mean over batches 1-20 of writes plus maintenance seconds per batch, averaged over the arm's query-range parts
  (each part replays the whole stream): `ingest_seconds` for the harness arms (DLI-best, HNSW; as the primary's MC),
  `writes_seconds + maintenance_seconds` for the CLI arms;
* AC(QF) = SC + MC / (QF * I) on A12's grid, and QF* for every ordered pair (X, Y) of the four arms with X < Y in the
  order CLI, C-CLI, DLI-best, HNSW.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "a10"))
import analyze_final as A  # noqa: E402
import a12_secondaries as S  # noqa: E402

CLI_ARMS = ("CLI", "C-CLI")
PROD_ARMS = ("CLI", "C-CLI", "DLI-best", "HNSW")
PROD_WORKLOADS = ("W1", "W2")


def load_a8(run_dir, panel):
    """{batch: arrays} from an A8 (Stage B) run's rows.jsonl, in a12_secondaries.load's layout (no latency)."""
    cells = defaultdict(lambda: defaultdict(dict))
    for line in open(Path(run_dir) / "rows.jsonl"):
        r = json.loads(line)
        if r["set"] == panel:
            cells[r["batch"]][r["budget"]][r["query"]] = r
    out = {}
    for t, by_budget in cells.items():
        budgets = sorted(by_budget)
        queries = sorted(by_budget[budgets[0]])
        for b in budgets:
            assert sorted(by_budget[b]) == queries, (run_dir, t, b, "incomplete query set")
        g = lambda key: np.array([[by_budget[b][q][key] for b in budgets] for q in queries], float)
        out[t] = {"budgets": budgets, "recall": g("recall30_g1") / A.K, "recall_src": g("recall30") / A.K,
                  "work": g("scored"), "latency": None, "counters": {c: None for c in S.COUNTERS}}
    return out


def part1(manifest, root):
    cells = []
    for r in manifest["runs"]:
        if r["arm"] not in CLI_ARMS:
            continue
        wl, seed, arm = r["workload"], r["seed"], r["arm"]
        d = r["dir"].replace("$ROOT", root)
        for panel in ([r["panel"]] if "panel" in r else A.PANELS[wl]):
            work = load_a8(d, panel)
            if not work:
                continue
            res = S.per_run(work, {}, wl)
            scored = []
            for t in A.eligible(wl, sorted(work)):
                j = S.knob_index(work[t])
                if j is not None:
                    scored.append(float(np.mean(work[t]["work"][:, j])))
            res["at_w090"]["scored"] = float(np.mean(scored)) if scored else None
            res["at_w090"].pop("counters")
            res.pop("SC_seconds")
            res.pop("SC_batches")
            res.update({"workload": wl, "seed": seed, "arm": arm, "panel": panel, "source": "A8 (Stage B)",
                        "dir": r["dir"]})
            cells.append(res)
    return cells


def part_mc(run_dir, arm, workload):
    """Mean over eligible batches of one part's writes plus maintenance seconds per batch."""
    per = {}
    for line in open(Path(run_dir) / "batches.jsonl"):
        b = json.loads(line)
        if arm in CLI_ARMS:
            per[b["batch"]] = b["writes_seconds"] + b["maintenance_seconds"]
        else:
            per[b["batch"]] = b["ingest_seconds"]
    ts = A.eligible(workload, sorted(per))
    return float(np.mean([per[t] for t in ts])), len(ts)


def break_even(x, y, x_name):
    """QF* where AC_X = AC_Y (a12_secondaries.break_even's rule, unchanged); the label names X."""
    q, label = S.break_even(x, y)
    return q, label.replace("DLI-best", x_name)


def part2(a11_inputs, root):
    import a11_analyze as B
    parts = defaultdict(list)
    for e in a11_inputs["runs"]:
        assert e["admission"] == "A11 gates passed", e
        parts[(e["workload"], e["arm"])].append(e)
    cells = {}
    for wl in PROD_WORKLOADS:
        for arm in PROD_ARMS:
            es = parts[(wl, arm)]
            assert es, (wl, arm, "no A11 run")
            dirs = [e["path"].replace("$ROOT", root) for e in es]
            desc = B.Arm(arm, dirs).describe(wl)
            mcs = [part_mc(d, arm, wl) for d in dirs]
            assert len({n for _, n in mcs}) == 1, (wl, arm, "parts cover different batches")
            sc = desc["mean_latency_ns"] / 1e9 if desc["mean_latency_ns"] is not None else None
            mc = float(np.mean([m for m, _ in mcs]))
            cells[(wl, arm)] = {
                "workload": wl, "seed": 20261201, "arm": arm, "source": "A11 (production path)",
                "parts": len(dirs), "batches": desc["batches"], "attained": desc["attained"], "mean_W": desc["mean_W"],
                "SC_seconds": sc, "MC_seconds_per_batch": mc, "MC_per_part": [m for m, _ in mcs],
                "AC_seconds": ({str(q): sc + mc / (q * S.I) for q in S.QF_GRID} if sc is not None else None),
                "translation": {"QPS_single_thread": (1 / sc) if sc else None, "IPS": S.I / mc,
                                "DPS": (S.DELETES[wl] / mc) if S.DELETES[wl] else None}}
    be = []
    for wl in PROD_WORKLOADS:
        for i, xa in enumerate(PROD_ARMS):
            for ya in PROD_ARMS[i + 1:]:
                x, y = cells[(wl, xa)], cells[(wl, ya)]
                q, label = break_even({"SC": x["SC_seconds"], "MC": x["MC_seconds_per_batch"]},
                                      {"SC": y["SC_seconds"], "MC": y["MC_seconds_per_batch"]}, xa)
                be.append({"workload": wl, "X": xa, "Y": ya, "QF_star": q, "reading": label})
    return list(cells.values()), be


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a8", required=True)
    p.add_argument("--a11", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    c1 = part1(json.loads(Path(a.a8).read_text()), a.root)
    c2, be = part2(json.loads(Path(a.a11).read_text()), a.root)
    out = {"a14_1": "PREREGISTRATION.md A14.1 (frozen 2026-12-07)", "fixed_work": S.FIXED_WORK, "I": S.I,
           "QF_grid": S.QF_GRID, "a12_1_cli_cells": c1, "production_path_cells": c2, "production_path_break_even": be}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(len(c1), "A12.1 CLI cells;", len(c2), "production-path cells;", len(be), "break-even rows")


if __name__ == "__main__":
    main()
