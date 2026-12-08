"""A11 analysis (PREREGISTRATION.md §A11): production-path latency, descriptive.

    a11_analyze.py --inputs a11_inputs.json --root ROOT --out OUT.json [--resamples 10000]

INPUTS: `runs`, one entry per job: workload, arm, path (`$ROOT/...`, the job's `run` directory), queries (`lo:hi` for
a query-range part, absent for a whole job), cpu (the job's CPU model, reported) and admission (`A11 gates passed`,
from a11_gates.py). The parts of one (workload, arm) are merged per batch before anything is computed: their query
ranges must be disjoint and cover the panel, so the full-panel mean recall picks the knob exactly as an unsplit job.

Estimator: `analyze_final.ratio` with metric "latency", unchanged: per eligible batch (t >= 1) the median timed latency
at the arm's first grid point whose full-panel mean G1 recall (recall30_g1 / 30) reaches 0.90; R = mean_t over mean_t;
paired batch-stratified query bootstrap, 10,000 resamples, seed 20261204, restarted per comparison.
Pairs (A11): CLI and C-CLI against DLI-best and HNSW, and C-CLI against CLI; W1 and W2. No decision family.
Also reported per arm (descriptive): mean W@0.90 and mean latency at that point over the eligible batches.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import analyze_final as A  # noqa: E402
from a11_gates import POLICY, TOP  # noqa: E402

PAIRS = [("CLI", "DLI-best"), ("CLI", "HNSW"), ("C-CLI", "DLI-best"), ("C-CLI", "HNSW"), ("C-CLI", "CLI")]
PANEL = "test"


def load(run_dirs, name, policy, need_recall=True):
    """{batch: arrays} merged over the parts of one (workload, arm); recall = recall30_g1 / 30. A part is a run directory,
    or (directory, (lo, hi)) for a part that covers batches lo <= t < hi only (2026-12-08: a run cut short and its
    resumed part); batches outside the range are not read."""
    cells = defaultdict(lambda: defaultdict(dict))
    owner = {}
    for part, run in enumerate(run_dirs):
        run, (blo, bhi) = (run, (0, 10 ** 9)) if isinstance(run, (str, Path)) else run
        for f in sorted(Path(run).glob(f"batch_*/{name}")):
            t = int(f.parent.name.split("_")[1])
            if not blo <= t < bhi:
                continue
            for line in open(f):
                r = json.loads(line)
                if r["policy"] != policy or r["set"] != PANEL:
                    continue
                q = r["query"]
                assert owner.setdefault((t, q), part) == part, (run, t, q, "query in two parts")
                cells[t][r["budget"]][q] = r
    out = {}
    for t, by_budget in cells.items():
        budgets = sorted(by_budget)
        queries = sorted(by_budget[budgets[0]])
        assert queries == list(range(len(queries))), (t, "parts do not cover the panel")
        for b in budgets:
            assert sorted(by_budget[b]) == queries, (t, b, "incomplete query set")
        d = {"budgets": budgets, "queries": queries}
        if need_recall:
            d["recall"] = np.array([[by_budget[b][q]["recall30_g1"] for b in budgets] for q in queries], float) / TOP
            d["work"] = np.array([[by_budget[b][q]["scored_total"] for b in budgets] for q in queries], float)
        d["latency"] = np.array([[by_budget[b][q]["elapsed_ns"] for b in budgets] for q in queries], float)
        out[t] = d
    return out


class Arm:
    def __init__(self, name, dirs):
        self.name, self.dirs = name, dirs
        self.work = load(dirs, "rows.jsonl", POLICY[name])
        self.timed = load(dirs, "timed_rows.jsonl", POLICY[name], need_recall=False)

    def describe(self, workload):
        ts = A.eligible(workload, sorted(self.work))
        w = [A.batch_w(self.work, t)[0] for t in ts]
        lat = [A.latency_at(self.work, self.timed, t) for t in ts]
        ok_w = [x for x in w if x is not None]
        ok_l = [x for x in lat if x is not None]
        return {"batches": len(ts), "attained": len(ok_w), "mean_W": float(np.mean(ok_w)) if ok_w else None,
                "mean_latency_ns": float(np.mean(ok_l)) if ok_l else None}


def analyze(inputs, root, resamples=A.RESAMPLES, log=print):
    parts = defaultdict(list)
    for e in inputs["runs"]:
        assert e["admission"] == "A11 gates passed", e
        parts[(e["workload"], e["arm"])].append(e)
    arms, info = {}, {}
    for (wl, arm), es in sorted(parts.items()):
        arms[(wl, arm)] = Arm(arm, [e["path"].replace("$ROOT", root) for e in es])
        info[f"{wl}/{arm}"] = {"parts": [{"queries": e.get("queries", "all"), "cpu": e.get("cpu")} for e in es],
                               **arms[(wl, arm)].describe(wl)}
    comps = []
    for wl in sorted({k[0] for k in arms}):
        for xn, yn in PAIRS:
            if (wl, xn) not in arms or (wl, yn) not in arms:
                continue
            x, y = arms[(wl, xn)], arms[(wl, yn)]
            for t in set(x.work) & set(y.work):
                assert x.work[t]["queries"] == y.work[t]["queries"], (wl, xn, yn, t, "query sets differ")
            rng = np.random.default_rng(A.SEED)
            r = A.ratio(x.work, y.work, wl, resamples, rng, "latency", x.timed, y.timed)
            pb = r.pop("per_batch", {})
            r["per_batch"] = {str(t): {"X": v["A"], "Y": v["B"]} for t, v in pb.items()}
            r.update({"workload": wl, "X": xn, "Y": yn, "metric": "latency", "decision": "descriptive (A11)"})
            r.setdefault("R", None)
            comps.append(r)
            log(json.dumps({k: r.get(k) for k in ("workload", "X", "Y", "R", "ci95", "attained_share")}), flush=True)
    return {"estimator": "analyze_final.py (unchanged), latency", "resamples": resamples, "arms": info,
            "comparisons": comps}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--resamples", type=int, default=A.RESAMPLES)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = analyze(json.loads(Path(a.inputs).read_text()), a.root, a.resamples)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
