"""A10.1 analysis, Qdrant side (PREREGISTRATION.md §A10.1, A10.4, A10.6, A10.7a, A10.8).

    a10_analyze.py --inputs a10_inputs.json --root ROOT --out OUT.json [--workload W1] [--resamples 10000]
    a10_analyze.py --merge PART.json ... --out OUT.json

INPUTS (frozen list): `runs`, one entry per job with workload, arm, path (`$ROOT/...`, the job's `run` directory),
`sets` (the filtered sets it evaluated) and admission (`A10.8 gates passed`, from a10_gates.py re-run on the kept rows).
A W1 arm whose sets were split over several jobs (24 h rule) has one entry per job; each set comes from exactly one.

The estimator is the primary's, unchanged (`analyze_final.ratio`, `latency_at`, `family_a`, `family_b`,
`bound_adjust`; W@0.90 by first crossing, R = mean_t W_X / mean_t W_Y over eligible batches t >= 1 where both attain,
paired batch-stratified query bootstrap, 10,000 resamples, seed 20261204, restarted per comparison). A10.1 changes only
the recall: G1 recall of a query is recall30_g1 / k_eff (k_eff = min(30, live matches), from the plan), and a batch
whose filter has no live match (k_eff = 0) is dropped.

Families (sizes fixed by A10.1 and A10.7a):
* F-A (11): R(DLI-best, E1), work, section 5.1 rule; W1 s in {1, 0.3, 0.1, 0.03, 0.01, 0.003}, W2 without 0.003.
* F-B (44): R(DLI-best, Y), Y in {HNSW, S-LMI4}, work and latency, section 5.2 rule (with A2).
* Correlated (A10.6, exploratory): W1 test_cor_0.1 and test_cor_0.01, the same comparisons, R and CIs only, decision
  "descriptive (exploratory, A10.6)".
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

POLICY = {"E1": "mdn_code", "DLI-best": "proportional_native", "S-LMI4": "static_nprobe", "HNSW": "hnsw_ef"}
IND = {"W1": [1, 0.3, 0.1, 0.03, 0.01, 0.003], "W2": [1, 0.3, 0.1, 0.03, 0.01]}
COR = {"W1": [0.1, 0.01]}
FAMILY_SIZE = {"F-A": 11, "F-B": 44}
EXPLORATORY = "descriptive (exploratory, A10.6)"


def set_name(family, s):
    return f"test_{family}_{s:g}"


def load(run_dir, name, policy, panel, keff, need_recall=True):
    """{batch: arrays} as analyze_final.load_rows, recall = recall30_g1 / k_eff; k_eff = 0 batches dropped."""
    out = {}
    for f in sorted(Path(run_dir).glob(f"batch_*/{name}")):
        t = int(f.parent.name.split("_")[1])
        k = keff[t]
        if k == 0:
            continue
        cells = defaultdict(dict)
        for line in open(f):
            r = json.loads(line)
            if r["policy"] == policy and r["set"] == panel:
                cells[r["budget"]][r["query"]] = r
        assert cells, (f, policy, panel, "no rows")
        budgets = sorted(cells)
        queries = sorted(cells[budgets[0]])
        for b in budgets:
            assert sorted(cells[b]) == queries, (f, b, "incomplete query set")
        d = {"budgets": budgets, "queries": queries}
        if need_recall:
            d["recall"] = np.array([[cells[b][q]["recall30_g1"] for b in budgets] for q in queries], float) / k
            d["work"] = np.array([[cells[b][q]["scored_total"] for b in budgets] for q in queries], float)
        d["latency"] = np.array([[cells[b][q].get("elapsed_ns", np.nan) for b in budgets] for q in queries], float)
        out[t] = d
    return out


class Arm:
    def __init__(self, name, path, panel, keff):
        self.name, self.path, self.panel, self.keff = name, path, panel, keff
        self._w = self._t = None

    def work(self):
        if self._w is None:
            self._w = load(self.path, "rows.jsonl", POLICY[self.name], self.panel, self.keff)
        return self._w

    def timed(self):
        if self._t is None:
            self._t = load(self.path, "timed_rows.jsonl", POLICY[self.name], self.panel, self.keff, need_recall=False)
        return self._t


def compare(x, y, workload, family, metric, resamples):
    exploratory = family == "COR"
    size = 1 if exploratory else FAMILY_SIZE[family]
    for t in set(x.work()) & set(y.work()):
        assert x.work()[t]["queries"] == y.work()[t]["queries"], (x.name, y.name, t, "query sets differ")
    rng = np.random.default_rng(A.SEED)
    if metric == "latency":
        r = A.ratio(x.work(), y.work(), workload, resamples, rng, "latency", x.timed(), y.timed(), family_size=size)
    else:
        r = A.ratio(x.work(), y.work(), workload, resamples, rng, family_size=size)
    if "R" not in r:
        r["R"], r["decision"] = None, "not attained"
    elif exploratory:
        r["decision"] = EXPLORATORY
    else:
        r["decision"] = A.family_a(r) if family == "F-A" else A.family_b(r)
        r["decision"] = A.bound_adjust(r)
    pb = r.pop("per_batch", {})
    r["per_batch"] = {str(t): {"X": v["A"], "Y": v["B"], "X_kind": v["A_info"]["kind"], "Y_kind": v["B_info"]["kind"]}
                      for t, v in pb.items()}
    r.update({"X": x.name, "Y": y.name, "metric": metric, "family": "correlated" if exploratory else family,
              "family_size": None if exploratory else size, "workload": workload, "set": x.panel})
    return r


def schedule(workloads):
    rows = []
    for wl in workloads:
        for fam_name, grid, fam_tag in (("ind", IND, None), ("cor", COR, "COR")):
            for s in grid.get(wl, []):
                st = set_name(fam_name, s)
                rows.append((wl, st, fam_tag or "F-A", "DLI-best", "E1", "work"))
                for y in ("HNSW", "S-LMI4"):
                    for m in ("work", "latency"):
                        rows.append((wl, st, fam_tag or "F-B", "DLI-best", y, m))
    return rows


def analyze(inputs, root, plans, workloads, resamples=A.RESAMPLES, log=print):
    where = {}
    for e in inputs["runs"]:
        assert e["admission"] == "A10.8 gates passed", e
        for st in e["sets"]:
            key = (e["workload"], e["arm"], st)
            assert key not in where, ("set evaluated by two admitted runs", key)
            where[key] = e["path"].replace("$ROOT", root)
    out = []
    for wl, st, fam, xn, yn, metric in schedule(workloads):
        keff = {m["index"]: m["sets"][st]["k_eff"] for m in plans[wl]["batches"]}
        x = Arm(xn, where[(wl, xn, st)], st, keff)
        y = Arm(yn, where[(wl, yn, st)], st, keff)
        r = compare(x, y, wl, fam, metric, resamples)
        out.append(r)
        log(json.dumps({k: r.get(k) for k in ("workload", "set", "family", "X", "Y", "metric", "R", "ci95", "decision")}),
            flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs")
    p.add_argument("--root")
    p.add_argument("--plan-w1")
    p.add_argument("--plan-w2")
    p.add_argument("--workload", action="append")
    p.add_argument("--resamples", type=int, default=A.RESAMPLES)
    p.add_argument("--merge", nargs="*")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if a.merge:
        comps = [c for f in a.merge for c in json.loads(Path(f).read_text())["comparisons"]]
    else:
        plans = {"W1": json.loads(Path(a.plan_w1).read_text()), "W2": json.loads(Path(a.plan_w2).read_text())}
        comps = analyze(json.loads(Path(a.inputs).read_text()), a.root, plans, a.workload or ["W1", "W2"], a.resamples)
    counts = defaultdict(lambda: defaultdict(int))
    for c in comps:
        counts[c["family"]][c["decision"]] += 1
    Path(a.out).write_text(json.dumps({"estimator": "analyze_final.py (unchanged)", "resamples": a.resamples,
                                       "decisions": {k: dict(v) for k, v in counts.items()}, "comparisons": comps},
                                      indent=1))
    print(json.dumps({k: dict(v) for k, v in counts.items()}))


if __name__ == "__main__":
    main()
