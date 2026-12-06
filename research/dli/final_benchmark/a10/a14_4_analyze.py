"""A14.4 analysis, Family F-CLI (PREREGISTRATION.md A14.4, frozen 2026-12-06): the CLI arms under a filter.

    a14_4_analyze.py --inputs a14_4_inputs.json --a10 a10_inputs.json --root ROOT --plan-w1 P1 --plan-w2 P2
                     --out OUT.json [--resamples 10000]

INPUTS: `runs`, one entry per CLI job: workload, arm (CLI | C-CLI), set (one A10.1 independent set), path (`$ROOT/...`,
the job's `run` directory), queries (`lo:hi` for a query-range part; absent for the whole panel), admission
(`A10.8 gates passed`, a10_gates.py on the part's range). The parts of one (workload, arm, set) are merged per batch;
their ranges must cover the panel exactly. DLI-best comes from the A10.1 frozen input list (a10_inputs.json), unchanged.

Estimator: the A10.1 analysis's, unchanged (`a10_analyze.load`: recall = recall30_g1 / k_eff, k_eff = 0 batches
dropped; `analyze_final.ratio`, `family_b`, `bound_adjust`; bootstrap restarted per comparison).
Family F-CLI (size 22, fixed by A14.4): R(arm, DLI-best) for arm in {CLI, C-CLI} at the 11 (workload, selectivity) cells
of A10.1 (W1: 1, 0.3, 0.1, 0.03, 0.01, 0.003; W2 without 0.003), on work; section 5.2 rule with A2. No latency family.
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
import a10_analyze as F  # noqa: E402

ARMS = ("CLI", "C-CLI")
POLICY = "cli_budget"
FAMILY = "F-CLI"
FAMILY_SIZE = 22
ADMITTED = "A10.8 gates passed"


def merge_parts(parts, n):
    """{batch: arrays} of one arm and set from its query-range parts; the ranges must cover 0..n exactly."""
    loaded = sorted(parts, key=lambda d: min(next(iter(d.values()))["queries"]) if d else 0)
    out = {}
    batches = set().union(*[set(d) for d in loaded]) if loaded else set()
    for t in sorted(batches):
        pieces = [d[t] for d in loaded if t in d]
        assert len(pieces) == len(loaded), (t, "a part lacks this batch")
        budgets = pieces[0]["budgets"]
        assert all(p["budgets"] == budgets for p in pieces), (t, "parts differ in budgets")
        queries = [q for p in pieces for q in p["queries"]]
        assert queries == list(range(n)), (t, "parts do not cover the panel", queries[:3], len(queries))
        out[t] = {"budgets": budgets, "queries": queries,
                  "recall": np.vstack([p["recall"] for p in pieces]),
                  "work": np.vstack([p["work"] for p in pieces]),
                  "latency": np.vstack([p["latency"] for p in pieces])}
    return out


class MergedArm:
    """A CLI arm on one set, merged over its parts (work only)."""

    def __init__(self, name, paths, panel, keff, n):
        self.name, self.panel = name, panel
        self._w = merge_parts([F.load(p, "rows.jsonl", POLICY, panel, keff) for p in paths], n)

    def work(self):
        return self._w


def schedule():
    return [(wl, F.set_name("ind", s), arm) for wl in ("W1", "W2") for s in F.IND[wl] for arm in ARMS]


def compare(x, y, workload, resamples):
    for t in set(x.work()) & set(y.work()):
        assert x.work()[t]["queries"] == y.work()[t]["queries"], (x.name, y.name, t, "query sets differ")
    rng = np.random.default_rng(A.SEED)
    r = A.ratio(x.work(), y.work(), workload, resamples, rng, family_size=FAMILY_SIZE)
    if "R" not in r:
        r["R"], r["decision"] = None, "not attained"
    else:
        r["decision"] = A.family_b(r)
        r["decision"] = A.bound_adjust(r)
    pb = r.pop("per_batch", {})
    r["per_batch"] = {str(t): {"X": v["A"], "Y": v["B"], "X_kind": v["A_info"]["kind"], "Y_kind": v["B_info"]["kind"]}
                      for t, v in pb.items()}
    r.update({"X": x.name, "Y": y.name, "metric": "work", "family": FAMILY, "family_size": FAMILY_SIZE,
              "workload": workload, "set": x.panel})
    return r


def analyze(inputs, a10_inputs, root, plans, resamples=A.RESAMPLES, log=print):
    cli = defaultdict(list)
    for e in inputs["runs"]:
        assert e["admission"] == ADMITTED and e["arm"] in ARMS, e
        cli[(e["workload"], e["arm"], e["set"])].append(e["path"].replace("$ROOT", root))
    dli = {}
    for e in a10_inputs["runs"]:
        if e["arm"] != "DLI-best":
            continue
        assert e["admission"] == ADMITTED, e
        for st in e["sets"]:
            assert (e["workload"], st) not in dli, ("set evaluated by two admitted runs", e["workload"], st)
            dli[(e["workload"], st)] = e["path"].replace("$ROOT", root)
    out = []
    for wl, st, arm in schedule():
        meta = plans[wl]["batches"]
        keff = {m["index"]: m["sets"][st]["k_eff"] for m in meta}
        n = meta[0]["sets"][st]["n"]
        assert (wl, arm, st) in cli, ("no admitted CLI run", wl, arm, st)
        x = MergedArm(arm, cli[(wl, arm, st)], st, keff, n)
        y = F.Arm("DLI-best", dli[(wl, st)], st, keff)
        r = compare(x, y, wl, resamples)
        r["parts"] = len(cli[(wl, arm, st)])
        out.append(r)
        log(json.dumps({k: r.get(k) for k in ("workload", "set", "X", "Y", "R", "ci95", "decision")}), flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", required=True)
    p.add_argument("--a10", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--plan-w1", required=True)
    p.add_argument("--plan-w2", required=True)
    p.add_argument("--resamples", type=int, default=A.RESAMPLES)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    plans = {"W1": json.loads(Path(a.plan_w1).read_text()), "W2": json.loads(Path(a.plan_w2).read_text())}
    comps = analyze(json.loads(Path(a.inputs).read_text()), json.loads(Path(a.a10).read_text()), a.root, plans,
                    a.resamples)
    counts = defaultdict(int)
    for c in comps:
        counts[c["decision"]] += 1
    Path(a.out).write_text(json.dumps({"estimator": "a10_analyze.py / analyze_final.py (unchanged)",
                                       "resamples": a.resamples, "family": FAMILY, "family_size": FAMILY_SIZE,
                                       "decisions": dict(counts), "comparisons": comps}, indent=1))
    print(json.dumps(dict(counts)))


if __name__ == "__main__":
    main()
