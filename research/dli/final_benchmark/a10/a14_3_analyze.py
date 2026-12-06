"""A14.3 analysis, Family D-CLI (PREREGISTRATION.md A14.3, frozen 2026-12-06): the CLI arms on the multi-node server.

    a14_3_analyze.py --inputs a14_3_inputs.json --a10-3 a10_3_inputs.json --root ROOT --out OUT.json [--resamples 10000]

INPUTS: `runs`, one entry per CLI job, in a10_3_inputs.json's format (arm CLI | C-CLI, S, path, queries, cpu, admission
`A10.3 gates passed`); the parts of one (arm, S) are merged per batch (`a11_analyze.load`). HNSW comes from the A10.3
frozen input list (a10_3_inputs.json), unchanged.

Estimator: the A10.3 analysis's, unchanged (`analyze_final.ratio`, `family_b`, `bound_adjust`; W@0.90 first crossing
with C1; latency = median client latency at that grid point; bootstrap restarted per comparison).
Family D-CLI (size 16, fixed by A14.3): for S in {2, 4} and arm in {CLI, C-CLI}: R(arm at S, arm at 1) and R(arm, HNSW)
at S, on work and latency; section 5.2 rule with A2. A latency row against HNSW is a decision only when every part of
both arms ran on the A10.3 CPU model (AMD EPYC 7543); otherwise it is reported "descriptive (CPU model differs)".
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
from a10_3_analyze import Arm  # noqa: E402

FAMILY = "D-CLI"
FAMILY_SIZE = 16
S_GRID = [2, 4]
ARMS = ("CLI", "C-CLI")
WORKLOAD = "W1"
A10_3_CPU = "AMD EPYC 7543 32-Core Processor"
CPU_DESCRIPTIVE = "descriptive (CPU model differs)"


def schedule():
    rows = []
    for s in S_GRID:
        for arm in ARMS:
            for m in ("work", "latency"):
                rows.append(((arm, s), (arm, 1), m))
                rows.append(((arm, s), ("HNSW", s), m))
    assert len(rows) == FAMILY_SIZE
    return rows


def compare(x, y, metric, resamples):
    for t in set(x.work) & set(y.work):
        assert x.work[t]["queries"] == y.work[t]["queries"], (t, "query sets differ")
    rng = np.random.default_rng(A.SEED)
    if metric == "latency":
        r = A.ratio(x.work, y.work, WORKLOAD, resamples, rng, "latency", x.timed, y.timed, family_size=FAMILY_SIZE)
    else:
        r = A.ratio(x.work, y.work, WORKLOAD, resamples, rng, family_size=FAMILY_SIZE)
    if "R" not in r:
        r["R"], r["decision"] = None, "not attained"
    else:
        r["decision"] = A.bound_adjust({**r, "decision": A.family_b(r)})
    pb = r.pop("per_batch", {})
    r["per_batch"] = {str(t): {"X": v["A"], "Y": v["B"], "X_kind": v["A_info"]["kind"], "Y_kind": v["B_info"]["kind"]}
                      for t, v in pb.items()}
    return r


def analyze(inputs, a10_3_inputs, root, resamples=A.RESAMPLES, log=print):
    parts = defaultdict(list)
    for e in inputs["runs"]:
        assert e["admission"] == "A10.3 gates passed" and e["arm"] in ARMS, e
        parts[(e["arm"], int(e["S"]))].append(e)
    for e in a10_3_inputs["runs"]:
        if e["arm"] == "HNSW":
            assert e["admission"] == "A10.3 gates passed", e
            parts[("HNSW", int(e["S"]))].append(e)
    arms = {k: Arm(k[0], [e["path"].replace("$ROOT", root) for e in es]) for k, es in sorted(parts.items())}
    cpus = {k: sorted({e.get("cpu") for e in es}) for k, es in parts.items()}
    comps = []
    for xk, yk, metric in schedule():
        row = {"X": f"{xk[0]} S={xk[1]}", "Y": f"{yk[0]} S={yk[1]}", "metric": metric, "family": FAMILY,
               "family_size": FAMILY_SIZE}
        if xk not in arms or yk not in arms:
            row.update({"R": None, "decision": "not run"})
        else:
            row.update(compare(arms[xk], arms[yk], metric, resamples))
            if metric == "latency" and yk[0] == "HNSW" and not (cpus[xk] == cpus[yk] == [A10_3_CPU]):
                row["decision_rule"] = row["decision"]
                row["decision"] = CPU_DESCRIPTIVE
        comps.append(row)
        log(json.dumps({k: row.get(k) for k in ("X", "Y", "metric", "R", "ci95", "decision")}), flush=True)
    counts = defaultdict(int)
    for c in comps:
        counts[c["decision"]] += 1
    return {"estimator": "analyze_final.py (unchanged)", "resamples": resamples, "family": FAMILY,
            "family_size": FAMILY_SIZE, "cpus": {f"{a}/S={s}": v for (a, s), v in sorted(cpus.items())},
            "decisions": dict(counts), "comparisons": comps}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", required=True)
    p.add_argument("--a10-3", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--resamples", type=int, default=A.RESAMPLES)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = analyze(json.loads(Path(a.inputs).read_text()), json.loads(Path(a.a10_3).read_text()), a.root, a.resamples)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out["decisions"]))


if __name__ == "__main__":
    main()
