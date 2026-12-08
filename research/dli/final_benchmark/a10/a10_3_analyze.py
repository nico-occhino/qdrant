"""A10.3 analysis, Family D (PREREGISTRATION.md A10.3): distributed scale, multi-node design.

    a10_3_analyze.py --inputs a10_3_inputs.json --root ROOT --out OUT.json [--resamples 10000]

INPUTS: `runs`, one entry per job: arm (DLI-best | HNSW), S (nodes = shards), path (`$ROOT/...`, the job's driver
output directory), queries (`lo:hi` for a query-range part; absent for a whole job), cpu, admission
(`A10.3 gates passed`, from a10_3_run_gates.py). The parts of one (arm, S) are merged per batch, as A11 does.

Estimator: `analyze_final.py` unchanged (W@0.90 by first crossing; latency = median client latency at that grid point;
R = mean_t / mean_t over eligible batches t >= 1; paired batch-stratified query bootstrap, 10,000 resamples, seed
20261204, restarted per comparison). Recall = recall30_g1 / 30 (unfiltered W1).
Family D (size 18, fixed by A10.3): for S in {2, 4, 8}: R(arm at S, arm at 1) for DLI-best and HNSW, and
R(DLI-best, HNSW) at S, each on work and latency; §5.2 rule (family_b) with the A2 upper-bound rule. Cells whose S was
not run are reported as "not run".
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
from a10_3_run_gates import POLICY  # noqa: E402
from a11_analyze import load  # noqa: E402

FAMILY_SIZE = 18
S_GRID = [2, 4, 8]
WORKLOAD = "W1"


def part_of(e, root):
    """A run directory, or (directory, (lo, hi)) for an input entry with a batch range (a10_3_make_inputs.py)."""
    path = e["path"].replace("$ROOT", root)
    if "batches" not in e:
        return path
    lo, hi = (int(x) for x in e["batches"].split(":"))
    return path, (lo, hi)


class Arm:
    def __init__(self, name, dirs):
        self.name = name
        self.work = load(dirs, "rows.jsonl", POLICY[name])
        self.timed = load(dirs, "timed_rows.jsonl", POLICY[name], need_recall=False)


def schedule():
    rows = []
    for s in S_GRID:
        for arm in ("DLI-best", "HNSW"):
            for m in ("work", "latency"):
                rows.append(((arm, s), (arm, 1), m))
        for m in ("work", "latency"):
            rows.append((("DLI-best", s), ("HNSW", s), m))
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


def analyze(inputs, root, resamples=A.RESAMPLES, log=print):
    parts = defaultdict(list)
    for e in inputs["runs"]:
        assert e["admission"] == "A10.3 gates passed", e
        parts[(e["arm"], int(e["S"]))].append(e)
    arms = {k: Arm(k[0], [part_of(e, root) for e in es]) for k, es in sorted(parts.items())}
    info = {f"{a}/S={s}": {"parts": [{"queries": e.get("queries", "all"), "cpu": e.get("cpu")} for e in es]}
            for (a, s), es in sorted(parts.items())}
    comps = []
    for xk, yk, metric in schedule():
        row = {"X": f"{xk[0]} S={xk[1]}", "Y": f"{yk[0]} S={yk[1]}", "metric": metric, "family": "D",
               "family_size": FAMILY_SIZE}
        if xk not in arms or yk not in arms:
            row.update({"R": None, "decision": "not run"})
        else:
            row.update(compare(arms[xk], arms[yk], metric, resamples))
        comps.append(row)
        log(json.dumps({k: row.get(k) for k in ("X", "Y", "metric", "R", "ci95", "decision")}), flush=True)
    counts = defaultdict(int)
    for c in comps:
        counts[c["decision"]] += 1
    return {"estimator": "analyze_final.py (unchanged)", "resamples": resamples, "family_size": FAMILY_SIZE,
            "runs": info, "decisions": dict(counts), "comparisons": comps}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--resamples", type=int, default=A.RESAMPLES)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = analyze(json.loads(Path(a.inputs).read_text()), a.root, a.resamples)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out["decisions"]))


if __name__ == "__main__":
    main()
