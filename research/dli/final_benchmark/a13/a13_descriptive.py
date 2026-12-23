"""A13 per-arm descriptive table (A13.4: W@0.90, latency there, maintenance, peak RSS, index overhead). No decision.

    a13_descriptive.py --inputs a13_inputs.json --root ROOT --out OUT.json

W, its kind and the latency grid point come from the frozen estimator (`a13_analyze.Arm`, `analyze_final`). Maintenance per
batch = writes plus settle (`ingest_seconds`; CLI arms: writes_seconds + maintenance_seconds), mean over batches 1-20, as
`space_maintenance.py`. Peak RSS = largest "Maximum resident set size" of the arm's windows (harness included). Index
overhead: `space_maintenance.seg_bytes` on the batch-20 topology; not defined there for the CLI arms (null)."""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import a13_analyze as Z  # noqa: E402
import analyze_final as A  # noqa: E402
import space_maintenance as S  # noqa: E402


def describe(arm, entries, root):
    parts = [(e["path"].replace("$ROOT", root), Z.batch_range(e["batches"])) for e in entries]
    x, per = Z.Arm(arm, parts), {}
    for t in sorted(x.work):
        w, info = A.batch_w(x.work, t)
        curve = x.work[t]["recall"].mean(axis=0)
        hit = np.flatnonzero(A.reaches(curve))
        lat = A.latency_at(x.work, x.timed, t)
        per[str(t)] = {"W": w, "kind": info["kind"], "knob": x.work[t]["budgets"][hit[0]] if hit.size else None,
                       "recall_at_knob": float(curve[hit[0]]) if hit.size else None,
                       "latency_ms": None if lat is None else lat / 1e6}
    log = sorted((json.loads(ln) for d, _ in parts for ln in open(Path(d) / "batches.jsonl")), key=lambda r: r["batch"])
    assert [r["batch"] for r in log] == list(range(21)), arm
    cost = [r["ingest_seconds"] if "ingest_seconds" in r else r["writes_seconds"] + r["maintenance_seconds"] for r in log]
    rss = [int(re.findall(r"Maximum resident set size \(kbytes\): (\d+)", (Path(d).parent / "run.log").read_text())[-1])
           for d, _ in parts]
    seg = log[-1]["segments"]
    over = None if arm in Z.W090_TIMED else sum(
        S.seg_bytes(s, "hnsw" if arm == "HNSW" else "x", "IVF" if arm == "IVF5" else arm) for s in seg)
    ev = [v for t, v in per.items() if int(t) >= 1]
    mean = lambda k: float(np.mean([v[k] for v in ev])) if all(v[k] is not None for v in ev) else None
    return {"per_batch": per, "mean_W": mean("W"), "mean_latency_ms": mean("latency_ms"),
            "maintenance_seconds_per_batch": float(np.mean(cost[1:])), "maintenance_seconds_total_1_20": float(np.sum(cost[1:])),
            "batch0_seconds": cost[0], "peak_rss_gb": max(rss) * 1024 / 1e9, "segments_at_20": len(seg),
            "plain_live_at_20": sum(s["live"] for s in seg if s.get("appendable")),
            "index_overhead_bytes_per_point": None if over is None else over / log[-1]["live"]}


def main():
    p = argparse.ArgumentParser()
    for a in ("inputs", "root", "out"):
        p.add_argument("--" + a, required=True)
    a = p.parse_args()
    runs = json.loads(Path(a.inputs).read_text())["runs"]
    out = {arm: describe(arm, [e for e in runs if e["arm"] == arm], a.root) for arm in dict.fromkeys(e["arm"] for e in runs)}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
