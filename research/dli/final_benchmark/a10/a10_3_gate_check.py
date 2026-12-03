"""A10.3 feasibility gate (PREREGISTRATION.md A10.3, frozen): compare the multi-node run with the in-process reference.

    a10_3_gate_check.py --reference REF_RUN --cluster DRIVER_RUN --out GATE.json

Both runs hold batch_NN/rows.jsonl in the same format (`dli_a10_3_reference`, `a10_3_driver.py`). The gate, at the
exhaustive budget (the largest budget in the rows):
  (a) G1 known answer 1.0 in both runs: recall30_g1 = 30 for every query of every batch, so the cluster's recall
      equals the reference's;
  (b) the cluster's summed work counter (`scored_total` = usage.hardware.dli_scored) equals the in-process 2-shard
      total for every query.
Completeness: both runs have the same (batch, set, query, budget) rows. Reported, not gated: agreement of work and
recall over the whole budget grid, and mean work per budget.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

TOP = 30


def load(run):
    rows = {}
    for f in sorted(Path(run).glob("batch_*/rows.jsonl")):
        b = int(f.parent.name.split("_")[1])
        for line in open(f):
            r = json.loads(line)
            rows[(b, r["set"], r["query"], r["budget"])] = r
    return rows


def check(reference, cluster):
    ref, clu = load(reference), load(cluster)
    g = {"reference_rows": len(ref), "cluster_rows": len(clu)}
    g["complete"] = bool(ref) and set(ref) == set(clu)
    exhaustive = max(k[3] for k in ref) if ref else None
    g["exhaustive_budget"] = exhaustive
    ex = [k for k in ref if k[3] == exhaustive]
    g["exhaustive_rows"] = len(ex)
    g["known_answer_reference"] = bool(ex) and all(ref[k]["recall30_g1"] == TOP for k in ex)
    g["known_answer_cluster"] = bool(ex) and all(k in clu and clu[k]["recall30_g1"] == TOP for k in ex)
    work_bad = [k for k in ex if k not in clu or clu[k]["scored_total"] != ref[k]["scored_total"]]
    g["work_equal_at_exhaustive"] = bool(ex) and not work_bad
    g["work_mismatches_at_exhaustive"] = [list(k) for k in work_bad[:20]]
    both = [k for k in ref if k in clu]
    g["grid_rows_work_equal"] = sum(ref[k]["scored_total"] == clu[k]["scored_total"] for k in both)
    g["grid_rows_recall_equal"] = sum(ref[k]["recall30_g1"] == clu[k]["recall30_g1"] for k in both)
    mean = collections.defaultdict(lambda: [0, 0, 0])
    for k in both:
        m = mean[k[3]]
        m[0] += ref[k]["scored_total"]; m[1] += clu[k]["scored_total"]; m[2] += 1
    g["mean_work_by_budget"] = {str(b): {"reference": m[0] / m[2], "cluster": m[1] / m[2]} for b, m in sorted(mean.items())}
    g["pass"] = all(g[k] for k in ("complete", "known_answer_reference", "known_answer_cluster", "work_equal_at_exhaustive"))
    return g


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reference", required=True)
    p.add_argument("--cluster", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    g = check(a.reference, a.cluster)
    Path(a.out).write_text(json.dumps(g, indent=1))
    print(json.dumps({k: v for k, v in g.items() if not isinstance(v, (dict, list))}))
    sys.exit(0 if g["pass"] else 1)


if __name__ == "__main__":
    main()
