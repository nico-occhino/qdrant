"""A10.2 memory-budget helpers (PREREGISTRATION.md A10.2, A10.7).

    a10_2_tools.py knob    --rows BATCH/rows.jsonl --policy P --set S --out knob.json
    a10_2_tools.py compare --timed BATCH/timed_rows.jsonl --memory EVAL/memory_rows.jsonl --policy P --knob K --out c.json
    a10_2_tools.py summary --memory EVAL/memory_rows.jsonl --passes EVAL/memory_passes.json --out s.json

* knob: the arm's frozen unlimited-memory W@0.90 grid point at the snapshot batch: the smallest knob whose mean G1
  recall (recall30_g1 / 30) over the set's queries is >= 0.90, from the full-memory build job's work replay. No knob
  reaching 0.90 is an error.
* compare: the reopened snapshot must answer as the build did. For every query, the memory evaluation's recall30_g1
  in every pass equals the build's timed replay at the knob (same flushed copy, same search path).
* summary: per pass, mean Recall@30 (G1), p50 / p95 latency (ms) and major page faults; peak RSS.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

TOP = 30
TARGET = 0.90


def read(path):
    return [json.loads(line) for line in open(path)]


def knob(rows, policy, set_name):
    by = collections.defaultdict(list)
    for r in rows:
        if r["policy"] == policy and r["set"] == set_name:
            by[r["budget"]].append(r["recall30_g1"])
    means = {b: sum(v) / (TOP * len(v)) for b, v in sorted(by.items())}
    for b, v in sorted(by.items()):
        # Correction C1: decided exactly on integer hits, sum * 10 >= 9 * TOP * n (mean >= 0.90).
        if sum(v) * 10 >= 9 * TOP * len(v):
            return {"knob": b, "mean_recall": means[b], "grid": means}
    raise SystemExit(f"no grid point reaches {TARGET}: {means}")


def compare(timed, memory, policy, k):
    ref = {(r["set"], r["query"]): r["recall30_g1"] for r in timed if r["policy"] == policy and r["budget"] == k}
    bad, checked = [], 0
    for r in memory:
        key = (r["set"], r["query"])
        checked += 1
        if r["budget"] != k or ref.get(key) != r["recall30_g1"]:
            bad.append([r["pass"], *key])
    passes = {r["pass"] for r in memory}
    complete = bool(ref) and all(len([r for r in memory if r["pass"] == p]) == len(ref) for p in passes)
    return {"checked": checked, "mismatches": bad[:20], "mismatch_count": len(bad), "complete": complete,
            "pass": complete and not bad}


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def summary(memory, passes):
    by = collections.defaultdict(list)
    for r in memory:
        by[r["pass"]].append(r)
    faults = {p["pass"]: p["major_faults"] for p in passes["passes"]}
    out = []
    for p, rs in sorted(by.items()):
        lat = [r["elapsed_ns"] / 1e6 for r in rs]
        out.append({"pass": p, "queries": len(rs), "recall30_g1": sum(r["recall30_g1"] for r in rs) / len(rs) / TOP,
                    "p50_ms": pct(lat, 0.50), "p95_ms": pct(lat, 0.95), "major_faults": faults.get(p)})
    return {"passes": out, "peak_rss_kib": passes["peak_rss_kib"]}


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("knob"); k.add_argument("--rows"); k.add_argument("--policy"); k.add_argument("--set"); k.add_argument("--out")
    c = sub.add_parser("compare"); c.add_argument("--timed"); c.add_argument("--memory"); c.add_argument("--policy")
    c.add_argument("--knob", type=int); c.add_argument("--out")
    s = sub.add_parser("summary"); s.add_argument("--memory"); s.add_argument("--passes"); s.add_argument("--out")
    a = p.parse_args()
    if a.cmd == "knob":
        res = knob(read(a.rows), a.policy, a.set)
    elif a.cmd == "compare":
        res = compare(read(a.timed), read(a.memory), a.policy, a.knob)
    else:
        res = summary(read(a.memory), json.loads(Path(a.passes).read_text()))
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, (dict, list))} or res)[:400])
    sys.exit(0 if res.get("pass", True) else 1)


if __name__ == "__main__":
    main()
