#!/usr/bin/env python3
"""Descriptive decomposition of Qdrant HNSW's A9 work into unindexed tail and graph (found 2026-12-16, post hoc).

    a9_hnsw_tail.py > ../derived/a9_hnsw_tail.json        (run from this directory)

Every input is frozen: derived/primary_A9.json (per-batch W), derived/a9_plain_tail.json (plain rows per batch) and the
agreed A9-PG output. No decision is recomputed. "graph" is W minus the plain rows that every query scans. The tail's rows
also contribute to recall, so R_graph is not a measurement of a fully indexed Qdrant."""
import json
from pathlib import Path

FB = Path(__file__).resolve().parent.parent
norm = lambda s: s.replace("_", "").replace("-", "").lower()
mean = lambda v: sum(v) / len(v) if v else None
Q = json.loads((FB / "derived/primary_A9.json").read_text())
P = json.loads((FB / "pg_task43_independent/outputs-20261216/A9_PG_independent.json").read_text())
TAIL = {(r["dataset"], r["workload"]): {b["batch"]: b["plain"] for b in r["batches"]}
        for r in json.loads((FB / "derived/a9_plain_tail.json").read_text())["runs"]
        if r["arm"] == "HNSW" and not r["plan_variant"]}
PG = {(c["dataset"], c["workload"], norm(c["X"]), norm(c["Y"]), c["metric"]): c for c in P["comparisons"] if c["panel"] == "test"}
out = []
for c in Q["comparisons"]:
    if c["Y"] != "HNSW" or c["variant"] != "primary" or c["dataset"].startswith("llama"):
        continue
    key = (c["dataset"], c["workload"])
    used = [b for b in c["batches"] if None not in (c["per_batch"][str(b)]["X"], c["per_batch"][str(b)]["Y"])]  # both attain
    rows = [(c["per_batch"][str(b)]["X"], c["per_batch"][str(b)]["Y"], TAIL[key][b]) for b in used]
    x, y, t = (list(v) for v in zip(*rows))
    assert abs(mean(x) / mean(y) / c["R"] - 1) < 1e-9          # the frozen estimator's point value
    pg = PG.get((*key, norm(c["X"]), "hnsw", c["metric"]))
    r = {"dataset": key[0], "workload": key[1], "X": c["X"], "metric": c["metric"], "decision_qdrant": c["decision"],
         "batches": len(rows), "batches_with_tail": sum(v > 0 for v in t), "tail_rows_max": max(t),
         "R_qdrant": c["R"], "R_postgresql": pg and pg["R"],
         "HNSW_mean": mean(y), "HNSW_mean_batches_with_tail": mean([b for b, v in zip(y, t) if v]),
         "HNSW_mean_batches_without_tail": mean([b for b, v in zip(y, t) if not v])}
    if c["metric"] == "work":
        g = [b - v for b, v in zip(y, t)]
        assert min(g) > 0
        pa = P["per_arm"].get(f"{key[0]}/{key[1]}/20261206/test/1/hnsw")
        r |= {"graph_mean": mean(g), "graph_min": min(g), "graph_max": max(g), "R_graph": mean(x) / mean(g),
              "postgresql_HNSW_mean": mean([pa[str(b)]["W"] for b in used if pa[str(b)]["W"]]) if pa else None}
    out.append(r)
print(json.dumps({"what": __doc__.split("\n")[0], "rows": out}, indent=1))
