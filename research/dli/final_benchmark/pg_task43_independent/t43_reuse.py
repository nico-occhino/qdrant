#!/usr/bin/env python3
"""Independent analyzer for the PostgreSQL page-reuse check (parts B1 and B2 of the metric follow-up).

    t43_reuse.py --inputs reuse-inputs.json --dir DIR [--host HOST] --released MPG_independent.json --out OUT.json

Written on the Qdrant side from `task43/metrics/PROTOCOL_2026-12-16.md`, `ANALYSIS_B_2026-12-17.md` (at 92ffc2d, before the
output existed), `REUSE_FAILURE_2026-12-16.md`, `JOBS_2026-12-16.md` and the collection drivers `tools/pg_metrics.py` and
`tools/pg_metrics_mpg.py`. Not opened: `tools/pg_reuse_analysis.py`, its test, its job script and any output.

Readings where the note leaves room:
* "models that differ, by publication position": the publications of all batches form one list per setting; position i is
  compared with position i; positions present in one setting only count as differing.
* "identical answers": the ordered id lists are equal. Equality as sets and equality of all three are reported too.
* order ratio: the point estimator on that order's 20 cells.
"""
import argparse
import hashlib
import json
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from t43_secondary import Archive, need

BATCHES, BUDGETS, EXHAUSTIVE = (5, 10, 15, 20), (5000, 10000, 20000, 40000, 80000), 2000000
SWITCHED = {"recycle_drained_buffer", "recycle_buffer_anchors", "recycle_metadata"}     # what page reuse turns on (protocol, B)
ORDERS, SETTINGS = ("off-on", "on-off"), ("off", "on")
K, NQ, SEED, RESAMPLES = 30, 250, 20261204, 10_000
BASE, MIB = 423_067_648, 1 << 20
KNOB = {"e1": 28000, "dli_best": 20000}
FRACTION = {"1/1": 1, "1/2": 2, "1/4": 4}


def median(x):
    """Zero-based order statistic floor(n/2) along the last axis."""
    k = x.shape[-1] // 2
    return np.partition(x, k, axis=-1)[..., k]


def cap(total, d):
    """ceil_MiB(B + F / d) in exact integers."""
    return -(-(BASE * d + total) // (d * MIB)) * MIB


# ---------- B1 ----------

def load_setting(a, arm, setting):
    grid = BUDGETS + (EXHAUSTIVE,)
    c = json.loads(a.text(f"config-{setting}.json"))
    need(c["arm"] == arm and c["page_reuse"] is (setting == "on") and c["metric"] == "cosine" and c["threads"] == 1
         and tuple(c["eval_batches"]) == BATCHES and tuple(c["grid"]) == grid and c["last_batch"] == 20
         and (c["query_start"], c["query_end"]) == (0, NQ), "config differs from the protocol", a.path, setting)
    g = json.loads(a.text(f"{setting}/gates.json"))
    need(g["pass"] is True and g["arm"] == arm and g["S"] == 1, "gates failed", a.path, setting)
    ties = {}
    for o in a.records(f"{setting}/oracle.jsonl"):
        need(o["independent_agrees"] is True and (o["batch"], o["query"]) not in ties, "oracle", a.path, setting)
        ties[(o["batch"], o["query"])] = set(o["ties"])
    rows = {}
    for r in a.records(f"{setting}/rows.jsonl"):
        key = (r["batch"], r["budget"], r["query"])
        need(key not in rows and r["arm"] == arm and r["S"] == 1 and r["k_eff"] == K, "row repeated or foreign", a.path, key)
        hits = min(K, len(set(r["ids"]) & ties[key[0], key[2]]))
        need(hits == r["recall30_g1"] and len(r["ids"]) == len(set(r["ids"])) == K, "hits differ from the oracle", a.path, key)
        need(sum(r["index_scored"]) + sum(r["executor_scored"]) == r["scored_total"] == sum(r["shard_scored"]) > 0
             and r["shard_server_ns"][0] > 0, "work or time invalid", a.path, key)
        need(key[1] != EXHAUSTIVE or hits == K, "exhaustive budget misses the top 30", a.path, key)
        rows[key] = {"ids": r["ids"], "hits": hits, "work": r["scored_total"], "ns": r["shard_server_ns"][0]}
    need(set(rows) == {(t, b, q) for t in BATCHES for b in grid for q in range(NQ)}, "rows missing", a.path, setting)
    live, models = [], []
    for b in a.records(f"{setting}/batches.jsonl"):
        live.append((b["batch"], b["live_sha256_u32le"]))
        for p in b["shards"][0]["publications"]:
            models.append(p.get("model_sha256"))
    need([t for t, _ in live] == list(range(21)), "batches missing", a.path, setting)
    c = json.loads(a.text(f"{setting}/census.json"))
    on = {o.split("=")[0] for o in c["options"] if o.endswith("=true")} & SWITCHED
    need(on == (SWITCHED if setting == "on" else set()), "page-reuse options differ from the setting", a.path, setting, sorted(on))
    other = sorted(o for o in c["options"] if o.split("=")[0] not in SWITCHED)
    return {"rows": rows, "live": live, "models": models, "other_options": other, "index_bytes": c["index_bytes"],
            "unreachable_pages": c["census"]["unclassified_unreachable_pages"], "reusable_pages": c["census"]["reusable_pages"]}


def load_pair(task):
    e, path, host = task
    a = Archive(path, e["sha256sums_sha256"], host)
    need(not a.has("FAILED.json") and json.loads(a.text("driver_complete.json"))["complete"] is True, "run incomplete", path)
    d = {s: load_setting(a, e["arm"], s) for s in SETTINGS}
    need(d["off"]["live"] == d["on"]["live"], "live sets differ between settings", path)
    need(d["off"]["other_options"] == d["on"]["other_options"], "another index option differs between settings", path)
    return (e["workload"], e["arm"], e["order"]), d


def latency_cells(d):
    """{setting: {batch: int64[budget, query]}} of the timed budgets."""
    return {s: {t: np.array([[d[s]["rows"][t, b, q]["ns"] for q in range(NQ)] for b in BUDGETS]) for t in BATCHES}
            for s in SETTINGS}


def bootstrap(orders, resamples):
    """Point and percentile interval; `orders` is a list of latency_cells. One query draw per batch serves everything."""
    stack = {t: np.stack([np.stack([o[s][t] for s in SETTINGS]) for o in orders]) for t in BATCHES}   # order, setting, budget, q
    logs = lambda x: np.log(median(x)[:, 1] / median(x)[:, 0])                                          # order, budget
    point = float(np.exp(np.mean([logs(stack[t]) for t in BATCHES])))
    rng, out = np.random.default_rng(SEED), np.empty(resamples)
    for i in range(resamples):
        out[i] = np.exp(np.mean([logs(stack[t][..., rng.integers(0, NQ, NQ)]) for t in BATCHES]))
    return point, [float(x) for x in np.percentile(out, [2.5, 97.5])]


def describe(d, lat):
    off, on = d["off"], d["on"]
    pairs = [(off["rows"][k], on["rows"][k]) for k in sorted(off["rows"])]
    same = lambda f: sum(f(a, b) for a, b in pairs)
    ids, hits, work = (lambda a, b: a["ids"] == b["ids"]), (lambda a, b: a["hits"] == b["hits"]), (lambda a, b: a["work"] == b["work"])
    n = max(len(off["models"]), len(on["models"]))
    pad = lambda m: m + [None] * (n - len(m))
    per = {s: {str(t): {str(b): {"mean_recall": float(np.mean([d[s]["rows"][t, b, q]["hits"] / K for q in range(NQ)])),
                                 "mean_work": float(np.mean([d[s]["rows"][t, b, q]["work"] for q in range(NQ)]))}
                        for b in BUDGETS + (EXHAUSTIVE,)} for t in BATCHES} for s in SETTINGS}
    return {"rows": len(pairs), "identical_answers": same(ids), "identical_recall": same(hits), "identical_work": same(work),
            "identical_all": same(lambda a, b: ids(a, b) and hits(a, b) and work(a, b)),
            "identical_answer_sets": same(lambda a, b: set(a["ids"]) == set(b["ids"])),
            "publications": {s: len(d[s]["models"]) for s in SETTINGS},
            "differing_models": [i for i, (a, b) in enumerate(zip(pad(off["models"]), pad(on["models"]))) if a != b],
            "index_bytes": {s: d[s]["index_bytes"] for s in SETTINGS}, "index_ratio": on["index_bytes"] / off["index_bytes"],
            "unreachable_pages": {s: d[s]["unreachable_pages"] for s in SETTINGS},
            "reusable_pages": {s: d[s]["reusable_pages"] for s in SETTINGS}, "per_batch_budget": per,
            "latency_ratio": float(np.exp(np.mean([np.log(median(lat["on"][t]) / median(lat["off"][t])) for t in BATCHES])))}


def cell(task):
    (wl, arm), by_order, resamples = task
    lat = {o: latency_cells(by_order[o]) for o in ORDERS}
    need(by_order[ORDERS[0]]["off"]["live"] == by_order[ORDERS[1]]["off"]["live"], "live sets differ between orders", wl, arm)
    r, ci = bootstrap([lat[o] for o in ORDERS], resamples)
    return {"workload": wl, "arm": arm, "latency_ratio": r, "ci95": ci,
            "decision": "within tolerance" if ci[0] >= 0.95 and ci[1] <= 1.05 else "author decides",
            "orders": {o: describe(by_order[o], lat[o]) for o in ORDERS}}


# ---------- B2 ----------

def evaluation(e, path, host, released):
    a = Archive(path, e["sha256sums_sha256"], host)
    arm, limit = e["arm"], cap(e["F"], FRACTION[e["f"]])
    need(e["knob"] == KNOB[arm] and e["limit"] == limit, "knob or cap differs from the rule", path, limit)
    h = json.loads(a.text("cgroup-host.json"))
    o = h["observation"]
    need(h["limit_verified"] is True and h["requested_bytes"] == limit == o["memory_limit_bytes"] == o["memory_plus_swap_limit_bytes"]
         and o["peak_charged_bytes"] <= limit, "cap not enforced", path)
    need(json.loads(a.text("eval/gate.json")) == {"pass": True, "inconsistent_rows": 0}, "evaluation gate", path)
    p = json.loads(a.text("eval/passes.json"))
    need((p["arm"], p["knob"], p["batch"], p["cgroup_limit_bytes"]) == (arm, KNOB[arm], 20, limit), "passes header", path)
    rows = defaultdict(dict)
    for r in a.records("eval/rows.jsonl"):
        need(r["query"] not in rows[r["pass"]] and r["arm"] == arm and r["knob"] == KNOB[arm] and r["consistent"] is True
             and r["recall30_g1"] == r["build_recall30_g1"] and r["client_ns"] > 0, "row invalid", path, r["pass"], r["query"])
        rows[r["pass"]][r["query"]] = r
    need(len(rows) == 3 and all(set(x) == set(range(1000)) for x in rows.values()), "rows missing", path)
    first = rows[min(rows)]
    out = []
    for rec in p["passes"]:
        x = rows[rec["pass"]]
        need(all((x[q]["recall30_g1"], x[q]["scored"]) == (first[q]["recall30_g1"], first[q]["scored"]) for q in x), "passes differ", path)
        ns = sorted(r["client_ns"] for r in x.values())
        v = {"arm": arm, "f": e["f"], "pass": rec["pass"], "mean_recall": float(np.mean([r["recall30_g1"] / K for r in x.values()])),
             "p50_ms": ns[500] / 1e6, "p95_ms": ns[950] / 1e6, "mean_scored": float(np.mean([r["scored"] for r in x.values()])),
             "server_read_bytes": rec["server_read_bytes"], "server_major_faults": rec["server_major_faults"],
             "cgroup_peak": rec["cgroup_peak"], "F": e["F"], "cap": limit}
        # the driver records the averaged median; the note reports s[500]
        need(abs(v["mean_recall"] - rec["mean_recall"]) < 1e-12 and abs((ns[499] + ns[500]) / 2e6 - rec["p50_client_ms"]) < 1e-9
             and abs(v["p95_ms"] - rec["p95_client_ms"]) < 1e-9, "recorded pass differs from its rows", path, rec["pass"])
        v["released"] = released[arm, FRACTION[e["f"]], rec["pass"]]
        out.append(v)
    return out


def released_values(mpg):
    """{(arm, d, pass)} of the released capped runs, from this side's agreed M-PG output."""
    r, out = mpg["results"], {}
    F = {b["arm"]: b["F_bytes"] for b in r["builds"]}
    for e in r["evals"]:
        for p, c in zip(e["passes"], e["recorded"]):
            need(p["pass"] == c["pass"], "released passes out of order")
            out[e["arm"], round(1 / e["f"]), p["pass"]] = {
                "mean_recall": p["mean_recall_g1"], "p50_ms": p["p50_client_ms"], "p95_ms": p["p95_client_ms"],
                "mean_scored": p["mean_scored"], "server_read_bytes": c["server_read_bytes"],
                "server_major_faults": c["server_major_faults"], "cgroup_peak": c["cgroup_peak"], "F": F[e["arm"]],
                "cap": e["cap"]["limit_bytes"]}
    return out


def analyze(inputs, base, host, mpg, resamples=RESAMPLES, workers=4):
    need(inputs["study"] == "page-reuse" and inputs["complete"] is True, "input list")
    keys = [(e["workload"], e["arm"], e["order"]) for e in inputs["b1"]]
    need(sorted(keys) == sorted((w, a, o) for w in ("W1", "W2") for a in KNOB for o in ORDERS), "B1 runs differ from the protocol")
    need(sorted((e["arm"], e["f"]) for e in inputs["b2"]) == sorted((a, f) for a in KNOB for f in FRACTION), "B2 runs")
    need(len({e["job"] for e in inputs["b1"] + inputs["b2"]}) == 14, "a job is listed twice")
    with Pool(workers) as pool:
        cells = defaultdict(dict)
        for (wl, arm, order), d in pool.imap_unordered(load_pair, [(e, f"{base}/{e['dir']}", host) for e in inputs["b1"]]):
            cells[wl, arm][order] = d
        b1 = pool.map(cell, [(k, cells[k], resamples) for k in sorted(cells)], chunksize=1)
    live = {(wl, arm): c["off-on"]["off"]["live"] for (wl, arm), c in cells.items()}
    need(all(live[w, "e1"] == live[w, "dli_best"] for w in ("W1", "W2")), "live sets differ between arms")
    rel = released_values(mpg)
    return {"study": "page-reuse", "seed": SEED, "resamples": resamples, "b1": b1,
            "b2": [v for e in inputs["b2"] for v in evaluation(e, f"{base}/{e['dir']}", host, rel)]}


def main():
    p = argparse.ArgumentParser()
    for x in ("inputs", "dir", "released", "out"):
        p.add_argument("--" + x, required=True)
    p.add_argument("--host")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    blob = Path(a.inputs).read_bytes()
    out = analyze(json.loads(blob), a.dir, a.host, json.loads(Path(a.released).read_text()), workers=a.workers)
    out["inputs_sha256"] = hashlib.sha256(blob).hexdigest()
    text = json.dumps(out, indent=1, sort_keys=True, allow_nan=False) + "\n"
    Path(a.out).write_text(text)
    print(hashlib.sha256(text.encode()).hexdigest(), a.out)


if __name__ == "__main__":
    main()
