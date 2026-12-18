#!/usr/bin/env python3
"""Independent analyzer for the PostgreSQL primary studies W3-W5, A9 and A14.3.

    t43_primary.py --inputs INPUTS.json --place '$OUT=DIR' [--place '$ROOT=DIR'] [--host HOST] --out OUT.json

Written on the Qdrant side from these PostgreSQL documents: `primary/FREEZE_2026-12-13.md`, `AMENDMENT_2026-12-14.md`,
`RECOVERY_2026-12-15.md`, `IVFFLAT_EMPTY_2026-12-15.md` (1747905), `ANALYSIS_NOTE_2026-12-15.md` (3fe9297) and
`peer-interfaces/DEC16.md`, `DEC20.md`. Raw field names come from the collection drivers (`task43_dpg.py` and the query
helpers it calls, `tools/pg_primary_static.py`). Not opened: `tools/pg_primary_analysis.py`, `tools/pg_primary_inputs.py`,
`tools/pg_delete_analysis.py`, their tests, `tools/pg_ivf_empty.py`, `tools/pg_ivf_empty_report.py` and
`IVFFLAT_EMPTY_COUNTS_2026-12-15.csv`.

Empty replies. Both rules are author decisions taken after the rows were seen; disclose them beside the results.
* IVFFlat, only in the ten windows in NAMED: a row with ids = [] needs exactly one matching "measured" record in
  `empty_replies.jsonl` (both aggregates null or both [], the single trace "IVFFlat candidate distance calls=0",
  executor count 0, the row's own server time). `empty_counts.json` must list every (batch, probes) cell once and equal
  the audited records, warm-up and measured apart.
* S-LMI and S-LMI/4, in any window: ids = [] is valid with index, executor, delta and total work all zero. These arms
  have no audit file: the evidence is the driver's in-run check and the counters in the row.
* For both: zero hits, k_eff 30, a positive time, never at the exhaustive setting. An admitted empty row is an ordinary
  row: recall 0, work 0, its measured time, in every denominator and every bootstrap draw.
* Any other empty reply, zero work with ids, or work without ids rejects the input. Rows of the ten original IVFFlat
  attempts are never read: an input list that admits one of those jobs is refused.

A9 metric follow-up (study "a9-metrics"): AG News (Euclidean) and Llama (inner product), from `metrics/PROTOCOL_2026-12-16.md`
part A and `metrics/ANALYSIS_A_2026-12-17.md`. Not opened: `tools/pg_metrics_analysis.py` and its test. The tie sets are the
recorded ones; `tie_sets` counts the (batch, query) pairs whose recorded tie set differs between arms (reported, no gate).

Estimators, bootstrap and decision rules are `t43_independent.py`, unchanged. The 50,000-vector scan is A12's.
"""
import argparse
import hashlib
import json
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import t43_independent as T
from t43_secondary import Archive, at_fixed

K, NQ = 30, 1000
CANDIDATES = [1000, 2000, 3500, 5000, 7000, 10000, 14000, 20000, 28000, 40000, 50000, 56000, 80000, 113000, 160000,
              226000, 320000, 2000000]
PROBES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 10000]
EF = [30, 45, 64, 90, 128, 181, 256, 362, 512, 724, 1000]
GRID = {"e1": CANDIDATES, "dli_best": CANDIDATES, "cli": CANDIDATES, "ccli": CANDIDATES, "slmi": PROBES, "slmi4": PROBES,
        "ivfflat": PROBES, "hnsw": EF}
EXHAUSTIVE = {a: g[-1] for a, g in GRID.items() if a != "hnsw"}
STATIC = ("slmi", "slmi4")
FIELDS = ("hits", "work", "iwork", "rerank", "lat")
ZERO_TRACE = ["IVFFlat candidate distance calls=0"]
# The recovery table's ten failed jobs, and the window of the frozen plan that contains each failing batch and query.
NAMED = {("W4", "4:6", "0:1000"): "26516056", ("W4", "8:10", "0:1000"): "26516033",
         ("W5", "0:2", "100:1000"): "26516309", ("W5", "2:4", "0:1000"): "26516071",
         ("W5", "4:6", "0:1000"): "26516057", ("W5", "8:10", "0:1000"): "26516034",
         ("W5", "10:12", "0:1000"): "26516019", ("W5", "12:14", "0:1000"): "26516011",
         ("W5", "14:16", "0:1000"): "26516009", ("W5", "18:20", "0:1000"): "26511683"}
W_ARMS = ("e1", "dli_best", "slmi", "ivfflat", "hnsw")
W3_SEEDS, W3_PANELS = (20261201, 20261205), ("mq", "ids", "ood")
COSINE = ("imagenet-align-640-normalized", "arxiv-nomic-768-normalized", "landmark-nomic-768-normalized",
          "coco-nomic-768-normalized", "dreams")
NATIVE = ("agnews-mxbai-1024-euclidean", "llama-128-ip")
A9_ARMS = ("e1", "dli_best", "hnsw", "slmi4", "cli", "ccli")
METRIC_ARMS = ("e1", "dli_best", "slmi4", "hnsw")
METRIC = {"agnews-mxbai-1024-euclidean": ("euclid", 1024), "llama-128-ip": ("dot", 128)}
REPLICABLE = ("supported", "not supported", "better", "worse", "equivalent")
UNSUPPORTED = "metric not supported by the measured build"
LLAMA_GAP = "incomplete: window b10-20 failed the mutual tie containment gate"


class Rejected(ValueError):
    """The input breaks an admission rule; nothing is analysed."""


def need(ok, *why):
    if not ok:
        raise Rejected(" | ".join(str(w) for w in why))


def count(x):
    """A non-negative int that is not a bool."""
    return type(x) is int and x >= 0


def span(s):
    lo, hi = (int(x) for x in s.split(":"))
    return lo, hi


def job_id(j):
    return str(j).split(".")[0]


# ---------- what each study consists of ----------
# A series is (dataset, workload, seed, panel, S, arm).

def expected(study, anchor):
    """{series: evaluated batches} that must be complete before the study is analysed."""
    out = {}
    if study == "w3-w5":
        for arm in W_ARMS:
            for seed in W3_SEEDS:
                for panel in W3_PANELS:
                    out[(anchor, "W3", seed, panel, 1, arm)] = range(0, 20)
            for wl in ("W4", "W5"):
                out[(anchor, wl, 20261201, "test", 1, arm)] = range(0, 21)
    elif study == "a9":
        for wl in ("W1", "W2"):
            for ds in COSINE:
                for arm in A9_ARMS:
                    out[(ds, wl, 20261206, "test", 1, arm)] = range(0, 21)
            for ds in NATIVE:
                if (ds, wl) != ("llama-128-ip", "W1"):
                    out[(ds, wl, 20261206, "test", 1, "hnsw")] = range(0, 21)
    elif study == "a9-metrics":
        for ds in NATIVE:
            for wl in ("W1", "W2"):
                for arm in METRIC_ARMS:
                    out[(ds, wl, 20261206, "test", 1, arm)] = range(0, 21)
    elif study == "a14.3":
        for arm, shards in (("cli", (1, 2, 4)), ("ccli", (1, 2, 4)), ("hnsw", (2, 4))):
            for S in shards:
                out[(anchor, "W1", 20261201, "test", S, arm)] = range(1, 21)
    else:
        need(False, "unexpected study", study)
    return out


def contrasts(study, anchor):
    """(family, family size, X series, Y series, metric, confirmatory) in a fixed order."""
    both = ("work", "latency")
    if study == "w3-w5":
        streams = [(anchor, "W3", s, p, 1) for s in W3_SEEDS for p in W3_PANELS]
        streams += [(anchor, wl, 20261201, "test", 1) for wl in ("W4", "W5")]
        for s in streams:
            yield "W3-W5-A", 5, s + ("dli_best",), s + ("e1",), "work", s[1] == "W3"
            for y in ("slmi", "ivfflat", "hnsw"):
                for m in both:
                    yield "W3-W5-B", 30, s + ("dli_best",), s + (y,), m, s[1] == "W3"
    elif study in ("a9", "a9-metrics"):
        for ds in COSINE if study == "a9" else NATIVE:
            for wl in ("W1", "W2"):
                s = (ds, wl, 20261206, "test", 1)
                yield "A9-A", 14, s + ("dli_best",), s + ("e1",), "work", True
                for y in ("hnsw", "slmi4"):
                    for m in both:
                        yield "A9-B", 56, s + ("dli_best",), s + (y,), m, True
                if study == "a9-metrics":
                    continue                        # no CLI or C-CLI here; the family sizes stay 14 and 56
                for x in ("cli", "ccli"):
                    for y in ("dli_best", "hnsw", "slmi4"):
                        yield "A9-C", 70, s + (x,), s + (y,), "work", True
                yield "A9-C", 70, s + ("ccli",), s + ("cli",), "work", True
    else:
        s = (anchor, "W1", 20261201, "test")
        for arm in ("cli", "ccli"):
            for S in (2, 4):
                for y in (s + (1, arm), s + (S, "hnsw")):
                    for m in both:
                        yield "D-CLI", 16, s + (S, arm), y, m, True


def unavailable(study):
    if study != "a9":
        return []
    out = [{"dataset": ds, "workload": wl, "arm": arm, "reason": UNSUPPORTED}
           for ds in NATIVE for wl in ("W1", "W2") for arm in A9_ARMS if arm != "hnsw"]
    return out + [{"dataset": "llama-128-ip", "workload": "W1", "arm": "hnsw", "reason": LLAMA_GAP}]


def name(series):
    return "/".join(str(x) for x in series)


# ---------- input list ----------

def check_list(inputs):
    """Identity checks before any archive is opened. Returns {series: [entries]}."""
    study = inputs["study"]
    need(inputs.get("complete") is True, "input list is not complete")
    jobs = [job_id(e["job"]) for e in inputs["runs"]]
    need(len(jobs) == len(set(jobs)), "a job is listed twice")
    rejected = {job_id(e["job"]): e for e in inputs.get("not_admitted", [])}
    originals = set(NAMED.values())
    need(not set(jobs) & originals, "original failed attempt admitted", sorted(set(jobs) & originals))
    need(not set(jobs) & set(rejected), "job both admitted and rejected", sorted(set(jobs) & set(rejected)))
    anchors = {e["dataset"] for e in inputs["runs"]}
    need(study in ("a9", "a9-metrics") or len(anchors) == 1, "more than one dataset", sorted(anchors))
    want = expected(study, next(iter(anchors)))
    out, plans, named = defaultdict(list), {}, {}
    if study == "a9-metrics":
        need(not rejected and len({e["build"] for e in inputs["runs"]}) == 1, "a failed window, or more than one build")
        for e in inputs["runs"]:
            need((e["metric"], e["dimension"]) == METRIC.get(e["dataset"]), "wrong metric or dimension", e["job"])
    for e in inputs["runs"]:
        s = (e["dataset"], e["workload"], int(e["seed"]), e["panel"], int(e["S"]), e["arm"])
        need(s in want, "run outside the study", e["job"], name(s))
        need(list(e["grid"]) == GRID[e["arm"]], "grid differs from the freeze", e["job"])
        need(plans.setdefault(s[:3], e["plan_sha256"]) == e["plan_sha256"], "plans differ within a workload", name(s))
        if e["arm"] == "ivfflat" and (w := (e["workload"], e["batches"], e["queries"])) in NAMED:
            named[w] = job_id(e["job"])
        out[s].append(e)
    need(set(out) == set(want), "series missing", sorted(name(s) for s in set(want) - set(out)))
    for window, original in NAMED.items() if study == "w3-w5" else ():
        need(window in named, "named window has no replacement", window)
        need(original in rejected, "original attempt missing from not_admitted", original)
        j, seen = original, set()
        while j in rejected and j not in seen:         # original -> replacement (-> a later replacement)
            seen.add(j)
            j = job_id(rejected[j].get("replacement_job"))
        need(j == named[window], "replacement_job does not lead to the admitted job", window, original)
    return out


# ---------- rows ----------

def read_audit(records, counts, lo, hi, qlo, qhi, grid):
    """Check the audit files of one named window. Returns {(batch, budget, query): server_ns} of measured empties."""
    seen, tally = {}, {(b, g): {"warmup": 0, "measured": 0} for b in range(lo, hi) for g in grid}
    for a in records:
        key = (a["batch"], a["budget"], a["query"], a["phase"])
        need(a["arm"] == "ivfflat" and a["S"] == 1 and a["set"] == "test" and key[3] in ("warmup", "measured")
             and (a["batch"], a["budget"]) in tally and qlo <= a["query"] < qhi, "audit record out of scope", key)
        need(key not in seen, "duplicate audit record", key)
        ids, dist = a["raw_ids"], a["raw_distances"]
        need((ids is None and dist is None) or (ids == [] and dist == []), "reply is malformed, not empty", key)
        need(a["traces"] == ZERO_TRACE, "no single zero-work trace", key, a["traces"])
        need(count(a["executor_scored"]) and a["executor_scored"] == 0, "executor scored rows", key)
        need(count(a["server_ns"]) and a["server_ns"] > 0, "invalid audited time", key)
        need(key[3] == "warmup" or a["budget"] != grid[-1], "empty reply at the exhaustive setting", key)
        seen[key] = a["server_ns"]
        tally[(a["batch"], a["budget"])][a["phase"]] += 1
    cells = {}
    for c in counts:
        key = (c["batch"], c["budget"])
        need(key in tally and key not in cells, "unexpected or repeated count cell", key)
        need(count(c["warmup"]) and count(c["measured"]), "invalid count", key)
        cells[key] = {"warmup": c["warmup"], "measured": c["measured"]}
    need(cells == tally, "empty_counts.json differs from the audited records",
         [k for k in tally if cells.get(k) != tally[k]][:5])
    return {k[:3]: ns for k, ns in seen.items() if k[3] == "measured"}


def check_row(r, arm, S, audited):
    """Normalise one raw row: (hits, total, index, rerank, ns). `audited` maps (batch, budget, query) to the audited
    time in a named IVFFlat window and is None everywhere else. Time: the client time if load_window set it, else server."""
    key = (r["batch"], r["budget"], r["query"])
    need(r["k_eff"] == K, "k_eff is not 30", key)
    for f in ("index_scored", "executor_scored", "shard_server_ns") + (() if arm in STATIC else ("shard_scored",)):
        need(len(r[f]) == S and all(count(x) for x in r[f]), "invalid counter", f, key)
    index, rerank, total = sum(r["index_scored"]), sum(r["executor_scored"]), r["scored_total"]
    need(count(total) and total == index + rerank, "work components do not add up", key)
    need(arm in STATIC or (sum(r["shard_scored"]) == total), "shard work does not add up", key)
    need(all(x > 0 for x in r["shard_server_ns"]), "invalid time", key)
    ids, hits = r["ids"], r["recall30_g1"]
    need(len(set(ids)) == len(ids) <= K and count(hits) and hits <= len(ids), "invalid reply", key)
    if not ids:
        need(r["budget"] != EXHAUSTIVE.get(arm), "empty reply at the exhaustive setting", key)
        if arm in STATIC:
            need(r["delta_scored"] == 0 and count(r["delta_scored"]), "empty reply with delta work", key)
        else:
            need(arm == "ivfflat" and audited is not None, "empty reply outside the named windows", arm, key)
            need(key in audited, "empty reply without an audited trace", key)
            need(audited[key] == r["shard_server_ns"][0], "row time differs from the audited time", key)
        need(total == index == rerank == hits == 0, "empty reply with work or hits", key)
    else:
        # S-LMI/4 may return rows from the delta alone, so only its total has to be positive.
        need(total > 0 and (arm in STATIC or all(x > 0 for x in r["index_scored"])), "ids returned with zero work", key)
        need(audited is None or key not in audited, "audited as empty but ids returned", key)
    return hits, total, index, rerank, r["_client"] if S > 1 or "_client" in r else r["shard_server_ns"][0]


def load_window(task):
    """One archive -> {"series", "q", "rows": {batch: int64[queries, grid, FIELDS]}, "live", "maintenance", "empty"}."""
    e, series, path, host, *client = task        # client: A14.3 uses the client time at every S, S = 1 included
    _, wl, _, panel, S, arm = series
    grid = GRID[arm]
    pos = {g: i for i, g in enumerate(grid)}
    (lo, hi), (qlo, qhi) = span(e["batches"]), span(e["queries"])
    named = arm == "ivfflat" and (wl, e["batches"], e["queries"]) in NAMED
    a = Archive(path, e["sha256sums_sha256"], host)
    audit = (f"{arm}/empty_replies.jsonl", f"{arm}/empty_counts.json")
    need(all(a.has(f) for f in audit) if named else not any(a.has(f) for f in audit),
         "empty-reply audit outside the named windows, or missing inside them", path)
    need(json.loads(a.text(f"{arm}/gates.json"))["pass"] is True, "window gates failed", path)
    json.loads(a.text(f"{arm}/driver_complete.json"))
    audited = read_audit(a.records(audit[0]), json.loads(a.text(audit[1])), lo, hi, qlo, qhi, grid) if named else None
    ties, tie_hash = {}, {}
    for o in a.records(f"{arm}/oracle.jsonl"):
        need(o["independent_agrees"] is True, "oracle disagreement", path, o["batch"], o["query"])
        ties[(o["batch"], o["query"])] = set(o["ties"])
        tie_hash[(o["batch"], o["query"])] = hashlib.sha256(json.dumps(sorted(o["ties"])).encode()).digest()[:8]
    rows = {t: np.full((qhi - qlo, len(grid), len(FIELDS)), -1, dtype=np.int64) for t in range(lo, hi)}
    empty = defaultdict(int)
    for r in a.records(f"{arm}/rows.jsonl"):
        t, q, b = r["batch"], r["query"], r["budget"]
        need(r["arm"] == arm and r["S"] == S and r["set"] == panel and lo <= t < hi and qlo <= q < qhi and b in pos,
             "row outside its window", path, t, q, b)
        if S > 1 or client == [True]:
            r["_client"] = r["client_elapsed_ns"]
            need(count(r["_client"]) and r["_client"] > 0, "invalid client time", path, t, q, b)
        v = check_row(r, arm, S, audited)
        need((t, q) in ties and v[0] == min(K, len(set(r["ids"]) & ties[(t, q)])), "hits differ from the oracle",
             path, t, q, b)
        need(b != EXHAUSTIVE.get(arm) or (len(r["ids"]) == K and (arm == "ivfflat" or v[0] == K)),
             "exhaustive setting misses the top 30", path, t, q)
        need(rows[t][q - qlo, pos[b], 0] < 0, "row counted twice", path, t, q, b)
        rows[t][q - qlo, pos[b]] = v
        if not r["ids"]:
            empty[(t, b)] += 1
    need(audited is None or sum(empty.values()) == len(audited), "audited empties without a row", path)
    for t, x in rows.items():
        need((x[:, :, 0] >= 0).all(), "missing rows", path, t, int((x[:, :, 0] < 0).sum()))
    live, maintenance = {}, {}
    for b in a.records(f"{arm}/batches.jsonl"):
        t = b["batch"]
        need(live.setdefault(t, b["live_sha256_u32le"]) == b["live_sha256_u32le"], "live sets differ", path, t)
        if lo <= t < hi and qlo == 0:
            maintenance[t] = b["maintenance_seconds"]
    need(qlo > 0 or set(maintenance) == set(range(lo, hi)), "maintenance record missing", path)
    return {"series": series, "q": (qlo, qhi), "rows": rows, "live": live, "maintenance": maintenance, "empty": dict(empty),
            "ties": tie_hash}


def merge(windows, batches, arm):
    """Windows of one series -> ({batch: data}, maintenance, empties); every (batch, query) exactly once."""
    by_t, maintenance, empty = defaultdict(list), {}, defaultdict(int)
    for w in windows:
        for t, x in w["rows"].items():
            by_t[t].append((w["q"], x))
        for t, s in w["maintenance"].items():
            need(t not in maintenance, "two owners of a batch", t)
            maintenance[t] = s
        for c, n in w["empty"].items():
            empty[c] += n
    need(set(by_t) == set(batches), "batches missing or unexpected", sorted(set(by_t) ^ set(batches)))
    data = {}
    for t in sorted(by_t):
        parts = sorted(by_t[t], key=lambda p: p[0])
        ends = [p[0] for p in parts]
        need(ends[0][0] == 0 and ends[-1][1] == NQ and all(x[1] == y[0] for x, y in zip(ends, ends[1:])),
             "query windows do not tile the panel", t, ends)
        x = np.concatenate([p[1] for p in parts])
        data[t] = {"budgets": GRID[arm], "queries": list(range(NQ)), "k": K, "hits": x[:, :, 0],
                   **{f: x[:, :, i].astype(float) for i, f in enumerate(FIELDS) if f != "hits"}}
    return data, maintenance, dict(empty)


# ---------- estimates ----------

def estimator_batches(workload):
    return range(0, 20) if workload == "W3" else range(1, 21)


def arm_batch(d):
    w, info = T.batch_w(d)
    j = T.latency_point(d)
    return {"W": w, "upper": info["kind"] == "upper_bound", "W_index": T.batch_w(d, work_key="iwork")[0],
            "L_ns": T.batch_latency(d), "rerank_mean": None if j is None else float(d["rerank"][:, j].mean()),
            "grid_point": None if j is None else d["budgets"][j]}


def diagnostics(data, maintenance, empty, batches):
    return {"unattained_batches": [t for t in batches if T.batch_w(data[t])[0] is None],
            "nonmonotone_batches": [t for t in batches if (np.diff(data[t]["work"].mean(axis=0)) < 0).any()],
            "maintenance_seconds": {str(t): s for t, s in sorted(maintenance.items())}, "index_bytes": None,
            "empty_replies": [{"batch": t, "budget": b, "measured": n} for (t, b), n in sorted(empty.items())]}


def fixed_work(data, batches):
    ws = [w for t in batches if (w := T.batch_w(data[t])[0]) is not None]
    at = [at_fixed(data[t]) for t in batches]
    ok = [v for v, how in at if how in ("exact", "interpolated")]
    methods = defaultdict(int)
    for _, how in at:
        methods[how] += 1
    return {"mean_W": float(np.mean(ws)) if ws else None, "recall_50k": float(np.mean(ok)) if ok else None,
            "methods": dict(methods)}


def compare(task):
    fam, size, x, y, metric, confirmatory, a, b, shift, resamples = task
    # T.ratio estimates over batches 1-20. W3 has batches 0-19, all in the estimator: shifted by one, then shifted back.
    up = lambda d: {t + shift: v for t, v in d.items()}
    rule = T.decide_fa if fam in ("W3-W5-A", "A9-A") else T.decide_b
    r = T.finish(T.ratio(up(a), up(b), resamples, metric, size), x[5], y[5], fam, size, rule)
    out = {"family": fam, "family_size": size, "X": x[5], "Y": y[5], "dataset": x[0], "workload": x[1], "seed": x[2],
           "panel": x[3], "S_X": x[4], "S_Y": y[4], "metric": metric, "exploratory": "ccli" in (x[5], y[5]), "R": r["R"],
           "decision": r["decision"] if confirmatory else "descriptive", "attained": r["attained_both"],
           "eligible": len(r["batches"])}
    back = lambda ts: [int(t) - shift for t in ts]
    if r["R"] is not None:
        out.update({"ci95": r["ci95"], "ci_bonferroni": r["ci_bonferroni"], "resamples_rejected": r["resamples_not_reached"],
                    "batches": back(t for t, v in r["per_batch"].items() if v["X"] is not None and v["Y"] is not None),
                    "upper_bound_x": back(r["upper_bound_batches"]["A"]), "upper_bound_y": back(r["upper_bound_batches"]["B"]),
                    "per_batch": {str(int(t) - shift): {"X": v["X"], "Y": v["Y"]} for t, v in r["per_batch"].items()}})
        if confirmatory and "decision_before_bound_rule" in r:
            out["decision_before_bound_rule"] = r["decision_before_bound_rule"]
        if metric == "work":
            i = T.ratio(up(a), up(b), resamples, "work", size, work_key="iwork")
            out["index_only"] = {"R": i["R"], "ci95": i["ci95"], "ci_bonferroni": i["ci_bonferroni"],
                                 "attained": i["attained_both"], "eligible": len(i["batches"]),
                                 "resamples_rejected": i["resamples_not_reached"]}
    return out


def tie_sets(windows):
    """Per dataset/workload: (batch, query) pairs, and how many of them have different recorded tie sets between arms."""
    seen = defaultdict(lambda: defaultdict(set))
    for s, ws in windows.items():
        for w in ws:
            for key, h in w["ties"].items():
                seen[f"{s[0]}/{s[1]}"][key].add(h)
    return {k: {"pairs": len(v), "differ": sum(len(h) > 1 for h in v.values())} for k, v in sorted(seen.items())}


def replication(comps):
    cells = defaultdict(dict)
    for c in comps:
        if c["workload"] == "W3":
            cells[(c["dataset"], c["panel"], c["X"], c["Y"], c["metric"])][c["seed"]] = c["decision"]
    out = []
    for (ds, panel, x, y, m), d in cells.items():
        two = [d[s] for s in W3_SEEDS]
        out.append({"dataset": ds, "panel": panel, "X": x, "Y": y, "metric": m, "decisions": two,
                    "replicated": two[0] == two[1] and two[0] in REPLICABLE})
    return out


def analyze(inputs, places, host=None, resamples=T.RESAMPLES, workers=1):
    entries = check_list(inputs)
    study = inputs["study"]
    anchor = inputs["runs"][0]["dataset"]

    def path(d):
        for k, v in places.items():
            d = d.replace(k, v)
        need("$" not in d, "no place given for", d)
        return d
    with Pool(workers) as pool:
        windows = defaultdict(list)
        for w in pool.imap_unordered(load_window, [(e, s, path(e["dir"]), host, study == "a14.3") for s, es in entries.items() for e in es],
                                     chunksize=1):
            windows[w["series"]].append(w)
        live, data, maintenance, empty = {}, {}, {}, {}
        for s, batches in expected(study, anchor).items():
            for w in windows[s]:
                for t, h in w["live"].items():
                    need(live.setdefault(s[:3] + (t,), h) == h, "live sets differ between arms", name(s), t)
            data[s], maintenance[s], empty[s] = merge(windows[s], batches, s[5])
        comps = pool.map(compare, [(fam, size, x, y, m, conf, data[x], data[y], int(x[1] == "W3"), resamples)
                                   for fam, size, x, y, m, conf in contrasts(study, anchor)], chunksize=1)
    extra = {"tie_sets": tie_sets(windows)} if study == "a9-metrics" else {}
    return {**extra, "study": study, "seed": T.SEED, "resamples": resamples, "excluded_k0": {}, "unavailable": unavailable(study),
            "per_arm": {name(s): {str(t): arm_batch(d[t]) for t in estimator_batches(s[1])} for s, d in data.items()},
            "baseline": {name(s): {"0": arm_batch(d[0])} for s, d in data.items() if s[1] != "W3" and study != "a14.3"},
            "diagnostics": {name(s): diagnostics(d, maintenance[s], empty[s], estimator_batches(s[1]))
                            for s, d in data.items()},
            "fixed_work": {name(s): fixed_work(d, estimator_batches(s[1])) for s, d in data.items() if s[1] in ("W4", "W5")},
            "comparisons": comps, "replication": replication(comps)}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", required=True)
    p.add_argument("--place", action="append", required=True, help="placeholder=directory, e.g. '$OUT=/path'")
    p.add_argument("--host")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--resamples", type=int, default=T.RESAMPLES)
    a = p.parse_args(argv)
    blob = Path(a.inputs).read_bytes()
    out = analyze(json.loads(blob), dict(x.split("=", 1) for x in a.place), a.host, a.resamples, a.workers)
    out["inputs_sha256"] = hashlib.sha256(blob).hexdigest()
    text = json.dumps(out, indent=1, sort_keys=True, allow_nan=False) + "\n"
    Path(a.out).write_text(text)
    print(hashlib.sha256(text.encode()).hexdigest(), a.out)


if __name__ == "__main__":
    main()
