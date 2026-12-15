#!/usr/bin/env python3
"""Independent analyzer for the PostgreSQL secondaries: A12-PG and the F-PG matched-cleanup sensitivity.

    t43_secondary.py a12      --lists fpg=F.json dpg=D.json dpg-rerun=R.json mpg=M.json --out A12.json
    t43_secondary.py fpg-sens --lists fpg-sens=S.json fpg=F.json --out SENS.json --cost-out COST.json

Written on the Qdrant side from `A12_PG_FREEZE_CANDIDATE.md`, the F-PG W2 sensitivity note of 13 December 2026 in
`PREREGISTRATION_TASK43_DRAFT.md`, `fpg/FPG_MATCHED_COST_PROPOSAL_2026-12-13.md`, `peer-interfaces/DEC16.md` and the two
agreement requests of 15 December. No PostgreSQL analysis code or output was opened. Estimators and bootstrap are
`t43_independent.py`, unchanged.

Raw files are read over ssh (`--host`), hashed on the way against each archive's SHA256SUMS (itself pinned by the
input list) and reduced to arrays in memory; nothing raw is written here.

A12 readings where the freeze leaves room (compared with the peer output only after both hashes are committed):
* batches 1-20 everywhere (batch 0 is not a reported snapshot); M-PG search is batch 20 only;
* 50,000 scored vectors: the ascending-knob scan takes the first exact knob or the first adjacent pair that straddles
  50,000, and interpolates mean G1 in mean work;
* every latency is a property of the crossing knob: mean, s[floor(n/2)], s[floor(95n/100)]. F-PG times are server
  times, D-PG and M-PG client times. `service` needs every non-excluded batch to attain:
  search_mean_s is the mean over batches of the mean query seconds, qps its reciprocal (named `search_s` until the
  author's rename of 15 December 2026; the PostgreSQL side reports the mean of batch medians as `search_p50_mean_s`);
* harness rates use batches 1-20; `composite_s` lists every logged batch, batch 0 (the setup) included.
"""
import argparse
import hashlib
import json
import math
import os
import subprocess
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import t43_independent as T

PINNED = {"fpg": "6c67d586eab967bd7d68cad077d5bac504b5267411abb1ca2f9ed96e793b9ce8",
          "mpg": "510f7f946b2a4e7d5d1cecbd2e61df6b4078c6a1d2537c7708184feb7468e3c5",
          "dpg": "7eeb42fab0a0f6cc0b16aa82b8a00f7f8212cf7214f36d0511d00b2414d61b09",
          "dpg-rerun": "700da7bfb83656d49d14c18677a5593b568f3e1d8d287c5c9ed7bad71f3d955c",
          "fpg-sens": "78ac688f718b26910ff949fdc657945264b3323066597da2d241cf2001a48de6"}
W2_PLAN = "712b93569570169bffeaa1de0bb8c056b1e5f66522c3cfeafbffa7d0a277b05e"
FIXED = 50_000
INSERTS = 45_000
QF = [0.001, 0.01, 0.1, 1, 10, 100, 1000]
SIX = ("e1", "dli_best", "cli", "ccli", "hnsw", "ivfflat")
FIELDS = ("hits", "work", "iwork", "rerank", "raw", "lat")
PANELS_W2 = [T.set_name("ind", s) for s in T.FPG_IND["W2"]]


def need(ok, *why):
    if not ok:
        raise ValueError(" | ".join(str(w) for w in why))


# ---------- archives ----------

class Archive:
    """One run directory, local or on `host`. Every file read is hashed against SHA256SUMS."""

    def __init__(self, path, sums_sha, host=None):
        self.path, self.host, self.sums = path, host, {}
        raw = b"".join(self._chunks("SHA256SUMS"))
        need(hashlib.sha256(raw).hexdigest() == sums_sha, "SHA256SUMS differs from the input list", path)
        for ln in raw.decode().splitlines():
            if ln.strip():
                h, name = ln.split(maxsplit=1)
                self.sums[name.strip().lstrip("*").removeprefix("./")] = h

    def _chunks(self, rel):
        full = f"{self.path}/{rel}"
        if self.host is None:
            with open(full, "rb") as f:
                while chunk := f.read(1 << 20):
                    yield chunk
            return
        p = subprocess.Popen(["ssh", "-T", "-o", "BatchMode=yes", self.host, f"cat '{full}'"], stdout=subprocess.PIPE,
                             stdin=subprocess.DEVNULL)
        while chunk := p.stdout.read(1 << 20):
            yield chunk
        need(p.wait() == 0, "remote read failed", full)

    def has(self, rel):
        return rel in self.sums

    def lines(self, rel):
        need(rel in self.sums, "file not in SHA256SUMS", self.path, rel)
        h, tail = hashlib.sha256(), b""
        for chunk in self._chunks(rel):
            h.update(chunk)
            *whole, tail = (tail + chunk).split(b"\n")
            yield from (x for x in whole if x)
        if tail:
            yield tail
        need(h.hexdigest() == self.sums[rel], "file differs from SHA256SUMS", self.path, rel)

    def records(self, rel):
        return (json.loads(x) for x in self.lines(rel))

    def text(self, rel):
        return b"\n".join(self.lines(rel)).decode()


def span(s):
    if str(s) == "all":
        return 0, 1000
    lo, hi = (int(x) for x in str(s).split(":"))
    return lo, hi


def reduce_rows(records, arm, panel, batches, queries, kind, ties=None):
    """Rows of one archive -> {batch: {"budgets", "k", FIELDS...}} with one array row per query of the window."""
    (blo, bhi), (qlo, qhi) = batches, queries
    cells = defaultdict(dict)                                           # batch -> (query, budget) -> values
    for r in records:
        if r["arm"] != arm or r["set"] != panel or not blo <= r["batch"] < bhi:
            continue
        key = (r["query"], r["budget"])
        need(qlo <= r["query"] < qhi, "query outside the window", arm, panel, r["batch"], key)
        need(key not in cells[r["batch"]], "row repeated", arm, panel, r["batch"], key)
        if kind == "fpg":
            index, rerank, raw, lat, hits = (r["index_scored"], r["rerank_scored"], r["raw_candidates"], r["elapsed_ns"],
                                             r["hits"])
            need(r["server_ns"] == lat and r["recall30_g1"] == hits, "row fields disagree", arm, panel, key)
        else:
            index, rerank, raw, lat, hits = (sum(r["index_scored"]), sum(r["executor_scored"]), -1, r["client_elapsed_ns"],
                                             r["recall30_g1"])
            need(sum(r["shard_scored"]) == r["scored_total"], "shard work does not add up", arm, r["batch"], key)
        need(index + rerank == r["scored_total"] and lat > 0, "work or time invalid", arm, panel, r["batch"], key)
        if ties is not None:
            own = min(r["k_eff"], len(set(r["ids"]) & ties[(r["batch"], r["query"])]))
            need(own == hits, "hits differ from the oracle", arm, panel, r["batch"], key)
        cells[r["batch"]][key] = (hits, r["scored_total"], index, rerank, raw, lat, r["k_eff"])
    out = {}
    for t, c in cells.items():
        budgets = sorted({b for _, b in c})
        need(len(c) == len(budgets) * (qhi - qlo), "incomplete window", arm, panel, t)
        a = np.array([[c[(q, b)] for b in budgets] for q in range(qlo, qhi)], dtype=np.int64)
        ks = np.unique(a[:, :, 6])
        need(len(ks) == 1, "k_eff varies within a batch", arm, panel, t)
        out[t] = {"budgets": budgets, "k": int(ks[0]), "q": (qlo, qhi), **{f: a[:, :, i] for i, f in enumerate(FIELDS)}}
    need(set(out) == set(range(blo, bhi)), "batches missing in a window", arm, panel, sorted(out))
    return out


def extract(task):
    """Worker: one archive -> (key, reduced rows, batch log, meta)."""
    key, path, sha, host, arm, panel, batches, queries, kind, oracle = task
    a = Archive(path, sha, host)
    base = f"run/{key[1]}" if kind == "fpg" else arm
    ties = None
    if oracle:
        ties = {(o["batch"], o["query"]): set(o["ties"]) for o in a.records(f"{base}/oracle.jsonl")
                if o["arm"] == arm and o["set"] == panel}
    rows = reduce_rows(a.records(f"{base}/rows.jsonl"), arm, panel, batches, queries, kind, ties)
    log = defaultdict(dict)                                             # one batch may have several records
    for b in a.records(f"{base}/batches.jsonl"):
        for f in ("live_count", "live_sha256_u32le", "maintenance_seconds", "control_vacuum_s"):
            if f in b:
                need(f not in log[b["batch"]], "batch field logged twice", path, b["batch"], f)
                log[b["batch"]][f] = b[f]
    meta = {"job": key[-1], "cpu": cpu_of(a), "config": json.loads(a.text("config.json")) if kind == "fpg" else None}
    return key, rows, dict(log), meta


def cpu_of(a):
    """CPU model if the archive recorded one (D-PG and M-PG probes, cpu.txt), else "unknown"."""
    if a.has("cpu.txt"):
        for ln in a.text("cpu.txt").splitlines():
            if ln.startswith("Model name:"):
                return ln.split(":", 1)[1].strip()
    return "unknown"


def merge(parts):
    """Windows of one series -> {batch: data for queries 0..999}; each (batch, query) exactly once."""
    by_t = defaultdict(list)
    for rows, _, _ in parts:
        for t, d in rows.items():
            by_t[t].append(d)
    out = {}
    for t, ds in sorted(by_t.items()):
        ds.sort(key=lambda d: d["q"])
        need(ds[0]["q"][0] == 0 and ds[-1]["q"][1] == 1000
             and all(x["q"][1] == y["q"][0] for x, y in zip(ds, ds[1:])), "query windows do not tile 0:1000", t)
        need(len({(tuple(d["budgets"]), d["k"]) for d in ds}) == 1, "grid or k differs between windows", t)
        out[t] = {"budgets": ds[0]["budgets"], "k": ds[0]["k"], "queries": list(range(1000)),
                  **{f: np.concatenate([d[f] for d in ds]).astype(np.int64 if f == "hits" else float) for f in FIELDS}}
    need(len({tuple(d["budgets"]) for d in out.values()}) == 1, "grid differs between batches")
    return out


def owner_log(parts, field):
    """{batch: value} from the window that evaluated query 0 of that batch; never from a replayed prefix."""
    out = {}
    for rows, log, _ in parts:
        for t, d in rows.items():
            if d["q"][0] == 0:
                need(t not in out, "two owners of a batch", t)
                out[t] = log[t].get(field)
    return out


# ---------- A12 ----------

def summary(xs):
    xs = [float(x) for x in xs]
    return {"n": len(xs), "mean": float(np.mean(xs)), "range": [min(xs), max(xs)]} if xs else {"n": 0}


def at_fixed(d, fixed=FIXED):
    """(mean G1 at `fixed` scored vectors or None, method), scanning the knobs in ascending order."""
    w, r = d["work"].mean(axis=0), d["hits"].sum(axis=0) / (d["hits"].shape[0] * d["k"])
    for i in range(len(w)):
        if w[i] == fixed:
            return float(r[i]), "exact"
        if i + 1 < len(w) and (w[i] - fixed) * (w[i + 1] - fixed) < 0:
            return float(r[i] + (r[i + 1] - r[i]) * (fixed - w[i]) / (w[i + 1] - w[i])), "interpolated"
    return (None, "unreachable") if w[0] > fixed else (float(r[-1]), "capped")


def order_stat(x, num, den):
    s = np.sort(x)
    return float(s[num * len(s) // den])


def batch_cell(d):
    if d["k"] == 0:
        return {"excluded": "k=0"}
    v, method = at_fixed(d)
    j, target = T.latency_point(d), None
    if j is not None:
        lat, raw = d["lat"][:, j], d["raw"][:, j]
        target = {"knob": d["budgets"][j], "recall": float(d["hits"][:, j].sum() / (len(lat) * d["k"])),
                  "p50_ns": order_stat(lat, 1, 2), "p95_ns": order_stat(lat, 95, 100), "mean_ns": float(lat.mean()),
                  "raw_candidates": None if (raw < 0).any() else float(raw.mean())}
    return {"at_50k": v, "method": method, "target": target, "k": d["k"]}


def cell(data, batches=range(1, 21)):
    need(set(batches) <= set(data), "batches missing", sorted(set(batches) - set(data)))
    bs = {t: batch_cell(data[t]) for t in batches}
    kept = {t: b for t, b in bs.items() if "excluded" not in b}
    hit = [b["target"] for b in kept.values() if b["target"]]
    service = None
    if kept and len(hit) == len(kept):
        s = float(np.mean([x["mean_ns"] for x in hit])) / 1e9
        service = {"qps": 1 / s, "search_mean_s": s}
    return {"batches": {str(t): b for t, b in bs.items()}, "service": service,
            "at_50k": summary(b["at_50k"] for b in kept.values() if b["method"] in ("exact", "interpolated")),
            "capped": summary(b["at_50k"] for b in kept.values() if b["method"] == "capped"),
            "target": {f: summary(x[f] for x in hit if x[f] is not None)
                       for f in ("recall", "raw_candidates", "mean_ns", "p50_ns", "p95_ns")},
            "unattained": [t for t, b in kept.items() if b["target"] is None],
            "excluded": [t for t, b in bs.items() if "excluded" in b]}


def break_even(mx, sx, my, sy, inserts=INSERTS):
    """QF at which the two harness costs SC + MC / (I QF) are equal, or which side is cheaper at every QF."""
    dm, ds = mx - my, sy - sx
    if dm == 0 and ds == 0:
        return "equal"
    if ds != 0 and dm / ds > 0:
        return dm / (inserts * ds)
    return "X cheaper" if dm <= 0 and ds >= 0 else "Y cheaper"


def proxy(series, S, cells, composite, live):
    out = {"label": "composite harness proxy: maintenance interval includes ANALYZE and verification", "series": series,
           "S": S, "arms": {}, "break_even_qf": None}
    cost = {}
    for arm in ("dli_best", "hnsw"):
        mc = composite[arm]
        if set(mc) != set(range(1, 21)) or any(v is None for v in mc.values()):
            out["arms"][arm] = {"unavailable": "incomplete stream"}
            continue
        need(all(live[arm][t] - live[arm][t - 1] == INSERTS for t in range(1, 21)), "W1 batch is not 45,000 inserts", arm)
        m = float(np.mean([mc[t] for t in range(1, 21)]))
        a = out["arms"][arm] = {"mean_composite_s": m, "harness_inserts_per_s": 20 * INSERTS / float(sum(mc.values()))}
        if cells[arm]["unattained"]:
            a["unavailable"] = "missing crossing"
            continue
        s = cells[arm]["target"]["p50_ns"]["mean"] / 1e9
        a["client_p50_mean_s"] = s
        a["harness_ac_s"] = [[q, s + m / (INSERTS * q)] for q in QF]
        cost[arm] = (m, s)
    if len(cost) == 2:
        out["break_even_qf"] = break_even(*cost["dli_best"], *cost["hnsw"])
    return out


UNKNOWN = ["dead-entry counts", "unlogged candidates", "isolated relation sizes", "peak process RSS",
           "plain source-gold recall", "isolated write and index-only maintenance time",
           "raw candidates in the D-PG and M-PG logs"]
CAVEATS = ["Post hoc and descriptive; no new inferential decision.",
           "Sources are kept apart; filtered F-PG results are not translated to unfiltered ones.",
           "F-PG rows are filtered, with k_eff as recorded; QPS is serial server time.",
           "The original W2 HNSW and IVFFlat controls had no batch cleanup; the learned arms did.",
           "Original D-PG client times carry the cross-cluster placement confound; the rerun is a separate series.",
           "Harness rates and costs include ANALYZE, membership checks and census; hardware is mixed and rebuilds are "
           "independent.",
           "M-PG search is the batch-20 snapshot only; capped passes use one selected knob."]


def a12(raw, lists, host_reader):
    """`raw`: {(study, ..., arm, S or panel): [(rows, log, meta)]} as filled by `gather`."""
    out = {"study": "a12-pg", "input_sha256": {k: lists[k]["sha256"] for k in ("fpg", "mpg", "dpg", "dpg-rerun")},
           "concurrent_service": "not performed", "unknown": UNKNOWN, "caveats": CAVEATS, "fpg": {}, "dpg": {},
           "dpg-rerun": {}, "mpg-build": {}, "mpg-capped": {}}
    for wl in ("W1", "W2"):
        for arm in SIX:
            for s in T.FPG_IND[wl]:
                panel = T.set_name("ind", s)
                out["fpg"][f"{wl}/{arm}/{panel}"] = cell(merge(raw[("fpg", wl, arm, panel)]))
    for series in ("dpg", "dpg-rerun"):
        for S in (1, 2, 4):
            parts = {arm: raw[(series, arm, S)] for arm in ("dli_best", "hnsw")}
            cells = {arm: cell(merge(p)) for arm, p in parts.items()}
            live = {arm: {t: b["live_count"] for t, b in p[0][1].items()} for arm, p in parts.items()}
            comp = {arm: {t: v for t, v in owner_log(p, "maintenance_seconds").items() if t >= 1}
                    for arm, p in parts.items()}
            out[series][str(S)] = {**cells, "proxy": proxy(series, S, cells, comp, live)}
    for arm in SIX:
        parts = raw[("mpg", arm)]
        log = parts[0][1]
        comp = {t: log[t]["maintenance_seconds"] for t in sorted(log)}
        need(sorted(comp) == list(range(21)), "M-PG build stream incomplete", arm)
        need(all(log[t]["live_count"] - log[t - 1]["live_count"] == INSERTS for t in range(1, 21)), "inserts", arm)
        out["mpg-build"][arm] = {**cell(merge(parts), [20]),
                                 "harness_inserts_per_s": 20 * INSERTS / float(sum(comp[t] for t in range(1, 21))),
                                 "composite_s": {str(t): v for t, v in comp.items()}}
    for e in lists["mpg"]["list"]["evals"]:
        rows = list(host_reader(e).records("eval/rows.jsonl"))
        passes = {}
        for p in (1, 2, 3):
            rs = {r["query"]: r for r in rows if r["pass"] == p}
            need(sorted(rs) == list(range(1000)) and sum(r["pass"] == p for r in rows) == 1000
                 and {(r["arm"], r["knob"]) for r in rs.values()} == {(e["arm"], e["knob"])}, "capped pass incomplete", e["job"])
            lat = np.array([rs[q]["client_ns"] for q in range(1000)], float)
            passes[str(p)] = {"recall": sum(r["recall30_g1"] for r in rs.values()) / 30_000,
                              "p50_ns": order_stat(lat, 1, 2), "p95_ns": order_stat(lat, 95, 100),
                              "client_qps": 1e9 / float(lat.mean())}
        need(len(rows) == 3000, "unexpected passes", e["job"])
        out["mpg-capped"][f"{e['arm']}/{e['f']:g}"] = {"knob": e["knob"], "budget_bytes": e["budget_bytes"], "passes": passes}
    need(len(out["mpg-capped"]) == 18, "capped cells", len(out["mpg-capped"]))
    return out


# ---------- F-PG matched cleanup: the 20 sensitivity rows ----------

def sens_task(args):
    (x, y, panel, metric, fam), a, b, resamples = args
    size = T.FPG_SIZE[fam]
    r = T.finish(T.ratio(a, b, resamples, metric, size), x, y, fam, size, T.decide_b)
    out = {"family": fam, "family_size": size, "X": x, "Y": y, "workload": "W2", "set": panel, "metric": metric,
           "R": r["R"], "decision": "descriptive" if r["R"] is not None else "not attained",
           "attained": r["attained_both"], "eligible": len(r["batches"])}
    if r["R"] is not None:
        used = [int(t) for t, v in r["per_batch"].items() if v["X"] is not None and v["Y"] is not None]
        out.update({"ci95": r["ci95"], "ci_bonferroni": r["ci_bonferroni"], "batches": used,
                    "resamples_rejected": r["resamples_not_reached"], "upper_bound_x": r["upper_bound_batches"]["A"],
                    "upper_bound_y": r["upper_bound_batches"]["B"],
                    "per_batch": {t: {"X": v["X"], "Y": v["Y"]} for t, v in r["per_batch"].items()}})
        if metric == "work":
            i = T.ratio(a, b, resamples, "work", size, work_key="iwork")
            out["index_only"] = {"R": i["R"], "ci95": i["ci95"], "ci_bonferroni": i["ci_bonferroni"],
                                 "attained": i["attained_both"], "eligible": len(i["batches"]),
                                 "resamples_rejected": i["resamples_not_reached"]}
    return out


def arm_batches(data):
    out = {}
    for t, d in sorted(data.items()):
        if d["k"] == 0:
            out[str(t)] = None
            continue
        w, info = T.batch_w(d)
        j = T.latency_point(d)
        out[str(t)] = {"W": w, "upper": info["kind"] == "upper_bound", "W_index": T.batch_w(d, work_key="iwork")[0],
                       "L_ns": T.batch_latency(d), "rerank_mean": None if j is None else float(d["rerank"][:, j].mean()),
                       "grid_point": None if j is None else d["budgets"][j]}
    return out


def sensitivity(data, sha, resamples, pool):
    """`data`: {(arm, panel): {batch: ...}} for the matched controls and the released DLI-best rows."""
    live = {k: {t: d for t, d in v.items() if d["k"] > 0} for k, v in data.items()}
    tasks = [((("dli_best"), y, panel, m, fam), live[("dli_best", panel)], live[(y, panel)], resamples)
             for y, fam in (("hnsw", "F-PG-B"), ("ivfflat", "F-PG-IVF")) for panel in PANELS_W2
             for m in ("work", "latency")]
    comps = pool.map(sens_task, tasks, chunksize=1)
    need(len(comps) == 20, "20 rows expected")
    name = lambda k: f"W2/{k[0]}/{k[1]}"
    return {"study": "fpg-sens", "seed": T.SEED, "resamples": resamples, "inputs_sha256": sha,
            "excluded_k0": {name(k): x for k, v in sorted(data.items()) if (x := [t for t, d in v.items() if d["k"] == 0])},
            "per_arm": {name(k): arm_batches(v) for k, v in sorted(data.items())}, "comparisons": comps}


# ---------- F-PG matched cleanup: paired cost ----------

def side(d):
    if d["k"] == 0:
        return {"k_eff": 0, "excluded": True}
    w, info = T.batch_w(d)
    j, n = T.latency_point(d), d["hits"].shape[0] * d["k"]
    g1 = lambda i: float(d["hits"][:, i].sum() / n)
    return {"k_eff": d["k"], "W": w, "median_ns": T.batch_latency(d), "upper": info["kind"] == "upper_bound",
            "attained": w is not None, "knob": None if j is None else d["budgets"][j], "recall": None if j is None else g1(j),
            "fixed": {str(b): g1(i) for i, b in enumerate(d["budgets"])}}


def pair(o, m):
    out = {"original": side(o), "matched": side(m)}
    a, b = out["original"], out["matched"]
    need(a["k_eff"] == b["k_eff"], "k_eff differs between original and matched")
    if a["k_eff"] == 0:
        return out
    need(a["fixed"].keys() == b["fixed"].keys(), "grids differ between original and matched")
    out["fixed_recall_delta"] = {k: b["fixed"][k] - a["fixed"][k] for k in a["fixed"]}
    if a["attained"] and b["attained"]:
        out["delta"] = {"median_ns": b["median_ns"] - a["median_ns"], "recall": b["recall"] - a["recall"]}
        if not (a["upper"] or b["upper"]):
            out["delta"]["W"] = b["W"] - a["W"]
    return out


def pair_summary(batches):
    xs = defaultdict(list)
    for b in batches.values():
        for s in ("original", "matched"):
            d = b[s]
            if d.get("excluded"):
                continue
            for f in ("median_ns", "recall"):
                if d[f] is not None:
                    xs[f"{s}_{f}"].append(d[f])
            if d["W"] is not None and not d["upper"]:
                xs[f"{s}_W"].append(d["W"])
            for k, v in d["fixed"].items():
                xs[f"{s}_fixed_{k}"].append(v)
        for f, v in b.get("delta", {}).items():
            xs[f"delta_{f}"].append(v)
        for k, v in b.get("fixed_recall_delta", {}).items():
            xs[f"delta_fixed_{k}"].append(v)
    return {k: summary(v) for k, v in xs.items()}


LIMITS = ["Descriptive only; released F-PG numbers and decisions are unchanged.",
          "The original W2 controls ran no scheduled cleanup; its scheduled cost is zero, not measured.",
          "Cleanup seconds are logged to 0.1 s. Total write plus maintenance time is not reported: the original runs logged "
          "no interval with the same boundaries.",
          "Original and matched runs are independent builds (HNSW graph, IVFFlat training) and may use other CPUs.",
          "Hardware is unknown where the archive did not record it."]


def matched_cost(orig, matched):
    cells = []
    for arm in ("hnsw", "ivfflat"):
        for panel in PANELS_W2:
            o_parts, m_parts = orig[(arm, panel)], matched[(arm, panel)]
            o, m = merge(o_parts), merge(m_parts)
            vac = owner_log(m_parts, "control_vacuum_s")
            need(all(x is None for x in owner_log(o_parts, "control_vacuum_s").values()), "original run logged cleanup")
            live = lambda parts: {t: b["live_sha256_u32le"] for _, log, _ in parts for t, b in log.items()}
            need(live(o_parts) == live(m_parts), "live sets differ", arm, panel)
            cpu = lambda parts, t: next({"job": meta["job"], "cpu": meta["cpu"]} for rows, _, meta in parts
                                        if t in rows and rows[t]["q"][0] == 0)
            bs, missing = {}, []
            for t in range(1, 21):
                if t not in o or t not in m or vac.get(t) is None:
                    missing.append(t)
                    continue
                bs[str(t)] = {"original_scheduled_s": 0, "matched_s": vac[t], "difference_s": vac[t],
                              "hardware": [cpu(o_parts, t), cpu(m_parts, t)], **pair(o[t], m[t])}
            s = summary(b["matched_s"] for b in bs.values())
            cells.append({"arm": arm, "panel": panel, "batches": bs, "missing": missing, "n": s["n"],
                          "mean_s": s.get("mean"), "range_s": s.get("range"), "summary": pair_summary(bs)})
    need(len(cells) == 10, "ten cells expected")
    return cells


# ---------- gathering ----------

def read_list(name, path, pinned=True):
    blob = Path(path).read_bytes()
    sha = hashlib.sha256(blob).hexdigest()
    need(not pinned or sha == PINNED[name], "input list hash differs", name, sha)
    d = json.loads(blob)
    need(d["study"] == name and d["complete"] is True, "input list incomplete", name)
    return {"sha256": sha, "list": d}


def tasks_for(name, d, root, host, keep=lambda e: True, oracle=False):
    """Extraction tasks of one list; key = (series...) + (job,)."""
    out = []
    for e in d.get("runs", []) + (d.get("builds", []) if name == "mpg" else []):
        if not keep(e):
            continue
        path = e["dir"].replace("$ROOT", root)
        if name in ("fpg", "fpg-sens"):
            need(len(e["sets"]) == 1, "one set per run expected")
            key, panel, b, kind = (name, e["workload"], e["arm"], e["sets"][0]), e["sets"][0], span(e["batches"]), "fpg"
        elif name == "mpg":
            key, panel, b, kind = (name, e["arm"]), "test", (20, 21), "dpg"
        else:
            key, panel, b, kind = (name, e["arm"], int(e["S"])), "test", (1, 21), "dpg"
        out.append((key + (e["job"],), path, e["sha256sums_sha256"], host, e["arm"], panel, b, span(e.get("queries", "all")),
                    kind, oracle))
    return out


def gather(tasks, pool):
    raw = defaultdict(list)
    for n, (key, rows, log, meta) in enumerate(pool.imap_unordered(extract, tasks, chunksize=1), 1):
        raw[key[:-1]].append((rows, log, meta))
        if n % 25 == 0 or n == len(tasks):
            print(f"read {n}/{len(tasks)} archives", flush=True)
    return raw


def write(path, obj):
    text = json.dumps(obj, indent=1, sort_keys=True, allow_nan=False) + "\n"
    Path(path).write_text(text)
    print(hashlib.sha256(text.encode()).hexdigest(), path, flush=True)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("study", choices=["a12", "fpg-sens"])
    p.add_argument("--lists", nargs="+", required=True, help="name=path")
    p.add_argument("--root", required=True, help="what $ROOT stands for on the host")
    p.add_argument("--host", help="ssh host of the archives (default: local)")
    p.add_argument("--query-digest", help="fpg-sens: SHA-256 of the W2 test query file pinned in the plan")
    p.add_argument("--out", required=True)
    p.add_argument("--cost-out")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--resamples", type=int, default=T.RESAMPLES)
    a = p.parse_args(argv)
    lists = {n: read_list(n, f) for n, f in (x.split("=", 1) for x in a.lists)}
    with Pool(a.workers) as pool:
        if a.study == "a12":
            ind = {T.set_name("ind", s) for s in T.FPG_IND["W1"]}
            tasks = [t for n in ("mpg", "dpg", "dpg-rerun", "fpg")
                     for t in tasks_for(n, lists[n]["list"], a.root, a.host,
                                        (lambda e: e["sets"][0] in ind) if n == "fpg" else (lambda e: True))]
            raw = gather(tasks, pool)
            reader = lambda e: Archive(e["dir"].replace("$ROOT", a.root), e["sha256sums_sha256"], a.host)
            write(a.out, a12(raw, lists, reader))
            return
        sens = gather(tasks_for("fpg-sens", lists["fpg-sens"]["list"], a.root, a.host, oracle=True), pool)
        orig = gather(tasks_for("fpg", lists["fpg"]["list"], a.root, a.host,
                                lambda e: e["workload"] == "W2" and e["arm"] in ("hnsw", "ivfflat")), pool)
    released = {(e["job"], e["sha256sums_sha256"], e["sets"][0]) for e in lists["fpg"]["list"]["runs"]
                if e["workload"] == "W2" and e["arm"] == "dli_best"}
    used = {(e["job"], e["sha256sums_sha256"], e["sets"][0]) for e in lists["fpg-sens"]["list"]["runs"]
            if e["arm"] == "dli_best"}
    need(used == released, "DLI-best evidence is not the released one")
    for (_, wl, arm, panel), parts in list(sens.items()) + list(orig.items()):
        for _, _, meta in parts:
            need(meta["config"]["plans"]["W2"]["sha256"] == W2_PLAN, "plan differs", arm, panel)
    for (_, wl, arm, panel), parts in sens.items():
        if arm != "dli_best":
            need(all(meta["config"].get("control_vacuum") is True for _, _, meta in parts), "cleanup not set", arm, panel)
            need(all(log[t].get("control_vacuum_s") is not None for _, log, _ in parts for t in log if t >= 1),
                 "a batch with deletes has no VACUUM record", arm, panel)
    data = {k[2:]: merge(v) for k, v in sens.items()}
    need(len(data) == 15 and all(sorted(v) == list(range(21)) for v in data.values()), "15 complete cells expected")
    cells = matched_cost({k[2:]: v for k, v in orig.items()}, {k[2:]: v for k, v in sens.items() if k[2] != "dli_best"})
    write(a.cost_out, {"descriptive": True, "plan": W2_PLAN, "query": a.query_digest, "limitations": LIMITS, "cells": cells})
    with Pool(a.workers) as pool:
        write(a.out, sensitivity(data, lists["fpg-sens"]["sha256"], a.resamples, pool))


if __name__ == "__main__":
    main()
