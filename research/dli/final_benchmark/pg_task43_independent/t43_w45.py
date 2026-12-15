#!/usr/bin/env python3
"""Independent analyzer for PostgreSQL W4 and W5 (deletes), with the 15 December 2026 IVFFlat empty-reply rule.

    t43_w45.py --inputs W4_INPUTS.json --root ROOT --out OUT.json [--resamples 10000]

Written on the Qdrant side from these PostgreSQL documents at commit 1747905: `primary/FREEZE_2026-12-13.md`,
`primary/AMENDMENT_2026-12-14.md`, `primary/RECOVERY_2026-12-15.md`, `primary/IVFFLAT_EMPTY_2026-12-15.md`,
`peer-interfaces/DEC16.md` and `DEC20.md`. The raw field names come from the collection runner
(`native/dli/experiments/task43_dpg.py` and the query helpers it calls, 089e008). Not opened: `tools/pg_delete_analysis.py`
and its test (c2cd8a4), `tools/pg_ivf_empty.py`, `tools/pg_ivf_empty_report.py`, `IVFFLAT_EMPTY_COUNTS_2026-12-15.csv`.

Empty replies (author amendment after ten observed failures, before any rerun; disclose it with every IVFFlat result):
* Only the ten windows in NAMED may hold a row with ids = []. Each such row needs exactly one matching "measured"
  record in `empty_replies.jsonl`: both aggregates null or both [], the single trace "IVFFlat candidate distance
  calls=0", executor count 0 and the row's own server time. The row must have zero work in every counter, zero hits,
  k_eff 30 and a positive time, and must not be at the exhaustive probe setting.
* An admitted empty row is an ordinary row: recall 0, work 0, its measured time. It stays in every denominator and in
  every bootstrap draw. Nothing below treats it specially.
* `empty_counts.json` must list every (batch, probes) cell once and equal the audited records, warm-up and measured
  apart. An empty reply anywhere else, zero work with ids, or work without ids rejects the input.
* Rows of the ten original attempts are never read: an input list that admits one of those jobs is refused.

Estimators, families, decision rules and grids are those of `t43_independent.py` and the freeze, unchanged. W4 and W5
are descriptive single-seed contrasts: `decision` is the label the frozen rule gives, marked `descriptive`.
"""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import t43_independent as T

K = 30
SEED_STREAM = 20261201
ARMS = ("e1", "dli_best", "slmi", "ivfflat", "hnsw")
CANDIDATES = [1000, 2000, 3500, 5000, 7000, 10000, 14000, 20000, 28000, 40000, 50000, 56000, 80000, 113000, 160000,
              226000, 320000, 2000000]
PROBES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 10000]
EF = [30, 45, 64, 90, 128, 181, 256, 362, 512, 724, 1000]
GRID = {"e1": CANDIDATES, "dli_best": CANDIDATES, "slmi": PROBES, "ivfflat": PROBES, "hnsw": EF}
EXHAUSTIVE = {"e1": 2000000, "dli_best": 2000000, "slmi": 10000, "ivfflat": 10000}
FAMILY_SIZE = {"A": 5, "B": 30}
ZERO_TRACE = ["IVFFlat candidate distance calls=0"]
FIXED_WORK = 50_000
# The recovery table's ten failed jobs, and the window of the frozen plan that contains each failing batch and query.
NAMED = {("W4", "4:6", "0:1000"): "26516056", ("W4", "8:10", "0:1000"): "26516033",
         ("W5", "0:2", "100:1000"): "26516309", ("W5", "2:4", "0:1000"): "26516071",
         ("W5", "4:6", "0:1000"): "26516057", ("W5", "8:10", "0:1000"): "26516034",
         ("W5", "10:12", "0:1000"): "26516019", ("W5", "12:14", "0:1000"): "26516011",
         ("W5", "14:16", "0:1000"): "26516009", ("W5", "18:20", "0:1000"): "26511683"}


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


def lines(path):
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


# ---------- input list and archive ----------

def check_list(inputs):
    """Identity checks on the input list, before any archive is opened."""
    need(inputs.get("study") in ("w4", "w5"), "unexpected study", inputs.get("study"))
    need(inputs.get("complete") is True, "input list is not complete")
    wl = inputs["study"].upper()
    originals = set(NAMED.values())
    jobs = [job_id(e["job"]) for e in inputs["runs"]]
    need(len(jobs) == len(set(jobs)), "a job is listed twice")
    rejected = {job_id(e["job"]): e for e in inputs.get("not_admitted", [])}
    need(not set(jobs) & originals, "original failed attempt admitted", sorted(set(jobs) & originals))
    need(not set(jobs) & set(rejected), "job both admitted and rejected", sorted(set(jobs) & set(rejected)))
    admitted = {}
    for e in inputs["runs"]:
        need(e["workload"] == wl and e["arm"] in ARMS and int(e["S"]) == 1 and int(e["seed"]) == SEED_STREAM
             and e["panel"] == "test", "run outside the study", e["job"])
        need(list(e["grid"]) == GRID[e["arm"]], "grid differs from the freeze", e["job"])
        if e["arm"] == "ivfflat":
            admitted[(wl, e["batches"], e["queries"])] = job_id(e["job"])
    for window, original in NAMED.items():
        if window[0] != wl:
            continue
        need(window in admitted, "named window has no replacement", window)
        need(original in rejected, "original attempt missing from not_admitted", original)
        j, seen = original, set()
        while j in rejected and j not in seen:         # original -> replacement (-> a later replacement)
            seen.add(j)
            j = job_id(rejected[j].get("replacement_job"))
        need(j == admitted[window], "replacement_job does not lead to the admitted job", window, original)
    return wl


def admit_files(d, names, expected):
    sums = (Path(d) / "SHA256SUMS").read_bytes()
    need(hashlib.sha256(sums).hexdigest() == expected, "SHA256SUMS differs from the input list", d)
    listed = {}
    for ln in sums.decode().splitlines():
        if ln.strip():
            h, name = ln.split(maxsplit=1)
            listed[name.strip().lstrip("*").removeprefix("./")] = h
    for n in names:
        need(n in listed, "file not in SHA256SUMS", d, n)
        h = hashlib.sha256()
        with open(Path(d) / n, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        need(h.hexdigest() == listed[n], "file differs from SHA256SUMS", d, n)
    return set(listed)


# ---------- empty replies ----------

def read_audit(records, counts, lo, hi, qlo, qhi, grid):
    """Check the audit files of one named window. Returns ({(batch, budget, query): server_ns} for measured
    empties, {(batch, budget): {"warmup": n, "measured": n}})."""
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
        need(key[3] == "warmup" or a["budget"] != EXHAUSTIVE["ivfflat"], "empty reply at the exhaustive setting", key)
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
    return {k[:3]: ns for k, ns in seen.items() if k[3] == "measured"}, tally


def check_row(r, arm, audited):
    """Normalise one raw row: (hits, total work, index work, rerank work, server ns). `audited` maps
    (batch, budget, query) to the audited time in a named window and is None everywhere else."""
    key = (r["batch"], r["budget"], r["query"])
    need(r["k_eff"] == K, "k_eff is not 30", key)
    for f in ("index_scored", "executor_scored", "shard_scored", "shard_server_ns"):
        need(len(r[f]) == 1 and count(r[f][0]), "invalid counter", f, key)
    index, rerank, total, ns = r["index_scored"][0], r["executor_scored"][0], r["scored_total"], r["shard_server_ns"][0]
    need(count(total) and total == index + rerank == r["shard_scored"][0], "work components do not add up", key)
    need(ns > 0, "invalid time", key)
    ids, hits = r["ids"], r["recall30_g1"]
    need(len(set(ids)) == len(ids) <= K and count(hits) and hits <= len(ids), "invalid reply", key)
    if not ids:
        need(arm == "ivfflat" and audited is not None, "empty reply outside the named windows", arm, key)
        need(key in audited, "empty reply without an audited trace", key)
        need(audited[key] == ns, "row time differs from the audited time", key)
        need(total == 0 and index == 0 and rerank == 0 and hits == 0, "empty reply with work or hits", key)
    else:
        need(index > 0 and total > 0, "ids returned with zero work", key)
        need(audited is None or key not in audited, "audited as empty but ids returned", key)
    return hits, total, index, rerank, ns


# ---------- loading ----------

def load_arm(entries, root, arm, wl, batches=range(0, 21), n_queries=1000):
    """Merge an arm's windows. Returns ({batch: data}, report). Every (batch, budget, query) must occur once."""
    grid, pos = GRID[arm], {g: i for i, g in enumerate(GRID[arm])}
    shape = (n_queries, len(grid))
    raw = {t: {f: np.full(shape, -1, dtype=np.int64) for f in ("hits", "work", "iwork", "rerank", "lat")}
           for t in batches}
    live, maintenance, empties, unpaired = {}, {}, {}, 0
    for e in entries:
        d = Path(e["dir"].replace("$ROOT", root))
        (lo, hi), (qlo, qhi) = span(e["batches"]), span(e["queries"])
        window = (wl, e["batches"], e["queries"])
        named = arm == "ivfflat" and window in NAMED
        need(set(range(lo, hi)) <= set(batches) and 0 <= qlo < qhi <= n_queries, "window outside the panel", window)
        files = [f"{arm}/{f}" for f in ("rows.jsonl", "batches.jsonl", "oracle.jsonl", "gates.json",
                                       "driver_complete.json")]
        audit_files = [f"{arm}/empty_replies.jsonl", f"{arm}/empty_counts.json"]
        listed = admit_files(d, files + (audit_files if named else []), e["sha256sums_sha256"])
        need(named or not listed & set(audit_files), "empty-reply audit outside the named windows", window)
        need(json.loads((d / arm / "gates.json").read_text())["pass"] is True, "window gates failed", d)
        audited = None
        if named:
            audited, tally = read_audit(lines(d / audit_files[0]), json.loads((d / audit_files[1]).read_text()),
                                        lo, hi, qlo, qhi, grid)
            for c, v in tally.items():
                need(c not in empties or not set(range(qlo, qhi)) & empties[c]["queries"], "empties counted twice", c)
                old = empties.setdefault(c, {"warmup": 0, "measured": 0, "queries": set()})
                old["warmup"] += v["warmup"]
                old["measured"] += v["measured"]
                old["queries"] |= set(range(qlo, qhi))
        ties = {}
        for o in lines(d / arm / "oracle.jsonl"):
            need(o["independent_agrees"] is True, "oracle disagreement", d, o["batch"], o["query"])
            ties[(o["batch"], o["query"])] = set(o["ties"])
        used = set()
        for r in lines(d / arm / "rows.jsonl"):
            t, q, b = r["batch"], r["query"], r["budget"]
            need(r["arm"] == arm and r["S"] == 1 and r["set"] == "test" and lo <= t < hi and qlo <= q < qhi
                 and b in pos, "row outside its window", d, t, q, b)
            hits, total, index, rerank, ns = check_row(r, arm, audited)
            need((t, q) in ties and hits == min(K, len(set(r["ids"]) & ties[(t, q)])), "hits differ from the oracle",
                 d, t, q, b)
            if b == EXHAUSTIVE.get(arm):
                need(len(r["ids"]) == K and (arm == "ivfflat" or hits == K), "exhaustive setting misses the top 30",
                     d, t, q)
            cell = raw[t]
            need(cell["hits"][q, pos[b]] < 0, "row counted twice", wl, arm, t, q, b)
            for f, v in zip(("hits", "work", "iwork", "rerank", "lat"), (hits, total, index, rerank, ns)):
                cell[f][q, pos[b]] = v
            if not r["ids"]:
                used.add((t, b, q))
        need(not audited or used == set(audited), "audited empties without a row", d)
        for b in lines(d / arm / "batches.jsonl"):
            t = b["batch"]
            need(live.setdefault(t, b["live_sha256_u32le"]) == b["live_sha256_u32le"], "live sets differ", arm, t)
            if lo <= t < hi and qlo == 0:
                maintenance[t] = b["maintenance_seconds"]
    data = {}
    for t, c in raw.items():
        need((c["hits"] >= 0).all(), "missing rows", wl, arm, t, int((c["hits"] < 0).sum()))
        data[t] = {"budgets": grid, "queries": list(range(n_queries)), "k": K, "hits": c["hits"],
                   **{f: c[f].astype(float) for f in ("work", "iwork", "rerank", "lat")}}
    cells = [{"batch": t, "budget": g, "warmup": v["warmup"], "measured": v["measured"]}
             for (t, g), v in sorted(empties.items())]
    return data, {"live": live, "maintenance_seconds": maintenance, "empty_cells_audited": cells,
                  "empty_rows": int(sum((d["work"] == 0).sum() for d in data.values()))}


# ---------- estimates ----------

def recall_50k(d, fixed=FIXED_WORK):
    """A12 convention on batch means: (recall or None, exact | interpolated | capped | unreachable)."""
    w, r = d["work"].mean(axis=0), d["hits"].mean(axis=0) / d["k"]
    order = np.argsort(w, kind="stable")
    w, r = w[order], r[order]
    if w[0] > fixed:
        return None, "unreachable"
    if w[-1] < fixed:
        return float(r[-1]), "capped"
    j = int(np.searchsorted(w, fixed))
    if w[j] == fixed:
        return float(r[j]), "exact"
    return float(r[j - 1] + (r[j] - r[j - 1]) * (fixed - w[j - 1]) / (w[j] - w[j - 1])), "interpolated"


def per_arm(data, rep):
    batches, methods, fixed, ws = {}, defaultdict(int), [], []
    for t, d in sorted(data.items()):
        w, info = T.batch_w(d)
        j = T.latency_point(d)
        v, how = recall_50k(d)
        batches[str(t)] = {"W": w, "upper": info["kind"] == "upper_bound", "W_index": T.batch_w(d, work_key="iwork")[0],
                           "L_ns": T.batch_latency(d), "rerank_mean": None if j is None else float(d["rerank"][:, j].mean()),
                           "grid_point": None if j is None else d["budgets"][j], "recall_50k": v, "method_50k": how}
        if t in T.ELIGIBLE:
            methods[how] += 1
            fixed += [] if v is None else [v]
            ws += [] if w is None else [w]
    return {"batches": batches,
            "unattained_batches": [t for t in sorted(data) if batches[str(t)]["W"] is None],
            "nonmonotone_batches": [t for t in sorted(data) if (np.diff(data[t]["work"].mean(axis=0)) < 0).any()],
            "mean_W": float(np.mean(ws)) if ws else None, "mean_W_batches": len(ws),
            "recall_50k": float(np.mean(fixed)) if fixed else None, "recall_50k_methods": dict(methods),
            "maintenance_seconds": {str(t): s for t, s in sorted(rep["maintenance_seconds"].items())},
            "index_bytes": None, "empty_rows": rep["empty_rows"], "empty_cells_audited": rep["empty_cells_audited"]}


def schedule():
    yield "A", "dli_best", "e1", "work"
    for y in ("slmi", "ivfflat", "hnsw"):
        for m in ("work", "latency"):
            yield "B", "dli_best", y, m


def compare(a, b, fam, x, y, metric, resamples):
    r = T.finish(T.ratio(a, b, resamples, metric, FAMILY_SIZE[fam]), x, y, fam, FAMILY_SIZE[fam],
                 T.decide_fa if fam == "A" else T.decide_b)
    out = {"family": fam, "family_size": FAMILY_SIZE[fam], "X": x, "Y": y, "metric": metric, "R": r["R"],
           "decision": r["decision"], "descriptive": True, "attained": r["attained_both"], "eligible": len(r["batches"]),
           "per_batch": {t: {"X": v["X"], "Y": v["Y"]} for t, v in r["per_batch"].items()}}
    if r["R"] is not None:
        out.update({"ci95": r["ci95"], "ci_bonferroni": r["ci_bonferroni"],
                    "batches": [int(t) for t, v in r["per_batch"].items() if v["X"] is not None and v["Y"] is not None],
                    "resamples_rejected": r["resamples_not_reached"],
                    "upper_bound_x": r["upper_bound_batches"]["A"], "upper_bound_y": r["upper_bound_batches"]["B"]})
        if "decision_before_bound_rule" in r:
            out["decision_before_bound_rule"] = r["decision_before_bound_rule"]
    if metric == "work":
        ri = T.ratio(a, b, resamples, "work", FAMILY_SIZE[fam], work_key="iwork")
        out["index_only"] = {k: ri.get(k) for k in ("R", "ci95", "ci_bonferroni")}
    return out


def analyze(inputs, root, resamples=T.RESAMPLES, batches=range(0, 21), n_queries=1000):
    wl = check_list(inputs)
    entries = defaultdict(list)
    for e in inputs["runs"]:
        entries[e["arm"]].append(e)
    need(set(entries) == set(ARMS), "arms missing", sorted(set(ARMS) - set(entries)))
    need(len({e["dataset"] for e in inputs["runs"]}) == 1, "more than one dataset")
    need(len({e["plan_sha256"] for e in inputs["runs"]}) == 1, "plans differ between runs")
    data, rep, live = {}, {}, {}
    for arm in ARMS:
        data[arm], rep[arm] = load_arm(entries[arm], root, arm, wl, batches, n_queries)
        for t, h in rep[arm]["live"].items():
            need(live.setdefault(t, h) == h, "live sets differ between arms", arm, t)
    ds = inputs["runs"][0]["dataset"]
    comps = [{"dataset": ds, "workload": wl, "seed": SEED_STREAM, "panel": "test", "S_X": 1, "S_Y": 1,
              **compare(data[x], data[y], fam, x, y, m, resamples)} for fam, x, y, m in schedule()]
    return {"study": inputs["study"], "seed": T.SEED, "resamples": resamples, "excluded_k0": [], "unavailable": [],
            "ivfflat_rule": "15 Dec 2026 post-failure amendment: trace-proven empty replies kept at recall 0 in ten windows",
            "per_arm": {f"{ds}/{wl}/{SEED_STREAM}/test/1/{a}": per_arm(data[a], rep[a]) for a in ARMS},
            "comparisons": comps}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--resamples", type=int, default=T.RESAMPLES)
    a = p.parse_args(argv)
    blob = Path(a.inputs).read_bytes()
    out = {"inputs_sha256": hashlib.sha256(blob).hexdigest(), **analyze(json.loads(blob), a.root, a.resamples)}
    text = json.dumps(out, indent=1, allow_nan=False) + "\n"
    Path(a.out).write_text(text)
    print(hashlib.sha256(text.encode()).hexdigest(), a.out)


if __name__ == "__main__":
    main()
