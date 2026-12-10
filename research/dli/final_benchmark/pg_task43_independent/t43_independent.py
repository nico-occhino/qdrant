#!/usr/bin/env python3
"""Independent analyzer for the PostgreSQL Task 4.3 studies (F-PG, M-PG, D-PG), written on the Qdrant side.

    t43_independent.py fpg  --inputs FPG_INPUTS.json --root ROOT --out OUT.json [--resamples 10000]
    t43_independent.py dpg  --inputs DPG_INPUTS.json --root ROOT --out OUT.json [--resamples 10000]
    t43_independent.py mpg  --inputs MPG_INPUTS.json --root ROOT --out OUT.json

Written from the PostgreSQL repository's `docs/research/task43/PREREGISTRATION_TASK43_DRAFT.md` (with its dated notes
of 6-7 December 2026) and `TASK43_CROSS_CHECK_REQUEST.md` only, as the request asks. The PostgreSQL analysis code
(`analyze_task43.py`) was not opened. The bootstrap follows the shared convention both engines' analyses already
agree on (Qdrant `analyze_final.ratio`): a new generator seeded 20261204 per comparison; per resample, one draw of
n query indices per used batch in batch order, shared by both arms; a resample in which an arm does not reach 0.90
is dropped; numpy's default (linear) quantiles.

Rules implemented (the request's "Shared rules" and the dated notes):
* recall of a query = hits / k_eff, k_eff from the rows (one value per batch and set, checked); batches with
  k_eff = 0 are excluded and listed.
* C1: a batch mean reaches 0.90 iff 10·S >= 9·n·k_eff (S = summed integer hits). W@0.90 = the first crossing,
  linearly interpolated in mean scored work from the previous grid point with fraction (0.9·n·k - S0)/(S1 - S0)
  clamped at 1; a first-point crossing is an upper bound (A2); no crossing = not attained.
* R(X, Y) = sum_b W_X / sum_b W_Y over batches 1-20 attained by both.
* Latency (within PostgreSQL): per batch, the order statistic s[floor(n/2)] of the per-request latency at the first
  grid point whose full-panel mean reaches 0.90 (C1), held fixed within resamples. F-PG: `elapsed_ns`; D-PG:
  `client_elapsed_ns`.
* Decisions: F-A rule (supported iff R <= 0.90 and CI upper < 1); §5.2 rule (better / worse / equivalent /
  inconclusive at 0.95, 1.05); A2 bound rule; attainment below 80% of eligible batches -> descriptive.
  Bonferroni interval at 0.05 / family size, for context.
"""
import argparse
import glob
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

SEED = 20261204
RESAMPLES = 10_000
MIN_ATTAIN = 0.80
A_BAR = 0.90
MARGIN = (0.95, 1.05)
ELIGIBLE = range(1, 21)

# F-PG cells and families (protocol "Filtering - F-PG", the 7 Dec F-PG-CLI note; request "F-PG filtering").
FPG_IND = {"W1": [1, 0.3, 0.1, 0.03, 0.01, 0.003], "W2": [1, 0.3, 0.1, 0.03, 0.01]}
FPG_COR = {"W1": [0.1, 0.01]}
FPG_SIZE = {"F-PG-A": 11, "F-PG-B": 22, "F-PG-IVF": 22, "F-PG-CLI": 22}
EXHAUSTIVE = {"e1": 2_000_000, "dli_best": 2_000_000, "cli": 2_000_000, "ccli": 2_000_000, "ivfflat": 316}
# D-PG (protocol "Distributed scale - D-PG"): 18 comparisons, S = 8 not run.
DPG_SIZE = 18


def set_name(kind, s):
    return f"test_{kind}_{s:g}"


# ---------- estimator ----------

def reaches(S, n, k):
    """C1, exact in integers: 10 * S >= 9 * n * k."""
    return 10 * int(S) >= 9 * int(n) * int(k)


def batch_w(d, idx=None, work_key="work"):
    """(W | None, info) for one batch's data `d` at the query indices `idx` (all queries if None)."""
    hits = d["hits"] if idx is None else d["hits"][idx]
    work = d[work_key] if idx is None else d[work_key][idx]
    n, k = hits.shape[0], d["k"]
    S = hits.sum(axis=0)
    w = work.mean(axis=0)
    if reaches(S[0], n, k):
        return float(w[0]), {"kind": "upper_bound", "bracket": [0, 0]}
    for i in range(1, len(S)):
        if reaches(S[i], n, k):
            frac = min(1.0, (0.9 * n * k - S[i - 1]) / (S[i] - S[i - 1]))
            return float(w[i - 1] + frac * (w[i] - w[i - 1])), {"kind": "interpolated", "bracket": [i - 1, i],
                                                                 "fraction": float(frac)}
    return None, {"kind": "not_attained"}


def latency_point(d):
    """Index of the first grid point whose full-panel mean reaches 0.90 (C1), or None."""
    n = d["hits"].shape[0]
    S = d["hits"].sum(axis=0)
    for i in range(len(S)):
        if reaches(S[i], n, d["k"]):
            return i
    return None


def batch_latency(d, idx=None):
    """Order statistic s[floor(n/2)] of the latencies at the fixed grid point."""
    j = latency_point(d)
    if j is None:
        return None
    lat = d["lat"][:, j] if idx is None else d["lat"][idx, j]
    s = np.sort(lat)
    return float(s[len(s) // 2])


def ratio(a, b, resamples, metric="work", family_size=1, work_key="work"):
    """R(X, Y) with the paired, batch-stratified query bootstrap. a, b: {batch: data}."""
    rng = np.random.default_rng(SEED)
    batches = [t for t in sorted(set(a) & set(b)) if t in ELIGIBLE]
    per, pa, pb, used = {}, [], [], []
    for t in batches:
        assert a[t]["queries"] == b[t]["queries"], (t, "query sets differ")
        wa, ia = batch_w(a[t], work_key=work_key)
        wb, ib = batch_w(b[t], work_key=work_key)
        if metric == "latency":
            xa = batch_latency(a[t]) if wa is not None else None
            xb = batch_latency(b[t]) if wb is not None else None
        else:
            xa, xb = wa, wb
        per[t] = {"A": xa, "B": xb, "A_info": ia, "B_info": ib}
        if xa is None or xb is None:
            continue
        used.append(t)
        pa.append(xa)
        pb.append(xb)
    out = {"batches": batches, "attained_both": len(used),
           "attained_share": len(used) / len(batches) if batches else 0.0, "per_batch": per}
    if not used:
        out["status"] = "not attained"
        return out
    point = float(np.sum(pa) / np.sum(pb))
    boots = np.empty(resamples)
    for r in range(resamples):
        sa, sb = [], []
        for t in used:
            nq = a[t]["hits"].shape[0]
            idx = rng.integers(0, nq, nq)
            if metric == "latency":
                xa, xb = batch_latency(a[t], idx), batch_latency(b[t], idx)
            else:
                xa, xb = batch_w(a[t], idx, work_key)[0], batch_w(b[t], idx, work_key)[0]
            if xa is None or xb is None:
                sa = sb = None
                break
            sa.append(xa)
            sb.append(xb)
        boots[r] = np.nan if sa is None else np.sum(sa) / np.sum(sb)
    ok = boots[~np.isnan(boots)]
    lvl = 1 - 0.05 / family_size

    def ci(level):
        return [float(np.quantile(ok, (1 - level) / 2)), float(np.quantile(ok, 1 - (1 - level) / 2))]

    out.update({"R": point, "ci95": ci(0.95), "ci_bonferroni": ci(lvl), "bonferroni_level": lvl,
                "resamples_not_reached": int(np.isnan(boots).sum()),
                "status": "ok" if out["attained_share"] >= MIN_ATTAIN else "descriptive (attainment below 80%)"})
    return out


def decide_fa(r):
    if "R" not in r:
        return "not attained"
    if r["status"] != "ok":
        return "descriptive"
    return "supported" if r["R"] <= A_BAR and r["ci95"][1] < 1 else "not supported"


def decide_b(r):
    if "R" not in r:
        return "not attained"
    if r["status"] != "ok":
        return "descriptive"
    lo, hi = r["ci95"]
    if hi < MARGIN[0]:
        return "better"
    if lo > MARGIN[1]:
        return "worse"
    if lo >= MARGIN[0] and hi <= MARGIN[1]:
        return "equivalent"
    return "inconclusive"


def bound_rule(r, d):
    """A2: an upper-bound W on X keeps only decisions that survive R shrinking ("better", "supported"); on Y only
    those that survive R growing ("worse", "not supported"); on both, none."""
    used = [t for t, v in r.get("per_batch", {}).items() if v["A"] is not None and v["B"] is not None]
    ub = {s: [t for t in used if r["per_batch"][t][f"{s}_info"]["kind"] == "upper_bound"] for s in ("A", "B")}
    r["upper_bound_batches"] = ub
    if not (ub["A"] or ub["B"]) or d in ("not attained", "descriptive"):
        return d
    if ub["A"] and ub["B"]:
        ok = False
    elif ub["B"]:
        ok = d in ("worse", "not supported")
    else:
        ok = d in ("better", "supported")
    if not ok:
        r["decision_before_bound_rule"] = d
        return "not decidable (upper bound)"
    return d


def finish(r, x, y, family, size, decider):
    d = decider(r) if decider else ("descriptive (correlated)" if "R" in r else "not attained")
    r["decision"] = bound_rule(r, d) if decider else d
    if "R" not in r:
        r["R"] = None
    pb = r.pop("per_batch", {})
    r["per_batch"] = {str(t): {"X": v["A"], "Y": v["B"], "X_kind": v["A_info"]["kind"], "Y_kind": v["B_info"]["kind"]}
                      for t, v in pb.items()}
    r.update({"X": x, "Y": y, "family": family, "family_size": size})
    return r


# ---------- F-PG loading and gates ----------

def fpg_load(paths, arm, set_, lat_key="elapsed_ns"):
    """Merge one (arm, set) over its windows and query parts. Returns ({batch: data}, gate report).
    A path may be (path, (lo, hi)) (2026-12-09): only batches lo <= t < hi of that window are read, so a cut window's
    half-written batch and a resumed window's overlap are never counted twice."""
    cells = defaultdict(lambda: defaultdict(dict))     # batch -> budget -> query -> row
    oracle = {}
    rep = {"rows": 0, "sum_mismatch": 0, "hits_mismatch": 0, "duplicate_rows": 0, "excluded_batches": [],
           "known_answer": {}}
    rep["out_of_range"] = 0
    rep["admission"] = {}
    for p in paths:
        if isinstance(p, (str, Path)):
            p, (blo, bhi), (qlo, qhi), sha = p, (0, 10 ** 9), (0, 10 ** 9), None
        elif len(p) == 2:
            (p, (blo, bhi)), (qlo, qhi), sha = p, (0, 10 ** 9), None
        else:
            p, (blo, bhi), (qlo, qhi), sha = p
        if sha is not None:      # 2026-12-10: SHA256SUMS hash = the list's; every rows/oracle file = its SHA256SUMS line
            files = [str(Path(f).relative_to(p)) for pat in ("rows.jsonl", "oracle.jsonl")
                     for f in glob.glob(str(Path(p) / "run" / "*" / pat))]
            adm = [rows_admission(p, f, sha) for f in files] or [{"sums_matches_list": False, "file_matches_sums": False}]
            rep["admission"][str(p)] = {"sums_matches_list": all(a["sums_matches_list"] for a in adm),
                                        "file_matches_sums": all(a["file_matches_sums"] for a in adm)}
        for f in glob.glob(str(Path(p) / "run" / "*" / "oracle.jsonl")):
            for line in open(f):
                o = json.loads(line)
                if o["arm"] == arm and o["set"] == set_ and blo <= o["batch"] < bhi and qlo <= o["query"] < qhi:
                    oracle[(o["batch"], o["query"])] = set(o["ties"])
        for f in glob.glob(str(Path(p) / "run" / "*" / "rows.jsonl")):
            for line in open(f):
                r = json.loads(line)
                if r["arm"] != arm or r["set"] != set_ or not blo <= r["batch"] < bhi:
                    continue
                if not qlo <= r["query"] < qhi:
                    rep["out_of_range"] += 1
                    continue
                rep["rows"] += 1
                q = cells[r["batch"]][r["budget"]]
                if r["query"] in q:
                    rep["duplicate_rows"] += 1
                q[r["query"]] = r
                if r["index_scored"] + r["rerank_scored"] != r["scored_total"]:
                    rep["sum_mismatch"] += 1
    data = {}
    for t, by_b in sorted(cells.items()):
        budgets = sorted(by_b)
        queries = sorted(by_b[budgets[0]])
        for b in budgets:
            assert sorted(by_b[b]) == queries, (arm, set_, t, b, "incomplete query set")
        ks = {by_b[b][q]["k_eff"] for b in budgets for q in queries}
        assert len(ks) == 1, (arm, set_, t, "k_eff varies within a batch", ks)
        k = ks.pop()
        if k == 0:
            rep["excluded_batches"].append(t)
            continue
        hits = np.array([[by_b[b][q]["hits"] for b in budgets] for q in queries], dtype=np.int64)
        for b in budgets:
            for q in queries:
                ties = oracle.get((t, q))
                if ties is not None:
                    re = min(k, len(set(by_b[b][q]["ids"]) & ties))
                    if re != by_b[b][q]["hits"]:
                        rep["hits_mismatch"] += 1
        ex = EXHAUSTIVE.get(arm)
        if ex in budgets and set_.startswith("test_ind") or (ex in budgets and set_ in ("val", "test")):
            j = budgets.index(ex)
            rep["known_answer"][str(t)] = bool(hits[:, j].sum() == len(queries) * k)
        data[t] = {"budgets": budgets, "queries": queries, "k": k, "hits": hits,
                   "work": np.array([[by_b[b][q]["scored_total"] for b in budgets] for q in queries], float),
                   "iwork": np.array([[by_b[b][q]["index_scored"] for b in budgets] for q in queries], float),
                   "rerank": np.array([[by_b[b][q]["rerank_scored"] for b in budgets] for q in queries], float),
                   "lat": np.array([[by_b[b][q][lat_key] for b in budgets] for q in queries], float)}
    rep["batches"] = sorted(data)
    rep["oracle_rows"] = len(oracle)
    rep["pass"] = (rep["sum_mismatch"] == 0 and rep["hits_mismatch"] == 0 and rep["duplicate_rows"] == 0
                   and rep["out_of_range"] == 0 and all(rep["known_answer"].values())
                   and all(a["sums_matches_list"] and a["file_matches_sums"] for a in rep["admission"].values()))
    return data, rep


def fpg_schedule():
    rows = []
    for wl in ("W1", "W2"):
        for s in FPG_IND[wl]:
            st = set_name("ind", s)
            rows.append((wl, st, "F-PG-A", "dli_best", "e1", "work"))
            for y, fam in (("hnsw", "F-PG-B"), ("ivfflat", "F-PG-IVF")):
                for m in ("work", "latency"):
                    rows.append((wl, st, fam, "dli_best", y, m))
            for x in ("cli", "ccli"):
                rows.append((wl, st, "F-PG-CLI", x, "dli_best", "work"))
        for s in FPG_COR.get(wl, []):
            st = set_name("cor", s)
            rows.append((wl, st, "correlated", "dli_best", "e1", "work"))
            for y in ("hnsw", "ivfflat"):
                for m in ("work", "latency"):
                    rows.append((wl, st, "correlated", "dli_best", y, m))
            for x in ("cli", "ccli"):
                rows.append((wl, st, "correlated", x, "dli_best", "work"))
    return rows


def analyze_fpg(inputs, root, resamples, log=print):
    where = defaultdict(list)                     # (workload, arm, set) -> [paths]
    for e in inputs["runs"]:
        for st in e["sets"]:
            loc = e.get("path", e.get("dir")).replace("$ROOT", root)
            b = (0, 10 ** 9) if "batches" not in e else tuple(int(x) for x in str(e["batches"]).split(":"))
            q = (0, 10 ** 9) if str(e.get("queries", "all")) == "all" else tuple(int(x) for x in str(e["queries"]).split(":"))
            loc = (loc, b, q, e.get("sha256sums_sha256"))
            where[(e["workload"], e["arm"], st)].append(loc)
    cache, gates, out = {}, {}, []

    def get(wl, arm, st):
        key = (wl, arm, st)
        if key not in cache:
            cache[key], gates["|".join(key)] = fpg_load(where[key], arm, st)
        return cache[key]

    for wl, st, fam, x, y, metric in fpg_schedule():
        if (wl, x, st) not in where or (wl, y, st) not in where:
            out.append({"workload": wl, "set": st, "family": fam, "X": x, "Y": y, "metric": metric,
                        "decision": "not run", "R": None})
            continue
        a, b = get(wl, x, st), get(wl, y, st)
        size = FPG_SIZE.get(fam, 1)
        decider = None if fam == "correlated" else (decide_fa if fam == "F-PG-A" else decide_b)
        r = finish(ratio(a, b, resamples, metric, size), x, y, fam, size if decider else None, decider)
        r.update({"workload": wl, "set": st, "metric": metric})
        if metric == "work":   # descriptive index-only ratio beside every total-work ratio (5 Dec amendment)
            ri = ratio(a, b, resamples, "work", 1, work_key="iwork")
            r["index_only"] = {"R": ri.get("R"), "ci95": ri.get("ci95"), "attained_both": ri["attained_both"]}
        out.append(r)
        log(json.dumps({k: r.get(k) for k in ("workload", "set", "family", "X", "Y", "metric", "R", "decision")}),
            flush=True)
    return out, gates


# ---------- D-PG ----------

def rows_admission(d, rel, expected_sums_sha=None):
    """Admission of one file without the whole run directory (2026-12-09): the run's SHA256SUMS hashes to the input
    list's `sha256sums_sha256`, and the file's own hash equals its SHA256SUMS entry."""
    import hashlib
    sums = (Path(d) / "SHA256SUMS").read_bytes()
    own = hashlib.sha256(sums).hexdigest()
    listed = {ln.split()[1].lstrip("*").removeprefix("./"): ln.split()[0] for ln in sums.decode().splitlines() if ln.strip()}
    h = hashlib.sha256()
    with open(Path(d) / rel, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {"sums_matches_list": expected_sums_sha is None or own == expected_sums_sha,
            "file_matches_sums": listed.get(rel) == h.hexdigest()}


def dpg_load(paths, arm):
    """paths: run dirs, or (dir, (qlo, qhi), sums_sha) (2026-12-09): a part reads only its queries qlo <= q < qhi
    (rows outside are counted in `out_of_range` and fail the gate) and is admitted by `rows_admission`."""
    cells = defaultdict(lambda: defaultdict(dict))
    rep = {"rows": 0, "sum_mismatch": 0, "duplicate_rows": 0, "out_of_range": 0, "known_answer": {}, "admission": {}}
    for p in paths:
        p, (qlo, qhi), sha = (p, (0, 10 ** 9), None) if isinstance(p, (str, Path)) else p
        if sha is not None:
            rep["admission"][str(p)] = rows_admission(p, f"{arm}/rows.jsonl", sha)
        for line in open(Path(p) / arm / "rows.jsonl"):
            r = json.loads(line)
            if not qlo <= r["query"] < qhi:
                rep["out_of_range"] += 1
                continue
            rep["rows"] += 1
            q = cells[r["batch"]][r["budget"]]
            if r["query"] in q:
                rep["duplicate_rows"] += 1
            q[r["query"]] = r
            if r["scored_total"] != sum(r["shard_scored"]):
                rep["sum_mismatch"] += 1
    data = {}
    for t, by_b in sorted(cells.items()):
        budgets = sorted(by_b)
        queries = sorted(by_b[budgets[0]])
        for b in budgets:
            assert sorted(by_b[b]) == queries, (arm, t, b, "incomplete query set")
        ks = {by_b[b][q]["k_eff"] for b in budgets for q in queries}
        assert len(ks) == 1, (arm, t, "k_eff varies")
        k = ks.pop()
        hits = np.array([[by_b[b][q]["recall30_g1"] for b in budgets] for q in queries], dtype=np.int64)
        if arm == "dli_best" and 2_000_000 in budgets:
            j = budgets.index(2_000_000)
            rep["known_answer"][str(t)] = bool(hits[:, j].sum() == len(queries) * k)
        data[t] = {"budgets": budgets, "queries": queries, "k": k, "hits": hits,
                   "work": np.array([[by_b[b][q]["scored_total"] for b in budgets] for q in queries], float),
                   "lat": np.array([[by_b[b][q]["client_elapsed_ns"] for b in budgets] for q in queries], float)}
    rep["batches"] = sorted(data)
    rep["queries"] = len(data[min(data)]["queries"]) if data else 0
    rep["pass"] = (rep["sum_mismatch"] == 0 and rep["duplicate_rows"] == 0 and rep["out_of_range"] == 0
                   and all(rep["known_answer"].values())
                   and all(a["sums_matches_list"] and a["file_matches_sums"] for a in rep["admission"].values()))
    return data, rep


def analyze_dpg(inputs, root, resamples, log=print):
    where = defaultdict(list)
    for e in inputs["runs"]:
        loc = e.get("path", e.get("dir")).replace("$ROOT", root)
        if "queries" in e:
            lo, hi = (int(x) for x in str(e["queries"]).split(":"))
            loc = (loc, (lo, hi), e.get("sha256sums_sha256"))
        where[(e["arm"], int(e["S"]))].append(loc)
    cache, gates, out = {}, {}, []

    def get(arm, S):
        if (arm, S) not in cache:
            cache[(arm, S)], gates[f"{arm}|S={S}"] = dpg_load(where[(arm, S)], arm)
        return cache[(arm, S)]

    for S in (2, 4, 8):
        for x, y in (((("dli_best", S)), ("dli_best", 1)), (("hnsw", S), ("hnsw", 1)), (("dli_best", S), ("hnsw", S))):
            for metric in ("work", "latency"):
                lab = {"X": f"{x[0]}(S={x[1]})", "Y": f"{y[0]}(S={y[1]})", "metric": metric, "family": "D-PG",
                       "family_size": DPG_SIZE}
                if x not in where or y not in where:
                    out.append({**lab, "R": None, "decision": "not run"})
                    continue
                r = finish(ratio(get(*x), get(*y), resamples, metric, DPG_SIZE), lab["X"], lab["Y"], "D-PG",
                           DPG_SIZE, decide_b)
                r["metric"] = metric
                out.append(r)
                log(json.dumps({k: r.get(k) for k in ("X", "Y", "metric", "R", "decision")}), flush=True)
    return out, gates


def dpg_rerun_check(orig_inputs, rerun_inputs, root):
    """D-PG single-cluster rerun check (author decision of 9 Dec 2026; written before any rerun data existed).
    Per (arm, S): every (batch, budget, query) row of the rerun must have the same `scored_total` and `recall30_g1`
    as the original, and the two row sets must cover the same keys. Per rerun part: its hosts and the median
    `shard_client_ns - shard_server_ns` per shard (ms), expected about 1-2 ms after single-cluster placement."""
    def key_rows(inputs):
        out = defaultdict(dict)
        for e in inputs["runs"]:
            d = e.get("dir", e.get("path")).replace("$ROOT", root)
            lo, hi = (int(x) for x in str(e.get("queries", "0:1000000000")).split(":"))
            for line in open(Path(d) / e["arm"] / "rows.jsonl"):
                r = json.loads(line)
                if lo <= r["query"] < hi:
                    out[(e["arm"], int(e["S"]))][(r["batch"], r["budget"], r["query"])] = (r["scored_total"],
                                                                                           r["recall30_g1"])
        return out
    o, n = key_rows(orig_inputs), key_rows(rerun_inputs)
    cells = {}
    for cell in sorted(set(o) | set(n)):
        a, b = o.get(cell, {}), n.get(cell, {})
        diff = sum(a[k] != b[k] for k in set(a) & set(b))
        cells[f"{cell[0]}|S={cell[1]}"] = {"rows_original": len(a), "rows_rerun": len(b),
                                           "keys_only_one_side": len(set(a) ^ set(b)), "value_differences": diff,
                                           "equal": diff == 0 and set(a) == set(b)}
    parts = []
    for e in rerun_inputs["runs"]:
        d = Path(e.get("dir", e.get("path")).replace("$ROOT", root))
        gaps = defaultdict(list)
        for line in open(d / e["arm"] / "rows.jsonl"):
            r = json.loads(line)
            for i, (c, sv) in enumerate(zip(r["shard_client_ns"], r["shard_server_ns"])):
                gaps[i].append((c - sv) / 1e6)
        hosts = (d / "hosts.txt").read_text().split() if (d / "hosts.txt").exists() else []
        parts.append({"arm": e["arm"], "S": e["S"], "queries": e.get("queries"), "hosts": hosts,
                      "median_gap_ms": [float(np.median(gaps[i])) for i in sorted(gaps)]})
    return {"cells": cells, "all_equal": all(c["equal"] for c in cells.values()), "parts": parts}


# ---------- M-PG ----------

def mpg_build(path, arm, B, fs=(1.0, 0.5, 0.25)):
    """Knob (smallest grid point whose batch-20 mean G1 reaches 0.90 under C1), F and the three budgets."""
    rows = [json.loads(l) for l in open(Path(path) / arm / "rows.jsonl")]
    t = max(r["batch"] for r in rows)
    by_b = defaultdict(list)
    for r in rows:
        if r["batch"] == t:
            by_b[r["budget"]].append(r)
    knob = None
    for b in sorted(by_b):
        hits = sum(r["recall30_g1"] for r in by_b[b])
        n, k = len(by_b[b]), by_b[b][0]["k_eff"]
        if reaches(hits, n, k):
            knob = {"budget": b, "mean_recall_g1": hits / (n * k), "queries": n}
            break
    F = sum(int(open(f).read().split()[0]) for f in glob.glob(str(Path(path) / "nodes" / "*.F-bytes.txt")))
    mib = 2 ** 20
    return {"arm": arm, "batch": t, "knob": knob, "F_bytes": F, "B_bytes": B,
            "budgets_mib": {str(f): math.ceil((B + f * F) / mib) for f in fs}}


def order_stat(values, p):
    """The PostgreSQL protocol's percentile: s[floor(p * n)] of the n sorted values (p50 = s[500], p95 = s[950])."""
    v = sorted(values)
    return v[int(math.floor(p * len(v)))]


def mpg_eval(path, budget_bytes, uncapped=None, k=30):
    """One capped evaluation (added 2026-12-09, written from the M-PG protocol and the cross-check request before any
    PostgreSQL M-PG output was opened). Recomputed from `eval/rows.jsonl`: per pass the query count, mean G1 recall
    (sum of hits / (n * k)), p50 and p95 client latency (order statistic, ms) and mean scored work; answer consistency
    (every query's hits and scored work equal across the passes, equal to the build's hits, and equal to the uncapped
    full-memory evaluation's rows when given). Cap: the recorded cgroup limit must equal the budget recomputed here
    from B and F, memory+swap must equal it, the host must have verified it, and the peak charge must not exceed it.
    Recorded as measured (not recomputable from rows): major faults, read bytes and the cgroup peak components."""
    path = Path(path)
    rows = [json.loads(l) for l in open(path / "eval" / "rows.jsonl")]
    by_pass = defaultdict(dict)
    for r in rows:
        assert r["query"] not in by_pass[r["pass"]], (path, r["pass"], r["query"], "duplicate row")
        by_pass[r["pass"]][r["query"]] = r
    passes = sorted(by_pass)
    queries = sorted(by_pass[passes[0]])
    out = {"path": str(path), "passes": []}
    for ps in passes:
        rs = by_pass[ps]
        assert sorted(rs) == queries, (path, ps, "query sets differ across passes")
        lat = [rs[q]["client_ns"] / 1e6 for q in queries]
        out["passes"].append({"pass": ps, "queries": len(queries),
                              "mean_recall_g1": sum(rs[q]["recall30_g1"] for q in queries) / (len(queries) * k),
                              "p50_client_ms": order_stat(lat, 0.50), "p95_client_ms": order_stat(lat, 0.95),
                              "mean_scored": sum(rs[q]["scored"] for q in queries) / len(queries)})
    ref = by_pass[passes[0]]
    mism = {"across_passes": 0, "against_build": 0, "against_uncapped": 0}
    for ps in passes:
        for q in queries:
            r = by_pass[ps][q]
            mism["across_passes"] += (r["recall30_g1"], r["scored"]) != (ref[q]["recall30_g1"], ref[q]["scored"])
            mism["against_build"] += r["recall30_g1"] != r["build_recall30_g1"]
    if uncapped is not None:
        un = {}
        for l in open(Path(uncapped) / "eval" / "rows.jsonl"):
            r = json.loads(l)
            if r["pass"] == 1:
                un[r["query"]] = r
        assert sorted(un) == queries, (path, "uncapped query set differs")
        mism["against_uncapped"] = sum((ref[q]["recall30_g1"], ref[q]["scored"]) != (un[q]["recall30_g1"], un[q]["scored"])
                                       for q in queries)
    out["mismatches"] = mism
    out["consistent"] = not any(mism.values())
    host = json.load(open(path / "cgroup-host.json"))
    obs = host["observation"]
    out["cap"] = {"budget_bytes": budget_bytes, "requested_bytes": host["requested_bytes"],
                  "limit_bytes": obs["memory_limit_bytes"], "memsw_limit_bytes": obs["memory_plus_swap_limit_bytes"],
                  "peak_charged_bytes": obs["peak_charged_bytes"], "limit_verified": bool(host["limit_verified"])}
    c = out["cap"]
    out["cap_enforced"] = (None if budget_bytes is None else
                           c["requested_bytes"] == c["limit_bytes"] == c["memsw_limit_bytes"] == budget_bytes
                           and c["limit_verified"] and c["peak_charged_bytes"] <= budget_bytes)
    recorded = json.load(open(path / "eval" / "passes.json"))
    out["recorded"] = [{"pass": x["pass"], "server_major_faults": x["server_major_faults"],
                        "server_read_bytes": x["server_read_bytes"], "cgroup_peak": x["cgroup_peak"]}
                       for x in recorded["passes"]]
    return out


def checksums(d, expected_sha=None):
    """Admission: SHA256SUMS of a run directory verifies (`sha256sum -c`), and its own hash equals the input list's."""
    import hashlib
    import subprocess
    sums = Path(d) / "SHA256SUMS"
    own = hashlib.sha256(sums.read_bytes()).hexdigest()
    ok = subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=d, capture_output=True).returncode == 0
    return {"verified": ok, "sums_sha256": own, "matches_list": expected_sha is None or own == expected_sha}


def mpg_B_from_base(base_dirs):
    """Final B (amendment of 8 Dec): the peak anonymous memory plus the peak shared memory, each the maximum over the
    six full-memory 1M runs and their passes (recorded cgroup peaks, `eval/passes.json`)."""
    anon, shared = [], []
    for d in base_dirs:
        for x in json.load(open(Path(d) / "eval" / "passes.json"))["passes"]:
            anon.append(int(x["cgroup_peak"]["anonymous"]))
            shared.append(int(x["cgroup_peak"]["shared"]))
    return max(anon) + max(shared), max(anon), max(shared)


def analyze_mpg(inputs, root):
    """INPUTS, the PostgreSQL side's published format (dated note of 9 Dec 2026): {"builds": [{"arm", "dir", ...}],
    "base": [{"arm", "knob", "dir", ...}], "evals": [{"arm", "knob", "f", "budget_bytes", "dir", ...}]}, each entry
    with `sha256sums_sha256`; `path` is accepted for `dir` and a top-level `B_bytes` overrides the recomputation.
    B is recomputed from the base runs; each evaluation's budget is recomputed from B and its arm's F,
    ceil((B + f * F) / MiB) MiB in bytes, and compared with the list's `budget_bytes`; each evaluation is checked
    against its arm's base run (the uncapped full-memory evaluation at the same knob)."""
    loc = lambda e: e.get("dir", e.get("path")).replace("$ROOT", root)
    admission = {}
    for kind in ("builds", "base", "evals"):
        for e in inputs.get(kind, []):
            admission[f'{kind}/{e["arm"]}/{e.get("f", "-")}'] = checksums(loc(e), e.get("sha256sums_sha256"))
    base = {e["arm"]: e for e in inputs.get("base", [])}
    if "B_bytes" in inputs:
        B, anon, shared = int(inputs["B_bytes"]), None, None
    else:
        B, anon, shared = mpg_B_from_base([loc(e) for e in base.values()])
    builds = [mpg_build(loc(e), e["arm"], B) for e in inputs["builds"]]
    F = {b["arm"]: b["F_bytes"] for b in builds}
    knobs = {b["arm"]: (b["knob"] or {}).get("budget") for b in builds}
    mib = 2 ** 20
    base_out = []
    for arm, e in sorted(base.items()):
        r = mpg_eval(loc(e), budget_bytes=None)
        r.update({"arm": arm, "knob": e.get("knob"), "knob_equals_build": e.get("knob") == knobs.get(arm)})
        base_out.append(r)
    evals = []
    for e in inputs.get("evals", []):
        budget = math.ceil((B + float(e["f"]) * F[e["arm"]]) / mib) * mib
        un = base.get(e["arm"])
        r = mpg_eval(loc(e), budget, loc(un) if un else None)
        r.update({"arm": e["arm"], "f": e["f"], "knob": e.get("knob"),
                  "budget_matches_list": e.get("budget_bytes") in (None, budget)})
        evals.append(r)
    return {"B_bytes": B, "B_peak_anonymous": anon, "B_peak_shared": shared, "admission": admission,
            "admitted": all(v["verified"] and v["matches_list"] for v in admission.values()),
            "builds": builds, "base": base_out, "evals": evals}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("study", choices=["fpg", "dpg", "mpg", "dpg-rerun"])
    p.add_argument("--orig-inputs", help="dpg-rerun: the original D-PG inputs list")
    p.add_argument("--inputs", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--resamples", type=int, default=RESAMPLES)
    a = p.parse_args(argv)
    inputs = json.loads(Path(a.inputs).read_text())
    if a.study == "dpg-rerun":
        r = dpg_rerun_check(json.loads(Path(a.orig_inputs).read_text()), inputs, a.root)
        Path(a.out).write_text(json.dumps(r, indent=1))
        print(json.dumps({"all_equal": r["all_equal"],
                          "max_gap_ms": max(max(x["median_gap_ms"] or [0]) for x in r["parts"])}))
        return
    if a.study == "fpg":
        comps, gates = analyze_fpg(inputs, a.root, a.resamples)
    elif a.study == "dpg":
        comps, gates = analyze_dpg(inputs, a.root, a.resamples)
    else:
        comps, gates = analyze_mpg(inputs, a.root), {}
    if a.study == "mpg":
        Path(a.out).write_text(json.dumps({"study": "mpg", "analyzer": "Qdrant-side independent (t43_independent.py)",
                                           "results": comps}, indent=1))
        print(json.dumps({"B_bytes": comps["B_bytes"], "admitted": comps["admitted"],
                          "builds": len(comps["builds"]), "base": len(comps["base"]), "evals": len(comps["evals"]),
                          "consistent": all(e["consistent"] for e in comps["evals"]),
                          "caps_enforced": all(e["cap_enforced"] for e in comps["evals"])}))
        return
    counts = defaultdict(lambda: defaultdict(int))
    for c in comps:
        if "decision" in c:
            counts[c["family"]][c["decision"]] += 1
    Path(a.out).write_text(json.dumps({"study": a.study, "analyzer": "Qdrant-side independent (t43_independent.py)",
                                       "resamples": a.resamples, "seed": SEED, "gates": gates,
                                       "decisions": {k: dict(v) for k, v in counts.items()}, "results": comps},
                                      indent=1))
    print(json.dumps({"decisions": {k: dict(v) for k, v in counts.items()},
                      "gates_pass": {k: v.get("pass") for k, v in gates.items()}}))


if __name__ == "__main__":
    main()
