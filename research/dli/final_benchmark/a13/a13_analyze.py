"""A13 analysis (PREREGISTRATION.md §A13, A13.4-A13.6a, A13.10; frozen 2026-12-04 and 2026-12-07). Written
2026-12-08, before any A13 row exists (the pilots are queued).

    a13_analyze.py pilot  --runs PILOT.json --out OUT.json
    a13_analyze.py gates  --part PART.json --plan plan.json --out G.json
    a13_analyze.py families --inputs a13_inputs.json --root ROOT --out OUT.json [--resamples 10000]

pilot (A13.4): one run per arm (PILOT.json: {"runs": [{"arm", "path"}]}), validation panel `val`, batches 0 and 5.
  Per arm and batch the W@0.90 kind of `analyze_final.interp`: "interpolated" (the grid brackets 0.90), "upper_bound"
  (the first grid point already reaches it; A2 handles it), "not_attained" (no grid point reaches it: the grid must be
  extended above, A13.4), or "missing". The tool reports; the grid note is the author's.

gates (A13.6, §6 per job, plus E-2's reopen): for one window part {"arm", "path", "batches": "lo:hi", "log"}:
  * ledger: batches.jsonl lists exactly batches lo..hi-1, with the plan's live count and live-set sha256;
  * reopen: a part with lo > 0 printed `RESUME_OK after_batch=<lo-1>` in its job log (the harness asserts the digest);
  * completeness: every evaluated batch of the window has a work row and a timed row for every test query at every knob;
    CLI and C-CLI may time only the W@0.90 grid point (E-9, 2026-12-11; gate code updated 2026-12-15, before any test
    row was read);
  * monotone work (A3.3: IVF/5's widening restart allowed, `analyze_final.widening_restart`);
  * known answer: per evaluated batch mean G1 recall >= 0.999 at the exhaustive knob (HNSW: Qdrant exact search).
  Timed answers equal to the work rows are asserted in the harness (and re-checked here on recall).

families: INPUTS `runs`, one entry per admitted window part (`admission` "A13 gates passed"); the parts of one arm are
  merged per batch (`load`: `analyze_final.load_rows` per part, batches lo <= t < hi), test panel. Estimator `analyze_final.ratio`,
  unchanged (W@0.90 first crossing with C1, latency = median single-thread latency at that grid point, paired
  batch-stratified bootstrap, 10,000 resamples, seed 20261204, restarted per comparison). Eligible batches: evaluated
  batches t >= 1, i.e. {5, 10, 15, 20} (batch 0 descriptive, A13.2).
  * Family A-100M (size 1): R(DLI-best, E1), work, the section 5.1 rule (supported iff R <= 0.90 and CI upper < 1), A2.
  * Family B-100M (size 4): R(DLI-best, HNSW), R(DLI-best, IVF5), work and latency, the section 5.2 rule with A2.
  * Family CLI-100M (size 4, A13.10): R(CLI, Y), work, Y in {E1, DLI-best, IVF5, HNSW}; verdicts as Family B, A2.
  * Exploratory (A13.10): R(C-CLI, CLI), work and latency; CLI latency against each Y, descriptive.
  An arm with no admitted part gives "not run" for its comparisons.
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import analyze_final as A  # noqa: E402

WORKLOAD = "W1"          # insert-only, eligible batches t >= 1 (analyze_final.eligible)
EVALUATED = (0, 5, 10, 15, 20)
PILOT_BATCHES = (0, 5)
POLICY = {"E1": "mdn_code", "DLI-best": "proportional_native", "IVF5": "static_nprobe", "HNSW": "hnsw_ef",
          "CLI": "cli_budget", "C-CLI": "cli_budget"}
EXACT_POLICY = {"HNSW": "hnsw_exact"}   # the others: the policy's exhaustive (last) knob
W090_TIMED = ("CLI", "C-CLI")   # E-9: these arms may time only the W@0.90 grid point
ADMISSION = "A13 gates passed"
FAMILIES = {"A-100M": 1, "B-100M": 4, "CLI-100M": 4}


# ---------- pilot ----------

def pilot(runs):
    out = {}
    for r in runs:
        data = A.load_rows(r["path"], "rows.jsonl", POLICY[r["arm"]], "val")
        per = {}
        for t in PILOT_BATCHES:
            if t not in data:
                per[t] = {"kind": "missing"}
                continue
            w, info = A.batch_w(data, t)
            curve = data[t]["recall"].mean(axis=0)
            per[t] = {**info, "W": w, "budgets": data[t]["budgets"], "mean_recall_first": float(curve[0]),
                      "mean_recall_last": float(curve[-1])}
            if "bracket" in info:
                per[t]["bracket_knobs"] = [data[t]["budgets"][i] for i in info["bracket"]]
        kinds = {v["kind"] for v in per.values()}
        verdict = ("missing batches" if "missing" in kinds else
                   "extend the grid above (A13.4)" if "not_attained" in kinds else
                   "brackets (upper bound at the first point: A2)" if "upper_bound" in kinds else "brackets")
        out[r["arm"]] = {"batches": {str(t): v for t, v in per.items()}, "verdict": verdict}
    return out


# ---------- gates ----------

def _read(path):
    return [json.loads(line) for line in open(path)] if Path(path).exists() else []


def batch_range(s):
    lo, hi = (int(x) for x in s.split(":"))
    assert 0 <= lo < hi, s
    return lo, hi


def w090_knob(work):
    """Position of the first grid point whose full-panel mean G1 reaches 0.90 (C1), or None."""
    hit = np.flatnonzero(A.reaches(work["recall"].mean(axis=0)))
    return int(hit[0]) if hit.size else None


def timed_ok(arm, work, timed):
    """Timed answers equal the work rows. Every knob must be timed, except that CLI and C-CLI may time only the W@0.90
    grid point (A13 E-9, 2026-12-11: "the timed = work gate applies to that budget"); if no knob reaches 0.90 there is
    then no timed row."""
    if timed is None:
        return arm in W090_TIMED and w090_knob(work) is None
    if timed["budgets"] == work["budgets"]:
        return np.array_equal(timed["recall"], work["recall"])
    j = w090_knob(work)
    return (arm in W090_TIMED and j is not None and timed["budgets"] == [work["budgets"][j]]
            and np.array_equal(timed["recall"][:, 0], work["recall"][:, j]))


def gates(part, plan):
    run, arm = Path(part["path"]), part["arm"]
    lo, hi = batch_range(part["batches"])
    policy, metas = POLICY[arm], {m["index"]: m for m in plan["batches"]}
    g = {"arm": arm, "batches": part["batches"]}
    log = _read(run / "batches.jsonl")
    g["ledger"] = [x["batch"] for x in log] == list(range(lo, hi)) and all(
        x["live"] == metas[x["batch"]]["live_count"] and x["live_sha256"] == metas[x["batch"]]["live_sha256"]
        for x in log)
    if lo > 0:
        text = Path(part["log"]).read_text() if part.get("log") and Path(part["log"]).exists() else ""
        g["reopen"] = re.search(rf"^RESUME_OK after_batch={lo - 1} ", text, re.M) is not None
    missing, known, non_mono, restarts, timed_bad = [], {}, [], [], 0
    gate_arm = "IVF" if arm == "IVF5" else arm   # A3.3 widening restart: IVF only
    for t in [t for t in EVALUATED if lo <= t < hi]:
        n = metas[t]["sets"]["test"]["n"]
        work = A.load_rows(run, "rows.jsonl", policy, "test").get(t)
        timed = A.load_rows(run, "timed_rows.jsonl", policy, "test").get(t)
        untimed = timed is None and arm in W090_TIMED and work is not None and w090_knob(work) is None
        if work is None or work["recall"].shape[0] != n or not (untimed or (timed and timed["recall"].shape[0] == n)):
            missing.append(t)
            continue
        if not timed_ok(arm, work, timed):
            timed_bad += 1
        mean_w = work["work"].mean(axis=0)
        for i in np.flatnonzero(np.diff(mean_w) < -1e-9):
            point = {"batch": t, "knobs": [work["budgets"][i], work["budgets"][i + 1]]}
            (restarts if A.widening_restart(gate_arm, work, i) else non_mono).append(point)
        if arm in EXACT_POLICY:
            ex = A.load_rows(run, "rows.jsonl", EXACT_POLICY[arm], "test").get(t)
            known[t] = float(ex["recall"][:, 0].mean()) if ex is not None and ex["recall"].shape[0] == n else None
        else:
            known[t] = float(work["recall"][:, -1].mean())
    g["evaluated"] = [t for t in EVALUATED if lo <= t < hi]
    g["completeness"] = not missing
    g["missing_batches"] = missing
    g["monotone_work"] = not non_mono
    g["non_monotone_points"] = non_mono
    g["widening_restart_points"] = restarts
    g["known_answer_per_batch"] = {str(t): v for t, v in known.items()}
    g["known_answer"] = all(v is not None and v >= A.KNOWN for v in known.values())
    g["timed_matches_work"] = timed_bad == 0
    g["pass"] = all(v for v in g.values() if isinstance(v, bool))
    return g


# ---------- families ----------

def schedule():
    rows = [("A-100M", "DLI-best", "E1", "work")]
    for y in ("HNSW", "IVF5"):
        rows += [("B-100M", "DLI-best", y, m) for m in ("work", "latency")]
    rows += [("CLI-100M", "CLI", y, "work") for y in ("E1", "DLI-best", "IVF5", "HNSW")]
    rows += [("exploratory", "C-CLI", "CLI", m) for m in ("work", "latency")]
    rows += [("descriptive", "CLI", y, "latency") for y in ("E1", "DLI-best", "IVF5", "HNSW")]
    for fam, size in FAMILIES.items():
        assert sum(r[0] == fam for r in rows) == size, fam
    return rows


def load(parts, name, policy, panel="test"):
    """{batch: arrays} over an arm's window parts, each (dir, (lo, hi)); `analyze_final.load_rows` per part, keeping
    batches lo <= t < hi only. Windows are disjoint in batches, so a batch comes from exactly one part."""
    out = {}
    for run, (lo, hi) in parts:
        for t, d in A.load_rows(run, name, policy, panel).items():
            if lo <= t < hi:
                assert t not in out, (run, t, "batch in two parts")
                out[t] = {**d, "queries": list(range(d["recall"].shape[0]))}
    return out


class Arm:
    def __init__(self, name, parts):
        self.name = name
        self.work = load(parts, "rows.jsonl", POLICY[name])
        self.timed = load(parts, "timed_rows.jsonl", POLICY[name])


def compare(x, y, metric, family, resamples):
    for t in set(x.work) & set(y.work):
        assert x.work[t]["queries"] == y.work[t]["queries"], (t, "query sets differ")
    size = FAMILIES.get(family, 1)
    rng = np.random.default_rng(A.SEED)
    if metric == "latency":
        r = A.ratio(x.work, y.work, WORKLOAD, resamples, rng, "latency", x.timed, y.timed, family_size=size)
    else:
        r = A.ratio(x.work, y.work, WORKLOAD, resamples, rng, family_size=size)
    if "R" not in r:
        r["R"], decision = None, "not attained"
    elif family == "A-100M":
        decision = A.family_a(r)
    elif family in ("B-100M", "CLI-100M"):
        decision = A.family_b(r)
    else:
        decision = family
    if r["R"] is not None and family in FAMILIES:
        decision = A.bound_adjust({**r, "decision": decision})
    r["decision"] = decision
    pb = r.pop("per_batch", {})
    r["per_batch"] = {str(t): {"X": v["A"], "Y": v["B"], "X_kind": v["A_info"]["kind"], "Y_kind": v["B_info"]["kind"]}
                      for t, v in pb.items()}
    return r


def families(inputs, root, resamples=A.RESAMPLES, log=print):
    parts = defaultdict(list)
    for e in inputs["runs"]:
        assert e["admission"] == ADMISSION and e["arm"] in POLICY, e
        parts[e["arm"]].append(e)
    arms, cover = {}, {}
    for arm, es in sorted(parts.items()):
        es = sorted(es, key=lambda e: batch_range(e["batches"]))
        ranges = [batch_range(e["batches"]) for e in es]
        assert all(a[1] == b[0] for a, b in zip(ranges, ranges[1:])) and ranges[0][0] == 0, (arm, ranges, "gap")
        cover[arm] = {"ranges": [e["batches"] for e in es], "cpus": sorted({e.get("cpu") for e in es} - {None})}
        arms[arm] = Arm(arm, [(e["path"].replace("$ROOT", root), batch_range(e["batches"])) for e in es])
    comps = []
    for fam, xn, yn, metric in schedule():
        row = {"family": fam, "family_size": FAMILIES.get(fam), "X": xn, "Y": yn, "metric": metric}
        if xn not in arms or yn not in arms:
            row.update({"R": None, "decision": "not run"})
        else:
            row.update(compare(arms[xn], arms[yn], metric, fam, resamples))
        comps.append(row)
        log(json.dumps({k: row.get(k) for k in ("family", "X", "Y", "metric", "R", "ci95", "decision")}), flush=True)
    return {"estimator": "analyze_final.py (unchanged)", "resamples": resamples, "arms": cover, "comparisons": comps}


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("pilot")
    a.add_argument("--runs", required=True)
    a.add_argument("--out", required=True)
    b = sub.add_parser("gates")
    b.add_argument("--part", required=True)
    b.add_argument("--plan", required=True)
    b.add_argument("--out", required=True)
    c = sub.add_parser("families")
    c.add_argument("--inputs", required=True)
    c.add_argument("--root", required=True)
    c.add_argument("--resamples", type=int, default=A.RESAMPLES)
    c.add_argument("--out", required=True)
    args = p.parse_args()
    if args.cmd == "pilot":
        out = pilot(json.loads(Path(args.runs).read_text())["runs"])
        print(json.dumps({k: v["verdict"] for k, v in out.items()}, indent=1))
    elif args.cmd == "gates":
        out = gates(json.loads(Path(args.part).read_text()), json.loads(Path(args.plan).read_text()))
        print(json.dumps({"pass": out["pass"]}))
    else:
        out = families(json.loads(Path(args.inputs).read_text()), args.root, args.resamples)
    Path(args.out).write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
