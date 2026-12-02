"""A9 analysis, Qdrant side (PREREGISTRATION.md A9.5, A9.4b, A9.6b, A9.6c, A9.6d and A7.5).

    a9_analyze.py --inputs INPUTS.json --root ROOT --out OUT.json [--plain-tail a9_plain_tail.json]
                  [--dataset NAME] [--resamples 10000]
    a9_analyze.py --merge PART.json ... --out OUT.json      (the per-dataset parts of one run, in schedule order)

INPUTS.json is the frozen agreement input list (`inputs`: one entry per analysed arm with path, dataset, workload,
arm, plan_variant, admission and analysis_batches; `$ROOT` in paths is replaced by --root). --dataset restricts the
run to one dataset so the work can be split into jobs; the Bonferroni family sizes are fixed (A9.6d) and do not
depend on the split.

The estimator is the primary's, unchanged: `analyze_final.ratio` (W@0.90 under G1 by linear interpolation, first
crossing, never extrapolated; R(X, Y) = mean_t W_X(t) / mean_t W_Y(t) over the eligible batches where both attain;
the paired batch-stratified query bootstrap with 10,000 resamples and seed 20261204, restarted for every
comparison; whole resamples that lose attainment dropped and counted), `latency_at`, `family_a`, `family_b` and
`bound_adjust` (A2). The decision uses the ordinary 95% interval; the Bonferroni interval (level 1 - 0.05 / size) is
reported beside it (A9.6d).

Families (A9.5, A9.4b; sizes fixed by A9.6d):
* A9-A (14): R(DLI-best, E1), work, the section 5.1 rule.
* A9-B (56): R(DLI-best, Y) for Y in {HNSW, S-LMI4}, on work and on latency, the section 5.2 rule.
* A9-C (70): on the 5 cosine datasets, R(C-CLI, Y) and R(CLI, Y) for Y in {DLI-best, HNSW, S-LMI4}, and
  R(C-CLI, CLI), work only. C-CLI is exploratory; a work-only comparison against HNSW is flagged as never reported
  on its own (section 5.2).
* Sensitivity (A9.6c): A9-A and A9-B on llama-128-ip from the f16q runs, each with the size of the decision it
  mirrors, labelled "sensitivity (A9.6c)".

Labels:
* A7.5: an arm admitted as "incomplete, descriptive (A7.5)" contributes only its analysis batches, so the paired
  arm is restricted to the same batches; R and both intervals are reported with no decision.
* A9.6b Rule 1: llama W2 against S-LMI4 or HNSW is "static arm unindexed (exact scan)", decision
  "descriptive (static arm unindexed)"; llama W1, coco W1 and W2 against them keep their decision and are labelled
  "partially unindexed", with the plain-tail summary from derived/a9_plain_tail.json.
* An arm absent from the input list is "missing arm"; one with a failed gate is "failed gate". Neither gives an R.
* No batch attaining for both arms gives R = null and the decision "not attained".
"""
import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import analyze_final as A  # noqa: E402

DATASETS = ["imagenet-align-640-normalized", "arxiv-nomic-768-normalized", "landmark-nomic-768-normalized",
            "coco-nomic-768-normalized", "dreams", "agnews-mxbai-1024-euclidean", "llama-128-ip"]
COSINE = DATASETS[:5]
WORKLOADS = ["W1", "W2"]
FAMILY_SIZE = {"A9-A": 14, "A9-B": 56, "A9-C": 70}
POLICY = {"E1": "mdn_code", "DLI-best": "proportional_native", "S-LMI4": "static_nprobe", "HNSW": "hnsw_ef"}
CLI_ARMS = {"CLI", "C-CLI"}
STATIC = {"S-LMI4", "HNSW"}
GATE_BUDGET = 2_000_000  # CLI gate-only budget, excluded from W@0.90 (A8.3)
UNINDEXED = {("llama-128-ip", "W2")}
PARTIAL = {("llama-128-ip", "W1"), ("coco-nomic-768-normalized", "W1"), ("coco-nomic-768-normalized", "W2")}
PANEL = "test"
A75 = "incomplete, descriptive (A7.5)"


# ---------- loading ----------

def _arrays(by_budget, need_recall):
    budgets = sorted(by_budget)
    queries = sorted(by_budget[budgets[0]])
    for b in budgets:
        assert sorted(by_budget[b]) == queries, (b, "incomplete query set")
    out = {"budgets": budgets, "queries": queries}
    if need_recall:
        g1 = [[by_budget[b][q]["recall30_g1"] for b in budgets] for q in queries]
        assert all(v is not None for row in g1 for v in row), "recall30_g1 missing: not a G1 plan"
        out["recall"] = np.array(g1, dtype=float) / A.K
        out["work"] = np.array([[by_budget[b][q]["_work"] for b in budgets] for q in queries], dtype=float)
    lat = [[by_budget[b][q].get("elapsed_ns", np.nan) for b in budgets] for q in queries]
    out["latency"] = np.array([[np.nan if v is None else v for v in row] for row in lat], dtype=float)
    return out


def load_native(run_dir, name, policy, batches, need_recall=True):
    """{batch: arrays} from run_dir/batch_NN/<name>, only the listed batches; rows of one policy (None: all) and the
    test panel. Work is `scored_total`."""
    out = {}
    for t in batches:
        f = Path(run_dir) / f"batch_{t:02d}" / name
        cells = defaultdict(dict)
        for line in open(f):
            r = json.loads(line)
            if r["set"] == PANEL and (policy is None or r["policy"] == policy):
                r["_work"] = r.get("scored_total")
                cells[r["budget"]][r["query"]] = r
        assert cells, (f, policy, "no rows")
        out[t] = _arrays(cells, need_recall)
    return out


def load_cli(arm_dir, batches):
    """{batch: arrays} from a CLI arm's rows.jsonl (Stage B harness): work is `scored`; the gate budget is excluded."""
    want = set(batches)
    cells = defaultdict(lambda: defaultdict(dict))
    for line in open(Path(arm_dir) / "rows.jsonl"):
        r = json.loads(line)
        if r["set"] != PANEL or r["budget"] == GATE_BUDGET or r["batch"] not in want:
            continue
        r["_work"] = r["scored"]
        cells[r["batch"]][r["budget"]][r["query"]] = r
    assert set(cells) == want, (arm_dir, sorted(want - set(cells)), "batches missing")
    return {t: _arrays(cells[t], True) for t in sorted(cells)}


class Arm:
    """One admitted arm. status: "pass" | "a75" | "failed" | "missing"."""

    def __init__(self, name, status, kind=None, path=None, batches=None, policy="default"):
        self.name, self.status, self.kind, self.path, self.batches = name, status, kind, path, batches
        self.policy = POLICY.get(name) if policy == "default" else policy
        self._work = self._timed = None

    def work(self):
        if self._work is None:
            if self.kind == "cli":
                self._work = load_cli(self.path, self.batches)
            else:
                self._work = load_native(Path(self.path), "rows.jsonl", self.policy, self.batches)
        return self._work

    def timed(self):
        if self._timed is None:
            assert self.kind != "cli", "CLI arms have no timed sweep (A8.4)"
            self._timed = load_native(Path(self.path), "timed_rows.jsonl", self.policy, self.batches, need_recall=False)
        return self._timed


def arm_from_input(e, root):
    path = e["path"].replace("$ROOT", root)
    kind = "cli" if e["arm"] in CLI_ARMS else "native"
    adm = e["admission"]
    if adm == A75:
        status = "a75"
    elif adm == "checksum and receipt verified":
        status = "pass"
    else:
        raise ValueError(f"unknown admission {adm!r} for {e['job']}")
    return Arm(e["arm"], status, kind, path if kind == "cli" else str(Path(path) / "run"), list(e["analysis_batches"]))


# ---------- one comparison ----------

def _clean(r):
    r = dict(r)
    pb = r.pop("per_batch", {})
    r["per_batch"] = {str(t): {"X": v["A"], "Y": v["B"], "X_kind": v["A_info"]["kind"], "Y_kind": v["B_info"]["kind"]}
                      for t, v in pb.items()}
    return r


def compare(x, y, workload, family, metric="work", size=None, resamples=A.RESAMPLES, unindexed=False):
    """R(x, y) for one metric, with its decision and labels. `size` defaults to the family's fixed size."""
    size = size or FAMILY_SIZE[family]
    out = {"X": x.name, "Y": y.name, "metric": metric, "family": family, "family_size": size}
    for arm in (x, y):
        if arm.status in ("missing", "failed"):
            out.update({"R": None, "decision": None, "label": "missing arm" if arm.status == "missing" else "failed gate",
                        "attained_share": None, "absent_arm": arm.name})
            return out
    # The paired bootstrap draws one query-index vector per batch for both arms: their query sets must be identical.
    for t in set(x.work()) & set(y.work()):
        assert x.work()[t]["queries"] == y.work()[t]["queries"], (x.name, y.name, t, "query sets differ")
        if metric == "latency":
            assert x.timed()[t]["queries"] == x.work()[t]["queries"] == y.timed()[t]["queries"], (t, "timed queries")
    rng = np.random.default_rng(A.SEED)  # restarted for every comparison
    if metric == "latency":
        r = A.ratio(x.work(), y.work(), workload, resamples, rng, "latency", x.timed(), y.timed(), family_size=size)
    else:
        r = A.ratio(x.work(), y.work(), workload, resamples, rng, family_size=size)
    if "R" not in r:
        r["R"] = None
        r["decision"] = "not attained"
    else:
        r["decision"] = A.family_a(r) if family == "A9-A" else A.family_b(r)
        r["decision"] = A.bound_adjust(r)
    r = _clean(r)
    labels = []
    if "a75" in (x.status, y.status):
        r["decision"] = None
        r.pop("decision_before_bound_rule", None)
        labels.append(A75)
    elif unindexed:
        r["decision"] = "descriptive (static arm unindexed)"
        r.pop("decision_before_bound_rule", None)
        labels.append("static arm unindexed (exact scan)")
    out.update(r)
    out["labels"] = labels
    return out


# ---------- the A9 families ----------

def schedule(datasets=DATASETS):
    """Every scheduled comparison: (variant, dataset, workload, family, X, Y, metric)."""
    rows = []
    for variant in ("primary", "f16q"):
        for ds in datasets:
            if variant == "f16q" and ds != "llama-128-ip":
                continue
            for wl in WORKLOADS:
                rows.append((variant, ds, wl, "A9-A", "DLI-best", "E1", "work"))
                for y in ("HNSW", "S-LMI4"):
                    for m in ("work", "latency"):
                        rows.append((variant, ds, wl, "A9-B", "DLI-best", y, m))
                if variant == "primary" and ds in COSINE:
                    for x in ("C-CLI", "CLI"):
                        for y in ("DLI-best", "HNSW", "S-LMI4"):
                            rows.append((variant, ds, wl, "A9-C", x, y, "work"))
                    rows.append((variant, ds, wl, "A9-C", "C-CLI", "CLI", "work"))
    return rows


def plain_tail_summary(plain_tail, ds, wl, arm, variant):
    for r in plain_tail["runs"]:
        if (r["dataset"], r["workload"], r["arm"], r["plan_variant"] or "primary") == (ds, wl, arm, variant):
            return {"per_batch": {str(b["batch"]): b["plain_fraction"] for b in r["batches"] if 1 <= b["batch"] <= 20},
                    **r["summary"]}
    raise KeyError((ds, wl, arm, variant))


def analyze(inputs, root, plain_tail=None, only=None, resamples=A.RESAMPLES, log=print):
    arms = {}
    for e in inputs:
        variant = "f16q" if e["plan_variant"] in ("f16q", "f16_query") else "primary"
        key = (variant, e["dataset"], e["workload"], e["arm"])
        assert key not in arms, ("duplicate arm", key)
        arms[key] = arm_from_input(e, root)
    datasets = [only] if only else DATASETS
    out = []
    for variant, ds, wl, fam, xn, yn, metric in schedule(datasets):
        get = lambda n: arms.get((variant, ds, wl, n)) or Arm(n, "missing")
        unindexed = (ds, wl) in UNINDEXED and yn in STATIC
        r = compare(get(xn), get(yn), wl, fam, metric, resamples=resamples, unindexed=unindexed)
        r.update({"variant": variant, "dataset": ds, "workload": wl})
        if variant == "f16q":
            r["labels"].insert(0, "sensitivity (A9.6c)")
        if (ds, wl) in PARTIAL and yn in STATIC:
            r["labels"].append("partially unindexed")
            if plain_tail is not None:
                r["plain_tail"] = plain_tail_summary(plain_tail, ds, wl, yn, variant)
        if "C-CLI" in (xn, yn):
            r["labels"].append("exploratory (C-CLI)")
        if fam == "A9-C" and yn == "HNSW":
            r["labels"].append("work only against HNSW: never reported on its own (section 5.2)")
        out.append(r)
        log(json.dumps({k: r.get(k) for k in ("variant", "dataset", "workload", "family", "X", "Y", "metric",
                                               "R", "ci95", "decision", "labels")}), flush=True)
    return out


def summary_a(comparisons):
    """A9-A: supported cells out of those run, per variant (A9.5 "Reporting")."""
    s = {}
    for v in ("primary", "f16q"):
        cells = [c for c in comparisons if c["family"] == "A9-A" and c["variant"] == v]
        if cells:
            s[v] = {"scheduled": len(cells), "with_R": sum(c["R"] is not None for c in cells),
                    "supported": sum(c["decision"] == "supported" for c in cells)}
    return s


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def merge(parts):
    """One result from the per-dataset parts of one run: same analyzer, estimator, inputs and settings; every
    scheduled comparison exactly once, in schedule order."""
    same = ("analyzer_sha256", "estimator_sha256", "inputs_sha256", "plain_tail_sha256", "numpy", "resamples", "seed",
            "family_sizes")
    for p in parts[1:]:
        assert all(p[k] == parts[0][k] for k in same), "parts come from different runs"
    by = {(c["variant"], c["dataset"], c["workload"], c["family"], c["X"], c["Y"], c["metric"]): c
          for p in parts for c in p["comparisons"]}
    order = schedule()
    assert sum(len(p["comparisons"]) for p in parts) == len(by) == len(order) and set(by) == set(order), "incomplete"
    res = {k: parts[0][k] for k in ("analyzer",) + same}
    res["parts"] = [p["dataset"] for p in parts]
    res["comparisons"] = [by[k] for k in order]
    res["summary_A9_A"] = summary_a(res["comparisons"])
    return res


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--merge", type=Path, nargs="+")
    a.add_argument("--inputs", type=Path)
    a.add_argument("--root")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--plain-tail", type=Path)
    a.add_argument("--dataset", choices=DATASETS)
    a.add_argument("--resamples", type=int, default=A.RESAMPLES)
    args = a.parse_args()
    if args.merge:
        res = merge([json.loads(p.read_text()) for p in args.merge])
        args.out.write_text(json.dumps(res, indent=1, default=float))
        return
    assert args.inputs and args.root, "--inputs and --root are required"
    inputs = json.loads(args.inputs.read_text())["inputs"]
    pt = json.loads(args.plain_tail.read_text()) if args.plain_tail else None
    comps = analyze(inputs, args.root, pt, args.dataset, args.resamples)
    res = {"analyzer": "a9_analyze.py", "analyzer_sha256": sha256(__file__),
           "estimator_sha256": sha256(A.__file__), "inputs_sha256": sha256(args.inputs),
           "plain_tail_sha256": sha256(args.plain_tail) if args.plain_tail else None,
           "numpy": np.__version__, "resamples": args.resamples, "seed": A.SEED, "dataset": args.dataset,
           "family_sizes": FAMILY_SIZE, "comparisons": comps}
    if not args.dataset:
        res["summary_A9_A"] = summary_a(comps)
    args.out.write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
