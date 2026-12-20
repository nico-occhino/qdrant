#!/usr/bin/env python3
"""Acceptance of one A13 arm's completed windows, in order (written 2026-12-16, after the runs, before any gate output).

    a13_accept.py --arm E1 --runs RUNS_DIR --windows DIR DIR ... --plan plan.json --corpus corpus.f16 --out OUT.json

Nothing here is a new rule. Per window: `a13_analyze.gates` (A13.6, the deciding frozen gates), SHA256SUMS, COMPLETE.json,
and the provenance checks of `a13_review_window.py` (A13 E-14). Per arm: the windows tile batches 0..20, and the §6 gate 3
read-back (`oracle_check.check`) of every stored_sample.bin; a13.pbs did not run that gate. Gate 5 of §6 (native equals
control) needs the offline control policy, which A13 did not run: reported, not evaluated.

--reviewed MANIFEST (E-21, 2026-12-20): a window killed during its final state save has no COMPLETE.json or SHA256SUMS. Only if the
manifest records its blind review as PASS and the author's acceptance (E-14) do the manifest's post-hoc hashes stand in for
SHA256SUMS, and the review for COMPLETE.json. Any other window without those files still stops the script."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

import a13_review_window as V
import a13_analyze as Z
import oracle_check as O

p = argparse.ArgumentParser()
for x in ("arm", "runs", "plan", "corpus", "out"):
    p.add_argument("--" + x, required=True)
p.add_argument("--windows", nargs="+", required=True)
p.add_argument("--reviewed")
a = p.parse_args()
reviewed = {j["job"]: j["review"] for j in json.loads(Path(a.reviewed).read_text())["jobs"]
            if j.get("review", {}).get("result", "").startswith("PASS") and j.get("accepted", "").startswith("ACCEPTED by the author")} \
    if a.reviewed else {}
plan, corpus = json.loads(Path(a.plan).read_text()), np.memmap(a.corpus, dtype="<f2", mode="r").reshape(-1, O.F.DIM)
first, out, tiled, oracle = None, [], [], []
for name in a.windows:
    d = Path(a.runs) / name
    span = re.search(r"-w(\d+)-(\d+)-\d+\.", name)
    batches = f"{span[1]}:{span[2]}"
    lo, hi = Z.batch_range(batches)
    log = (d / "run.log").read_text(errors="replace")
    files = sorted(f for f in (d / "run").rglob("*") if f.is_file())
    job = re.search(r"-(\d+\.pbs-m1\.metacentrum\.cz)$", name)[1]
    killed = job in reviewed and not (d / "COMPLETE.json").exists() and not (d / "SHA256SUMS").exists()
    if killed:
        listed = reviewed[job]["sha256_posthoc"]
    else:
        sums = [ln.split(None, 1) for ln in (d / "SHA256SUMS").read_text().splitlines()]
        listed = {f.strip().lstrip("*").removeprefix("./"): h for h, f in sums}
    g = Z.gates({"arm": a.arm, "path": str(d / "run"), "batches": batches, "log": str(d / "run.log")}, plan)
    sha = {f: hashlib.sha256((d / f).read_bytes()).hexdigest() for f in listed}
    label = f"-w{lo}-{hi}" if killed else json.loads((d / "COMPLETE.json").read_text())["label"]
    first = first or d
    head = lambda q: (q / "binary.sha256").read_text().split()[0]
    checks = {
        "COMPLETE.json names this window and no FAILED.json": label.endswith(f"-w{lo}-{hi}") and not (d / "FAILED.json").exists(),
        "benchmark passed, exit 0, no panic": len(re.findall(r"^test result: ok\. 1 passed; 0 failed", log, re.M)) == 1
        and "panicked" not in log and re.findall(r"^\s*Exit status: (\d+)", log, re.M) == ["0"],
        "unit tests passed": "test result: ok. 2 passed" in (d / "unit-tests.log").read_text(),
        "SHA256SUMS clean and covers every result file": sha == listed and {str(f.relative_to(d)) for f in files} <= set(listed),
        "same binary in every window": head(d) == head(first),
        "same settings in every window": V.env(d) == V.env(first),
        "same CPU model in every window": V.cpu(d) is not None and V.cpu(d) == V.cpu(first),
        "same plan check in every window": (d / "plan-check.txt").read_text() == (first / "plan-check.txt").read_text(),
        "every result line is whole JSON": all(V.whole_json(f) for f in files if f.suffix == ".jsonl"),
        "only the window's batches are present": sorted(q.name for q in (d / "run").glob("batch_*"))
        == [f"batch_{t:02d}" for t in Z.EVALUATED if lo <= t < hi]}
    tiled += range(lo, hi)
    o = O.check(corpus, d / "run")
    oracle += o["batches"]
    out.append({"window": d.name, "cpu": V.cpu(d), "gates": g, "checks": checks, "pass": g["pass"] and all(checks.values()),
                "binary": head(d), "killed_in_state_save_reviewed_and_accepted": killed,
                "env_diff": sorted(set(V.env(d).items()) ^ set(V.env(first).items())),
                "rows": {str(f.relative_to(d)): sum(1 for _ in open(f, "rb")) for f in files if f.name.endswith("rows.jsonl")},
                "sha256sums_sha256": None if killed else hashlib.sha256((d / "SHA256SUMS").read_bytes()).hexdigest()})
arm = {"windows tile batches 0..20": tiled == list(range(21)),
       "oracle read-back (section 6 gate 3)": {q["batch"] for q in oracle} >= {"batch_00", "batch_20"}
       and all(q["identical"] == q["sampled"] > 0 for q in oracle)}
res = {"arm": a.arm, "windows": out, "oracle": oracle, "arm_checks": arm, "not_evaluated": "section 6 gate 5 (no control policy in A13)",
       "pass": all(w["pass"] for w in out) and all(arm.values())}
Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
for w in out:
    g = w["gates"]
    print(a.arm, w["window"].split(".")[0], "PASS" if w["pass"] else "FAIL",
          {k: v for k, v in g.items() if isinstance(v, bool)}, "known", g["known_answer_per_batch"], "nonmono", g["non_monotone_points"],
          "failed checks", [k for k, v in w["checks"].items() if not v], w["env_diff"])
print(a.arm, arm, oracle, "PASS" if res["pass"] else "FAIL")
