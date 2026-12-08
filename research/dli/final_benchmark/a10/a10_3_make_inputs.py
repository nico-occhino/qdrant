"""Write a10_3_inputs.json, the frozen input list of the A10.3 analysis (PREREGISTRATION.md A10.3, A10.4).

    a10_3_make_inputs.py --a10 A10_DIR --jobs JOBID[,JOBID...] --out a10_3_inputs.json [--partial]

Reads only small files of each selected job directory `A10_DIR/a10_3/<label>-<jobid>*` (gates.json, COMPLETE.json or
FAILED.json, hardware.txt), so it can run on the frontend. The job list is explicit: cancelled, failed and replaced
jobs are excluded by not naming them (their record is a10/PBS_MANIFEST.json).

A job is admitted when:
* its label parses as a10-3-<arm>-S<S>[-q<lo>-<hi>] with arm DLI-best or HNSW;
* its gates.json passed (a10_3_run_gates.py, run inside the job);
* it either wrote COMPLETE.json, or exited in phase "persist" only (the cleanup fault of the runs submitted before
  42999be7a: data and gates complete, recorded in the manifest), or carries a RECOVERY.json written by the post-hoc
  recovery job (2026-12-08): "persist hang" (gates passed, then killed in pbsdsh; checksums taken after the job) or
  "partial batches" (killed at walltime after batch N-1; gates re-run on batches 0..N-1, the rest from a resumed part
  `-b<N>-21`). The analysis job re-checks SHA256SUMS accordingly;
* hardware.txt lists S nodes of one CPU model.
For each (arm, S) the query ranges must partition the panel exactly (one whole-panel job, or disjoint ranges covering
0..N), and within each query range the batch ranges must partition 0..21 (default: the whole run). Without --partial every (arm, S) of the design must be present; --partial (pipeline checks only) allows
missing cells and marks the file as not the frozen input.
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

DESIGN = [("DLI-best", 1), ("DLI-best", 2), ("DLI-best", 4), ("HNSW", 1), ("HNSW", 2), ("HNSW", 4)]
# A14.3 (frozen 2026-12-06): the CLI arms at S in {1, 2, 4}, with --design cli.
DESIGN_CLI = [("CLI", 1), ("CLI", 2), ("CLI", 4), ("C-CLI", 1), ("C-CLI", 2), ("C-CLI", 4)]
PANEL = 1000
LABEL = re.compile(r"^a10-3-(DLI-best|HNSW|CLI|C-CLI)-S(\d+)(?:-q(\d+)-(\d+))?(?:-b(\d+)-(\d+))?-(\d+)\.")
N_BATCHES = 21
ADMITTED = "A10.3 gates passed"


def job_dir(a10, job):
    hits = sorted((Path(a10) / "a10_3").glob(f"*-{job}.*"))
    if len(hits) != 1:
        raise ValueError(f"job {job}: expected one directory, found {[h.name for h in hits]}")
    return hits[0]


def entry(d, root_prefix):
    m = LABEL.match(d.name)
    if not m:
        raise ValueError(f"{d.name}: label does not parse")
    arm, s, lo, hi, blo, bhi, job = (m.group(1), int(m.group(2)), m.group(3), m.group(4), m.group(5), m.group(6),
                                     m.group(7))
    recovery = json.loads((d / "RECOVERY.json").read_text()) if (d / "RECOVERY.json").exists() else None
    gates = json.loads((d / "gates.json").read_text()) if (d / "gates.json").exists() else {}
    if gates.get("pass") is not True:
        raise ValueError(f"{d.name}: gates.json missing or not passed")
    if (d / "COMPLETE.json").exists():
        completion = "complete"
    elif (d / "FAILED.json").exists() and json.loads((d / "FAILED.json").read_text()).get("phase") == "persist":
        completion = "persist cleanup fault"
    elif recovery and recovery.get("kind") in ("persist hang", "partial batches"):
        completion = f"{recovery['kind']} (recovered post hoc, 2026-12-08)"
        if recovery["kind"] == "partial batches":
            blo, bhi = recovery["batches"].split(":")
    else:
        raise ValueError(f"{d.name}: neither COMPLETE.json nor a persist-phase FAILED.json")
    models = [line.split(":", 1)[1].strip() for line in (d / "hardware.txt").read_text().splitlines()
              if line.startswith("Model name")]
    if len(models) != s or len(set(models)) != 1:
        raise ValueError(f"{d.name}: hardware.txt lists {models} for S={s}")
    e = {"arm": arm, "S": s, "job": d.name[d.name.rindex(job):], "path": f"{root_prefix}/{d.name}/run",
         "cpu": models[0], "completion": completion, "admission": ADMITTED}
    if lo is not None:
        e["queries"] = f"{lo}:{hi}"
    if blo is not None:
        e["batches"] = f"{int(blo)}:{int(bhi)}"
    return e


def check_cover(entries, partial, design=DESIGN):
    cells = defaultdict(list)
    for e in entries:
        cells[(e["arm"], e["S"])].append(e)
    for key in design:
        if key not in cells and not partial:
            raise ValueError(f"{key}: no admitted job")
    for key, es in cells.items():
        if key not in design:
            raise ValueError(f"{key}: not in the design")
        by_q = defaultdict(list)          # query range -> batch ranges of its parts
        for e in es:
            by_q[e.get("queries")].append(tuple(map(int, e.get("batches", f"0:{N_BATCHES}").split(":"))))
        for q, bs in by_q.items():
            at = 0
            for lo, hi in sorted(bs):
                if lo != at or hi <= lo:
                    raise ValueError(f"{key} queries {q}: batch ranges {sorted(bs)} do not partition 0..{N_BATCHES}")
                at = hi
            if at != N_BATCHES:
                raise ValueError(f"{key} queries {q}: batch ranges {sorted(bs)} end at {at}, not {N_BATCHES}")
        if len(by_q) == 1 and None in by_q:
            continue
        if None in by_q:
            raise ValueError(f"{key}: a whole-panel job mixed with query ranges")
        spans = sorted(tuple(map(int, q.split(":"))) for q in by_q)
        at = 0
        for lo, hi in spans:
            if lo != at or hi <= lo:
                raise ValueError(f"{key}: query ranges {spans} do not partition 0..{PANEL}")
            at = hi
        if at != PANEL:
            raise ValueError(f"{key}: query ranges {spans} end at {at}, not {PANEL}")


def make(a10, jobs, root, partial=False, design=DESIGN):
    a10 = str(Path(a10))
    if not a10.startswith(root):
        raise ValueError(f"{a10} is not under {root}")
    prefix = "$ROOT" + a10[len(root):] + "/a10_3"
    entries = [entry(job_dir(a10, j), prefix) for j in jobs]
    if len({e["job"] for e in entries}) != len(entries):
        raise ValueError("a job is listed twice")
    check_cover(entries, partial, design)
    entries.sort(key=lambda e: (e["arm"], e["S"], int(e.get("queries", "0:0").split(":")[0]),
                                int(e.get("batches", "0:0").split(":")[0])))
    out = {"a10_3": "PREREGISTRATION.md A10.3, A10.3a, A10.3b, A10.4",
           "plan": "$ROOT/final-benchmark-20261126/plans/W1-20261201/plan.json",
           "note": ("Runs whose completion is 'persist cleanup fault' exited 1 in the persist phase after their gates "
                    "(script before 42999be7a); admission re-checks their SHA256SUMS except node-*.log."),
           "runs": entries}
    if partial:
        out["partial"] = "PIPELINE CHECK ONLY: not the frozen A10.3 input list"
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a10", required=True)
    p.add_argument("--root", required=True, help="the campaign root that $ROOT stands for")
    p.add_argument("--jobs", required=True, help="comma-separated PBS job numbers")
    p.add_argument("--out", required=True)
    p.add_argument("--partial", action="store_true")
    p.add_argument("--design", choices=("a10.3", "cli"), default="a10.3", help="cli: the A14.3 CLI arms")
    a = p.parse_args()
    out = make(a.a10, [j.strip() for j in a.jobs.split(",") if j.strip()], a.root.rstrip("/"), a.partial,
               DESIGN_CLI if a.design == "cli" else DESIGN)
    if a.design == "cli":
        out["a10_3"] = "PREREGISTRATION.md A14.3 (frozen 2026-12-06); HNSW comes from a10_3_inputs.json"
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(len(out["runs"]), "runs;", "partial" if a.partial else "complete design")


if __name__ == "__main__":
    main()
