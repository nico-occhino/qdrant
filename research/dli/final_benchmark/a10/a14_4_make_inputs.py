"""Write a14_4_inputs.json, the frozen input list of the A14.4 analysis (PREREGISTRATION.md A14.4).

    a14_4_make_inputs.py --a10 A10_DIR --root ROOT --jobs JOBID[,JOBID...] --out a14_4_inputs.json

Reads only small files of each named job directory `A10_DIR/results/a10f-<WL>-<ARM>-s<s>[-q<lo>-<hi>]-<jobid>*`
(COMPLETE.json, gates.json), so it runs on the frontend. A job is admitted when it wrote COMPLETE.json and its in-job
gates (a10_gates.py on its query range) passed. For every (workload, arm, set) of the F-CLI design the admitted parts'
query ranges must cover 0..1000 exactly (or one whole-panel job), and every design cell must be present.
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

ARMS = ("CLI", "C-CLI")
IND = {"W1": ["1", "0.3", "0.1", "0.03", "0.01", "0.003"], "W2": ["1", "0.3", "0.1", "0.03", "0.01"]}
PANEL = 1000
LABEL = re.compile(r"^a10f-(W1|W2)-(CLI|C-CLI)-s([0-9.]+)(?:-q(\d+)-(\d+))?-(\d+)\.")
ADMITTED = "A10.8 gates passed"


def entry(d, prefix):
    m = LABEL.match(d.name)
    if not m:
        raise ValueError(f"{d.name}: label does not parse")
    wl, arm, s, lo, hi, job = m.groups()
    if not (d / "COMPLETE.json").exists():
        raise ValueError(f"{d.name}: no COMPLETE.json")
    g = json.loads((d / "gates.json").read_text()) if (d / "gates.json").exists() else {}
    if g.get("pass") is not True:
        raise ValueError(f"{d.name}: gates not passed")
    e = {"workload": wl, "arm": arm, "set": f"test_ind_{s}", "job": d.name[d.name.rindex(job):],
         "path": f"{prefix}/{d.name}/run", "admission": ADMITTED}
    if lo is not None:
        e["queries"] = f"{lo}:{hi}"
    return e


def check_cover(entries):
    cells = defaultdict(list)
    for e in entries:
        cells[(e["workload"], e["arm"], e["set"])].append(e)
    for wl, sets in IND.items():
        for arm in ARMS:
            for s in sets:
                if (wl, arm, f"test_ind_{s}") not in cells:
                    raise ValueError(f"{(wl, arm, s)}: no admitted job")
    for key, es in cells.items():
        if len(es) == 1 and "queries" not in es[0]:
            continue
        if any("queries" not in e for e in es):
            raise ValueError(f"{key}: a whole-panel job mixed with query ranges")
        spans = sorted(tuple(map(int, e["queries"].split(":"))) for e in es)
        at = 0
        for lo, hi in spans:
            if lo != at or hi <= lo:
                raise ValueError(f"{key}: ranges {spans} do not partition 0..{PANEL}")
            at = hi
        if at != PANEL:
            raise ValueError(f"{key}: ranges {spans} end at {at}")


def make(a10, root, jobs):
    a10 = str(Path(a10))
    if not a10.startswith(root):
        raise ValueError(f"{a10} is not under {root}")
    prefix = "$ROOT" + a10[len(root):] + "/results"
    entries = []
    for j in jobs:
        hits = sorted((Path(a10) / "results").glob(f"a10f-*-{j}.*"))
        if len(hits) != 1:
            raise ValueError(f"job {j}: expected one directory, found {[h.name for h in hits]}")
        entries.append(entry(hits[0], prefix))
    if len({e["job"] for e in entries}) != len(entries):
        raise ValueError("a job is listed twice")
    check_cover(entries)
    entries.sort(key=lambda e: (e["workload"], e["arm"], e["set"], int(e.get("queries", "0:0").split(":")[0])))
    return {"a14_4": "PREREGISTRATION.md A14.4 (frozen 2026-12-06)", "runs": entries}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a10", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--jobs", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = make(a.a10, a.root.rstrip("/"), [j.strip() for j in a.jobs.split(",") if j.strip()])
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(len(out["runs"]), "runs, full F-CLI design")


if __name__ == "__main__":
    main()
