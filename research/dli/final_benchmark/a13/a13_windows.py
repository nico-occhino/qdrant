"""A13 window planning (A13.6 E-2, A13.10, A13.11): cut each arm's 21 batches into windows that fit the job rule, and
chain them so each window starts when its predecessor ends.

    a13_windows.py plan --pilot RUN_DIR --plan plan.json --arm ARM --out windows.json
                        [--target-hours 20] [--timed-factor 1.0] [--safety 1.3]
    a13_windows.py chain --windows windows.json --in STAGED_DIR --pbs PBS_DIR [--after JOBID]

`plan` reads the arm's pilot `run/batches.jsonl` (batches 0-5 of W1-100M; validation panel evaluated at batches 0 and
5) and projects every batch t of the full run:
* ingest_t: batch 0 as measured; batches 1-20 from a least-squares line in the live count over the pilot's batches
  1-5 (IVF5: rebuild batches t % 5 == 0 from a line through the pilot's two rebuilds, batches 0 and 5);
* evaluation at the evaluated batches {0, 5, 10, 15, 20}: proportional to the live count, from the pilot's evaluation
  at batch 0 (elapsed between batch 0's log and batch 1's start); the test panel replaces the validation panel (same
  size), and the timed single-thread pass adds `timed-factor` times that (set from the first window's measurement;
  1.0 until then);
* a safety factor on every projected second (default 1.3).
Windows are greedy: batches are added while the projected window stays under `target-hours` (20 h for the 24 h rule;
50 h for IVF5's 60 h windows). A batch that alone exceeds the target is reported as infeasible; it is never split.

`chain` prints the qsub commands (run them on the frontend) for MODE=window jobs of one arm, each `-W depend=afterok`
on the previous one (and on `--after` for the first), with the resources of A13 windows (16 CPUs, 384 GB, 800 GB SSD,
cluster halmir = AMD EPYC 7543 only, A13 E-6 of 2026-12-10, so every timed window runs on one CPU model) and the
walltime of the job rule (24 h; IVF5 60 h). `--mem` overrides the memory for later windows (author's decision).
"""
import argparse
import json
from pathlib import Path

import numpy as np

EVALUATED = (0, 5, 10, 15, 20)
N_BATCHES = 21


def read_pilot(run_dir):
    rows = [json.loads(line) for line in open(Path(run_dir) / "batches.jsonl")]
    rows.sort(key=lambda r: r["batch"])
    return rows


def ingest_of(r):
    """Writes plus maintenance of one batch: `ingest_seconds` (DLI, static and HNSW harness) or `writes_seconds` +
    `maintenance_seconds` (CLI harness)."""
    if "ingest_seconds" in r:
        return float(r["ingest_seconds"])
    return float(r.get("writes_seconds", 0.0) + r.get("maintenance_seconds", 0.0))


def eval_of_batch0(by):
    """Evaluation seconds of batch 0: `eval_seconds` when logged (CLI harness), else the gap between batch 0's and
    batch 1's cumulative `elapsed_seconds` minus batch 1's ingest."""
    if "eval_seconds" in by[0]:
        return float(by[0]["eval_seconds"])
    return float(by[1]["elapsed_seconds"] - by[0]["elapsed_seconds"] - ingest_of(by[1]))


def project(pilot, live, arm, timed_factor=1.0, safety=1.3):
    """Projected seconds per batch t (ingest plus evaluation), for t in 0..20."""
    by = {r["batch"]: r for r in pilot}
    assert 0 in by and 1 in by, "the pilot must have logged batches 0 and 1"
    ing = {t: ingest_of(by[t]) for t in by}
    eval0 = eval_of_batch0(by)
    eval_per_live = max(eval0, 0.0) / live[0]
    later = [t for t in sorted(by) if t >= 1 and not (arm == "IVF5" and t % 5 == 0)]
    x = np.array([live[t] for t in later], float)
    y = np.array([ing[t] for t in later], float)
    slope, icept = np.polyfit(x, y, 1) if len(later) >= 2 else (0.0, float(y.mean()))
    rebuild = None
    if arm == "IVF5" and 5 in by:
        rb = [(live[t], ing[t]) for t in (0, 5)]
        rebuild = np.polyfit([p[0] for p in rb], [p[1] for p in rb], 1)
    out = []
    for t in range(N_BATCHES):
        if t == 0:
            s = ing[0]
        elif arm == "IVF5" and t % 5 == 0 and rebuild is not None:
            s = float(np.polyval(rebuild, live[t]))
        else:
            s = float(icept + slope * live[t])
        if t in EVALUATED:
            s += eval_per_live * live[t] * (1.0 + timed_factor)
        out.append(max(s, 0.0) * safety)
    return out


def windows(seconds, target_hours):
    target = target_hours * 3600.0
    res, lo, acc = [], 0, 0.0
    infeasible = [t for t, s in enumerate(seconds) if s > target]
    for t, s in enumerate(seconds):
        if acc + s > target and t > lo:
            res.append({"window": f"{lo}:{t}", "projected_hours": round(acc / 3600, 2)})
            lo, acc = t, 0.0
        acc += s
    res.append({"window": f"{lo}:{N_BATCHES}", "projected_hours": round(acc / 3600, 2)})
    return res, infeasible


def chain(win, arm, stage, pbs, after=None, mem="384gb"):
    walltime = "60:00:00" if arm == "IVF5" else "24:00:00"
    sel = f"1:ncpus=16:mem={mem}:scratch_ssd=800gb:cluster=halmir"
    lines = ["set -e", f"cd {pbs}", f"prev={after or ''}"]
    for w in win["windows"]:
        lo, hi = w["window"].split(":")
        dep = '${prev:+-W depend=afterok:$prev}'
        lines.append(f'prev=$(qsub -N a13-w-{arm}-{lo}-{hi} {dep} -l select={sel} -l walltime={walltime} '
                     f'-v MODE=window,ARM={arm},WINDOW={lo}:{hi},IN={stage} a13.pbs); echo "{arm} {lo}:{hi} $prev"')
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("plan")
    a.add_argument("--pilot", required=True)
    a.add_argument("--plan", required=True)
    a.add_argument("--arm", required=True)
    a.add_argument("--target-hours", type=float)
    a.add_argument("--timed-factor", type=float, default=1.0)
    a.add_argument("--safety", type=float, default=1.3)
    a.add_argument("--out", required=True)
    c = sub.add_parser("chain")
    c.add_argument("--windows", required=True)
    c.add_argument("--in", dest="stage", required=True)
    c.add_argument("--pbs", required=True)
    c.add_argument("--after")
    args = p.parse_args()
    if args.cmd == "plan":
        plan = json.loads(Path(args.plan).read_text())
        live = {m["index"]: m["live_count"] for m in plan["batches"]}
        target = args.target_hours or (50.0 if args.arm == "IVF5" else 20.0)
        sec = project(read_pilot(args.pilot), live, args.arm, args.timed_factor, args.safety)
        win, bad = windows(sec, target)
        out = {"arm": args.arm, "target_hours": target, "timed_factor": args.timed_factor, "safety": args.safety,
               "projected_hours_per_batch": [round(s / 3600, 3) for s in sec], "windows": win,
               "infeasible_batches": bad}
        Path(args.out).write_text(json.dumps(out, indent=1))
        print(json.dumps({"windows": win, "infeasible_batches": bad}))
    else:
        print(chain(json.loads(Path(args.windows).read_text()), json.loads(Path(args.windows).read_text())["arm"],
                    args.stage, args.pbs, args.after), end="")


if __name__ == "__main__":
    main()
