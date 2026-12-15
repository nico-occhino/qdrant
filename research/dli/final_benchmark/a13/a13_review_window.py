#!/usr/bin/env python3
"""Blind review of an A13 window whose job was killed after its benchmark had finished (A13 E-13).

    a13_review_window.py --run RUN_DIR --arm ARM --batches LO:HI --previous RUN_DIR --plan plan.json

The job writes COMPLETE.json and SHA256SUMS last, so a kill during the state save leaves valid rows without them. This checks
what those files would have attested, plus the frozen per-window gates (`a13_analyze.gates`). It prints pass/fail and
counts only: no recall, work or latency value, because no A13 test row may be read before A13.15 is final.
Reads only. Exit 0 only if every check passes. File hashes are printed for the manifest.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import a13_analyze as Z

VOLATILE = ("DLI_P3_BATCH_WINDOW", "DLI_BENCH_HEAD", "DLI_P3_OUTPUT", "RUST_BACKTRACE")


def env(d):
    return {k: v for k, v in (ln.split("=", 1) for ln in (d / "run-env.txt").read_text().splitlines() if "=" in ln)
            if k not in VOLATILE}


def cpu(d):
    m = re.search(r"^Model name:\s*(.+)$", (d / "hardware.txt").read_text(), re.M)
    return m.group(1).strip() if m else None


def whole_json(f):
    data = f.read_bytes()
    lines = data.split(b"\n")
    ok = data.endswith(b"\n")
    for ln in lines[:-1]:
        try:
            json.loads(ln)
        except ValueError:
            ok = False
    return ok


def review(run, arm, batches, previous, plan):
    run, previous = Path(run), Path(previous)
    log, job = (run / "run.log").read_text(errors="replace"), (run / "job.log").read_text(errors="replace")
    first = lambda f: f.read_text().split()[0]
    files = sorted(f for f in (run / "run").rglob("*") if f.is_file())
    prior = json.loads((previous / "COMPLETE.json").read_text())
    ledger = [json.loads(x) for x in open(run / "run" / "batches.jsonl")]
    lo, hi = Z.batch_range(batches)
    g = Z.gates({"arm": arm, "path": str(run / "run"), "batches": batches, "log": str(run / "run.log")}, plan)
    state = run / "save-state.time"
    checks = {
        "no FAILED.json": not (run / "FAILED.json").exists(),
        "benchmark test passed": len(re.findall(r"^test result: ok\. 1 passed; 0 failed", log, re.M)) == 1
        and "panicked" not in log,
        "benchmark process exited 0": re.findall(r"^\s*Exit status: (\d+)", log, re.M) == ["0"],
        "unit tests passed": "test result: ok. 2 passed" in (run / "unit-tests.log").read_text(),
        "previous window complete, same arm, ends where this starts":
            prior["label"].startswith(f"window-{arm}-w") and prior["label"].endswith(f"-{lo}"),
        "same binary as the previous window": first(run / "binary.sha256") == first(previous / "binary.sha256"),
        "same settings as the previous window": env(run) == env(previous),
        "same CPU model as the previous window": cpu(run) is not None and cpu(run) == cpu(previous),
        "plan check same as the previous window": (run / "plan-check.txt").read_text() == (previous / "plan-check.txt").read_text(),
        "state save had started (killed after the benchmark)": state.exists(),
        "no result file written after the save started": all(f.stat().st_mtime <= state.stat().st_mtime + 1 or
                                                              f.stat().st_mtime <= (run / "run.log").stat().st_mtime + 1
                                                              for f in files) if state.exists() else False,
        "every result line is whole JSON": all(whole_json(f) for f in files if f.suffix == ".jsonl"),
        "only the window's batches are present": [x["batch"] for x in ledger] == list(range(lo, hi))
        and sorted(p.name for p in (run / "run").glob("batch_*")) == [f"batch_{t:02d}" for t in Z.EVALUATED if lo <= t < hi],
        **{f"gate: {k}": v for k, v in g.items() if isinstance(v, bool) and k != "pass"},
    }
    rows = {str(f.relative_to(run)): sum(1 for _ in open(f, "rb")) for f in files if f.name.endswith("rows.jsonl")}
    sha = {str(f.relative_to(run)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    return {"run": run.name, "arm": arm, "batches": batches, "cpu": cpu(run), "commit": re.search(r"commit=(\w+)", job).group(1),
            "checks": checks, "pass": all(checks.values()), "rows": rows, "sha256": sha}


def main():
    p = argparse.ArgumentParser()
    for x in ("run", "arm", "batches", "previous", "plan"):
        p.add_argument("--" + x, required=True)
    a = p.parse_args()
    out = review(a.run, a.arm, a.batches, a.previous, json.loads(Path(a.plan).read_text()))
    print(json.dumps(out, indent=1))
    raise SystemExit(not out["pass"])


if __name__ == "__main__":
    main()
