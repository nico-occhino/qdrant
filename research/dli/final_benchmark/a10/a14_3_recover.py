#!/usr/bin/env python3
"""Post-hoc recovery of A14.3 runs killed after or during measurement (2026-12-08; author: "retrieve their results and
document").

    a14_3_recover.py --run-dir DIR --kind "persist hang" --reason TEXT
    a14_3_recover.py --run-dir DIR --kind "partial batches" --batches 0:17 --plan PLAN --arm CLI --queries 375:500 \
                     --gates-script a10_3_run_gates.py --reason TEXT

* "persist hang": the run measured every batch and its in-job gates passed (gates.json), then hung in the persist phase
  (pbsdsh, after the servers had stopped) until killed; SHA256SUMS and COMPLETE.json were never written.
* "partial batches": the run was killed at walltime after batch N-1; its gates are run now on batches 0..N-1
  (gates.json), and a resumed part `-b<N>-21` evaluates the rest.

Writes, without changing any existing file: SHA256SUMS (every file except job.log, bin/ and these new files, as the job
script would have; refused if one exists) and RECOVERY.json (kind, reason, batch range, the utc of hashing, and that
the checksums were taken after the job). a10_3_make_inputs.py admits such a run with completion "<kind> (recovered
post hoc, 2026-12-08)".
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

NEW = {"SHA256SUMS", "RECOVERY.json", "job.log"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--kind", choices=["persist hang", "partial batches"], required=True)
    p.add_argument("--reason", required=True)
    p.add_argument("--batches")
    p.add_argument("--plan")
    p.add_argument("--arm")
    p.add_argument("--queries")
    p.add_argument("--gates-script")
    a = p.parse_args(argv)
    d = a.run_dir
    for f in ("SHA256SUMS", "RECOVERY.json", "COMPLETE.json"):
        if (d / f).exists():
            sys.exit(f"{d.name}: {f} exists; nothing to recover")
    if a.kind == "partial batches":
        if (d / "gates.json").exists():
            sys.exit(f"{d.name}: gates.json exists; a partial run has none")
        cmd = [sys.executable, "-I", a.gates_script, "--run", str(d / "run"), "--plan", a.plan, "--arm", a.arm,
               "--set", "test", "--batches", a.batches, "--out", str(d / "gates.json")]
        if a.queries:
            cmd += ["--queries", a.queries]
        rc = subprocess.run(cmd).returncode
        if rc != 0:
            sys.exit(f"{d.name}: gates on batches {a.batches} did not pass (see gates.json)")
    gates = json.loads((d / "gates.json").read_text())
    if gates.get("pass") is not True:
        sys.exit(f"{d.name}: gates.json did not pass")
    files = sorted(f for f in d.rglob("*") if f.is_file() and f.name not in NEW and "bin" not in f.relative_to(d).parts)
    with open(d / "SHA256SUMS", "x") as out:
        for f in files:
            out.write(f"{sha256(f)}  ./{f.relative_to(d)}\n")
    rec = {"kind": a.kind, "reason": a.reason, "checksums": "post hoc (taken after the job ended)",
           "hashed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files_hashed": len(files),
           "gates_pass": True, "gates_evaluated_batches": gates.get("evaluated_batches")}
    if a.batches:
        rec["batches"] = a.batches
    with open(d / "RECOVERY.json", "x") as f:
        f.write(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({"run": d.name, **rec}))


if __name__ == "__main__":
    main()
