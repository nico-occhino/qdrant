"""Admission re-check inside the A13 analysis job: every window of the input list against its own checksums and gates.

    a13_admit.py --inputs a13_inputs.json --root ROOT --plan plan.json --manifest PBS_MANIFEST.json --out OUT.json

Per window: every file of SHA256SUMS (or, for the two windows reviewed under E-14, the manifest's post-hoc hashes) still has its
recorded hash, the list itself has the accepted hash, and `a13_analyze.gates` passes. `known_answer` may fail for E1 and
DLI-best only, and only with the A13.16 full search passed (fullcheck.json). Exit 1 if any window fails. Prints no value."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a13_analyze as Z  # noqa: E402

p = argparse.ArgumentParser()
for x in ("inputs", "root", "plan", "manifest", "out"):
    p.add_argument("--" + x, required=True)
a = p.parse_args()
spec, plan = json.loads(Path(a.inputs).read_text()), json.loads(Path(a.plan).read_text())
post = {j["job"]: j["review"]["sha256_posthoc"] for j in json.loads(Path(a.manifest).read_text())["jobs"]
        if j.get("review", {}).get("result", "").startswith("PASS")}
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
full_ok = {arm: json.loads((Path(s["full"].replace("$ROOT", a.root)) / "fullcheck.json").read_text()).get("pass") is True
           and sha(s["accept"].replace("$ROOT", a.root)) == s["accept_sha256"] for arm, s in spec["a13_16"].items()}
out = []
for e in spec["runs"]:
    run = Path(e["path"].replace("$ROOT", a.root))
    d = run.parent
    if e["sha256sums_sha256"] is None:
        listed, list_ok = post[e["job"]], True
    else:
        listed = {f.strip().lstrip("*").removeprefix("./"): h for h, f in
                  (ln.split(None, 1) for ln in (d / "SHA256SUMS").read_text().splitlines())}
        list_ok = sha(d / "SHA256SUMS") == e["sha256sums_sha256"]
    results = {str(f.relative_to(d)) for f in run.rglob("*") if f.is_file()}
    hashes = list_ok and results <= set(listed) and all(sha(d / f) == h for f, h in listed.items())
    g = Z.gates({"arm": e["arm"], "path": str(run), "batches": e["batches"], "log": str(d / "run.log")}, plan)
    bad = {k for k, v in g.items() if v is False} - {"pass"}
    if full_ok.get(e["arm"]):
        bad -= {"known_answer"}
    ok = hashes and not bad and (d / "binary.sha256").read_text().split()[0] == e["binary_sha256"]
    out.append({"arm": e["arm"], "batches": e["batches"], "job": e["job"], "files": len(listed), "hashes": hashes,
                "failed_gates": sorted(bad), "pass": bool(ok)})
    print(e["arm"], e["batches"], e["job"], "pass" if ok else "FAIL", sorted(bad), flush=True)
Path(a.out).write_text(json.dumps({"a13_16_full_search": full_ok, "windows": out, "pass": all(r["pass"] for r in out)}, indent=1) + "\n")
sys.exit(0 if out and all(r["pass"] for r in out) else 1)
