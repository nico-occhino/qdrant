"""Tests of a13_make_inputs.py, a13_admit.py and a13_descriptive.py (synthetic windows, plus the real acceptance records)."""
import copy
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import a13_make_inputs as M  # noqa: E402
import a13_descriptive as D  # noqa: E402
import test_a13_analyze as T  # noqa: E402

acc = {a: json.loads((HERE.parent / "derived" / f"a13_accept_{a}.json").read_text()) for a in M.ARMS}
out = M.make(acc, {}, "test")
assert len(out["runs"]) == 4 + 4 + 3 + 5 + 4 + 4 and all(len(e["binary_sha256"]) == 64 for e in out["runs"])

manifest = {j["job"]: j for j in json.loads((HERE / "PBS_MANIFEST.json").read_text())["jobs"] if "job" in j}
assert len({e["job"] for e in out["runs"]}) == 24 and all(e["job"] in manifest for e in out["runs"]), "every window's job is in the manifest"
for e in out["runs"]:       # a window without SHA256SUMS needs the reviewed post-hoc hashes (26716144 failed on this lookup)
    assert e["sha256sums_sha256"] or manifest[e["job"]]["review"]["sha256_posthoc"], e["job"]
assert json.loads((HERE / "a13_inputs.json").read_text())["runs"] == out["runs"], "the frozen list is what the records give"


def refused(change, arm):
    a = copy.deepcopy(acc)
    change(a[arm])
    try:
        M.make(a, {}, "test")
    except ValueError:
        return True
    return False


assert refused(lambda r: r["windows"].pop(1), "IVF5"), "gap"
assert refused(lambda r: r["windows"][0]["gates"].update(monotone_work=False), "E1"), "a gate no rule covers"
assert refused(lambda r: r["windows"][0]["gates"].update(known_answer=False), "HNSW"), "A13.16 is for E1 and DLI-best only"
assert refused(lambda r: r["windows"][1]["checks"].update({"same binary in every window": False}), "IVF5"), "no decision for IVF5"
assert refused(lambda r: r["arm_checks"].update({"oracle read-back (section 6 gate 3)": False}), "HNSW")
print("input list: OK")

with tempfile.TemporaryDirectory() as t:
    root = Path(t)
    runs = []
    for lo, hi in ((0, 6), (6, 21)):
        d = root / "runs" / f"w{lo}"
        T.write(d, "run", "IVF5", 100, lo, hi)
        led = [json.loads(x) for x in open(d / "run/batches.jsonl")]
        with open(d / "run/batches.jsonl", "w") as f:
            for r in led:
                f.write(json.dumps({**r, "ingest_seconds": 10.0 if r["batch"] else 1000.0,
                                    "segments": [{"live": r["live"], "deleted": 0, "learned_buckets": 4, "appendable": False}]}) + "\n")
        (d / "run.log").write_text(f"RESUME_OK after_batch={lo - 1} live=1\nMaximum resident set size (kbytes): {lo + 1000}\n")
        (d / "binary.sha256").write_text("ab  x\n")
        files = [f for f in d.rglob("*") if f.is_file()]
        (d / "SHA256SUMS").write_text("".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  ./{f.relative_to(d)}\n" for f in files))
        runs.append({"arm": "IVF5", "path": f"$ROOT/runs/w{lo}/run", "batches": f"{lo}:{hi}", "job": str(lo), "binary_sha256": "ab",
                     "sha256sums_sha256": hashlib.sha256((d / "SHA256SUMS").read_bytes()).hexdigest(), "admission": "A13 gates passed"})
    x = D.describe("IVF5", runs, t)
    # mean recall 25/30 at knob 2 and 28/30 at knob 4: fraction (0.9 - 25/30) / 0.1 = 2/3; mean work 150 k -> 300, 600
    assert abs(x["mean_W"] - 500) < 1e-9 and x["per_batch"]["20"]["knob"] == 4 and x["maintenance_seconds_per_batch"] == 10.0
    assert x["batch0_seconds"] == 1000.0 and abs(x["peak_rss_gb"] - 1006 * 1024 / 1e9) < 1e-12
    assert abs(x["index_overhead_bytes_per_point"] - (4 * (768 * 4 + 4) + 4 * 120 + 8 * 5) / 120) < 1e-9
    print("descriptive: OK")
    (root / "in.json").write_text(json.dumps({"runs": runs, "a13_16": {}}))
    (root / "plan.json").write_text(json.dumps(T.plan()))
    (root / "m.json").write_text('{"jobs": []}')
    admit = lambda: subprocess.run([sys.executable, "-I", str(HERE / "a13_admit.py"), "--inputs", f"{t}/in.json", "--root", t, "--plan",  # noqa: E731
                                    f"{t}/plan.json", "--manifest", f"{t}/m.json", "--out", f"{t}/o.json"], capture_output=True, text=True)
    r = admit()
    assert r.returncode == 0, r.stdout + r.stderr
    f = root / "runs/w6/run/batch_20/rows.jsonl"
    good = f.read_text()
    f.write_text(good.replace('"recall30_g1": 28', '"recall30_g1": 27', 1))
    assert admit().returncode != 0, "a changed row must fail"
    f.write_text(good)
    (f.parent / "extra.jsonl").write_text("{}\n")
    assert admit().returncode != 0, "an unlisted result file must fail"
    print("admission: OK")
