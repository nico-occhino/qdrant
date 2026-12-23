"""Input lists of the DLI-best top-k rerun (PREREGISTRATION.md A17): A11 and A10.3 with the new DLI-best runs.

    topk_make_inputs.py plan     --out-dir DIR                      # before the runs: job -> path, admission PENDING
    topk_make_inputs.py finalize --study a11|a10_3|all --topk TOPK_DIR --out-dir DIR   # after a study's runs: admission checks, CPU models
    topk_make_inputs.py resolve  --in LIST --topk TOPK_DIR --out F  # in the analysis job: $TOPK -> TOPK_DIR

Every entry that is not DLI-best is copied unchanged from the frozen a11_inputs.json / a10_3_inputs.json; every
DLI-best entry is replaced by its rerun part. Old and new DLI-best parts are never mixed: finalize needs every run of the
study (4 for A11, 16 for A10.3; A17 clarification 4). Until 2026-12-23 the tool asked for all 20 at once, stricter than A17.
A PENDING list cannot be analysed (a11_analyze.py and a10_3_analyze.py assert the admission text).
finalize reads only small files of each job directory (COMPLETE.json, gates.json, setting-check.txt, hardware.txt); the
analysis job re-checks SHA256SUMS and the gates. $TOPK is the rerun's output root, which is not under $ROOT.
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMMIT = "adb4c2c818542031d7cf368bb20dfcef83850360"
SETTING = "materialize_topk true"
S1 = [f"{i * 125}:{(i + 1) * 125}" for i in range(8)]
S24 = [f"{i * 250}:{(i + 1) * 250}" for i in range(4)]
# (job, workload, queries) and (job, S, queries), as submitted (qstat, 2026-12-22, all queued or held).
A11 = [(26702719, "W2", None), (26702720, "W1", "0:334"), (26702721, "W1", "334:667"), (26702722, "W1", "667:1000")]
A10_3 = ([(26702723 + i, 1, q) for i, q in enumerate(S1)] + [(26702732 + i, 2, q) for i, q in enumerate(S24)]
         + [(26702736 + i, 4, q) for i, q in enumerate(S24)])


def planned():
    host = "pbs-m1.metacentrum.cz"
    a11, a103 = [], []
    for job, wl, q in A11:
        part = f"-q{q.replace(':', '-')}" if q else ""
        e = {"workload": wl, "arm": "DLI-best", "job": f"{job}.{host}",
             "path": f"$TOPK/a11/a11-{wl}-DLI-best{part}-topk-{job}.{host}/run", "cpu": None, "admission": "PENDING"}
        a11.append({**e, "queries": q} if q else e)
    for job, s, q in A10_3:
        a103.append({"arm": "DLI-best", "S": s, "job": f"{job}.{host}",
                     "path": f"$TOPK/a10_3/a10-3-DLI-best-S{s}-q{q.replace(':', '-')}-topk-{job}.{host}/run",
                     "cpu": None, "completion": "PENDING", "admission": "PENDING", "queries": q})
    return a11, a103


def admit(e, topk):
    """Fill in one finished run's entry, or raise."""
    d = Path(e["path"].replace("$TOPK", str(topk))).parent
    if (d / "FAILED.json").exists() or not (d / "COMPLETE.json").exists():
        raise ValueError(f"{d.name}: not complete")
    done = json.loads((d / "COMPLETE.json").read_text())
    if done["commit"] != COMMIT or done["job"] != e["job"]:
        raise ValueError(f"{d.name}: COMPLETE.json has commit {done['commit']}, job {done['job']}")
    if json.loads((d / "gates.json").read_text()).get("pass") is not True:
        raise ValueError(f"{d.name}: gates.json not passed")
    if not (d / "setting-check.txt").read_text().startswith(SETTING):
        raise ValueError(f"{d.name}: setting-check.txt does not confirm the setting")
    models = [x.split(":", 1)[1].strip() for x in (d / "hardware.txt").read_text().splitlines()
              if x.startswith("Model name")]
    if len(models) != e.get("S", 1) or len(set(models)) != 1:
        raise ValueError(f"{d.name}: hardware.txt lists {models}")
    out = {**e, "cpu": models[0], "admission": "A10.3 gates passed" if "S" in e else "A11 gates passed"}
    if "S" in e:
        out["completion"] = "complete"
    return out


def build(topk=None, study="all"):
    new11, new103 = planned()
    out = {}
    for key, base, name, new in (("a11", "a11_inputs.json", "a11_inputs_topk.json", new11),
                                 ("a10_3", "a10_3_inputs.json", "a10_3_inputs_topk.json", new103)):
        if study not in (key, "all"):
            continue
        if topk is not None:
            new = [admit(e, topk) for e in new]
        spec = json.loads((HERE / base).read_text())
        spec["topk_rerun"] = ("PREREGISTRATION.md A17: DLI-best replaced by the materialize_topk=true runs of commit "
                              f"{COMMIT[:9]}; every other entry unchanged from {base}")
        if topk is None:
            spec["status"] = "PENDING: written before any rerun data; not analysable until finalized"
        spec["runs"] = [r for r in spec["runs"] if r["arm"] != "DLI-best"] + new
        out[name] = spec
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("plan", "finalize", "resolve"))
    p.add_argument("--topk")
    p.add_argument("--study", choices=("a11", "a10_3", "all"), default="all")
    p.add_argument("--in", dest="src")
    p.add_argument("--out")
    p.add_argument("--out-dir")
    a = p.parse_args()
    if a.mode == "resolve":
        text = Path(a.src).read_text()
        if "PENDING" in text:
            raise SystemExit("the input list is not finalized")
        Path(a.out).write_text(text.replace("$TOPK", a.topk.rstrip("/")))
        return
    if a.mode == "finalize" and not a.topk:
        raise SystemExit("finalize needs --topk")
    for name, spec in build(a.topk.rstrip("/") if a.mode == "finalize" else None, a.study).items():
        (Path(a.out_dir) / name).write_text(json.dumps(spec, indent=1) + "\n")
        print(name, len(spec["runs"]), "runs", "PENDING" if a.mode == "plan" else "finalized")


if __name__ == "__main__":
    main()
