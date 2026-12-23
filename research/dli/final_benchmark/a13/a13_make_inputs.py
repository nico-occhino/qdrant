"""The A13 input list, built from the acceptance records only (no rows are read).

    a13_make_inputs.py --decision "author's words, date" --out a13_inputs.json

One entry per accepted window, from ../derived/a13_accept_<arm>.json. $ROOT is A13_OUT_ROOT on brno2, for `runs` and `a13_16`
alike (A13 E-19). The four windows kept on budejovice1 are reached through links of the same name in $ROOT/runs (E-24).
Refuses unless every frozen gate of every window passes, the windows of each arm tile batches 0..20, and what fails is
only what a dated rule covers: `known_answer` for E1 and DLI-best (A13.16), and, for the arms named in PROVENANCE, checks
the author has decided on (--decision)."""
import argparse
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = ("DLI-best", "E1", "HNSW", "IVF5", "CLI", "C-CLI")
A13_16 = ("E1", "DLI-best")
# The records of E1 and DLI-best predate the `binary` field; one binary in all eight windows (binary.sha256, read 2026-12-23).
BINARY_A13_15 = "1d350e12889f9f3649b2f47953ff3583b40f341fcda76c609d38e8fffcb54090"
PROVENANCE = {"HNSW": {"same binary in every window"},
              "C-CLI": {"same binary in every window", "same settings in every window"}}
STORED = {"CLI": "a13-storedsample-CLI-26670331.pbs-m1.metacentrum.cz",
          "C-CLI": "a13-storedsample-C-CLI-26670332.pbs-m1.metacentrum.cz"}   # gate 3 from the saved state (E-23)


def arm_entries(arm, acc):
    assert acc["arm"] == arm
    span = [tuple(map(int, re.search(r"-w(\d+)-(\d+)-\d+\.", w["window"]).groups())) for w in acc["windows"]]
    if [t for lo, hi in span for t in range(lo, hi)] != list(range(21)):
        raise ValueError(f"{arm}: windows {span} do not tile batches 0..20")
    if not acc["arm_checks"]["oracle read-back (section 6 gate 3)"] and arm not in STORED:
        raise ValueError(f"{arm}: stored-vector read-back not passed")
    out = []
    for w, (lo, hi) in zip(acc["windows"], span):
        bad_gates = {k for k, v in w["gates"].items() if v is False} - {"pass"}
        if bad_gates - ({"known_answer"} if arm in A13_16 else set()):
            raise ValueError(f"{w['window']}: frozen gates failed: {sorted(bad_gates)}")
        bad = {k for k, v in w["checks"].items() if not v}
        if bad - PROVENANCE.get(arm, set()):
            raise ValueError(f"{w['window']}: checks failed without a decision: {sorted(bad)}")
        e = {"arm": arm, "path": f"$ROOT/runs/{w['window']}/run", "batches": f"{lo}:{hi}", "job": re.search(r"-(\d+\.pbs-m1\.metacentrum\.cz)$", w["window"])[1],
             "cpu": w["cpu"], "binary_sha256": w["binary"] if arm not in A13_16 else BINARY_A13_15, "sha256sums_sha256": w["sha256sums_sha256"],
             "admission": "A13 gates passed"}
        notes = (["known-answer gate: A13.16"] if "known_answer" in bad_gates else []) + sorted(bad)
        if w.get("killed_in_state_save_reviewed_and_accepted"):
            notes.append("killed in the final state save; blind review and author's acceptance, E-14")
        if notes:
            e["disclose"] = notes
        out.append(e)
    return out


def make(accept, a13_16, decision):
    runs = [e for arm in ARMS for e in arm_entries(arm, accept[arm])]
    return {"a13": "PREREGISTRATION.md A13 (families A13.5, A13.10; A13.15; A13.16)", "root": "$ROOT = A13_OUT_ROOT on brno2",
            "log": "each window's run.log is beside its run/ directory", "acceptance_decision": decision,
            "plan": "plans/W1-100M/plan.json, sha256 f4b8d08c...", "runs": runs, "a13_16": a13_16,
            "stored_sample": {k: f"$ROOT/runs/{v}" for k, v in STORED.items()}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--decision", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    files = {arm: HERE.parent / "derived" / f"a13_accept_{arm}.json" for arm in ARMS}
    out = make({k: json.loads(f.read_text()) for k, f in files.items()},
               json.loads((HERE / "a13_16_inputs_pending.json").read_text())["a13_16"], a.decision)
    out["acceptance_records"] = {k: hashlib.sha256(f.read_bytes()).hexdigest() for k, f in files.items()}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(len(out["runs"]), "windows,", len(files), "arms")


if __name__ == "__main__":
    main()
