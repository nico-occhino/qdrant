"""Tests for a9_analyze.py.

1. The shared synthetic fixture (shared_fixture/, copied unchanged from postgresql-learned-indexes 5412641; every file
   pinned in FILES_SHA256.json): each case is run through `a9_analyze.compare` with the full 10,000 resamples and
   checked against the hand-written expected.json (R, decision, label, attainment share).
2. The schedule: the primary families have exactly the A9.6d sizes (14 / 56 / 70) and the f16q sensitivity mirrors
   A9-A and A9-B on llama only.
3. The A7.5 restriction: the paired arm is cut to the killed arm's batches.

    python3 -I test_a9_analyze.py
"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import a9_analyze as Z  # noqa: E402

FIX = HERE / "shared_fixture"
STATUS = {"pass": "pass", "failed": "failed", "missing": "missing", "partial": "a75"}


def fixture_arm(side):
    name = {"S-LMI/4": "S-LMI4"}.get(side["name"], side["name"])
    status = STATUS[side["gate"]]
    if status in ("failed", "missing"):
        return Z.Arm(name, status)
    paths = [FIX / f["path"] for f in side["files"]]
    if side["work_field"] == "scored":
        return Z.Arm(name, status, "cli", str(paths[0].parent), side["batches"], policy=None)
    return Z.Arm(name, status, "native", str(paths[0].parent.parent), side["batches"], policy=None)


def check_pins():
    pins = json.loads((FIX / "FILES_SHA256.json").read_text())
    bad = [p for p, h in pins.items() if hashlib.sha256((FIX / p).read_bytes()).hexdigest() != h]
    assert not bad, bad


def test_fixture():
    check_pins()
    m = json.loads((FIX / "manifest.json").read_text())
    exp = json.loads((FIX / "expected.json").read_text())
    assert m["family_sizes"] == Z.FAMILY_SIZE
    seen = set()
    for c in m["comparisons"]:
        x, y = fixture_arm(c["left"]), fixture_arm(c["right"])
        unindexed = (c["dataset"], c["workload"]) in Z.UNINDEXED and y.name in Z.STATIC
        r = Z.compare(x, y, c["workload"], c["family"], "work", unindexed=unindexed)
        label = r.get("label") or ("sensitivity (A9.6c)" if c["gold_variant"] == "f16_query" else
                                   (r["labels"][0] if r["labels"] else "primary"))
        e = exp[c["case_id"]]
        got = {"R": r["R"], "work_decision": r["decision"], "label": label, "attained_share": r["attained_share"]}
        for k in ("work_decision", "label"):
            assert got[k] == e[k], (c["case_id"], k, got[k], e[k])
        for k in ("R", "attained_share"):
            if e[k] is None:
                assert got[k] is None, (c["case_id"], k, got[k])
            else:
                assert abs(got[k] - e[k]) <= 1e-12, (c["case_id"], k, got[k], e[k])
        if e["R"] is not None:  # constant draws: both interval endpoints equal the planted R
            assert all(abs(v - e["R"]) <= 1e-12 for v in r["ci95"] + r["ci_bonferroni"]), (c["case_id"], r["ci95"])
            assert r["bonferroni_level"] == 1 - 0.05 / Z.FAMILY_SIZE[c["family"]]
            assert r["resamples_not_reached"] == 0
        if c["case_id"] == "a75":
            assert r["batches"] == list(range(1, 20)), r["batches"]
        if c["case_id"] == "upper_bound":
            assert r["upper_bound_batches"]["A"] == list(range(1, 21)) and not r["upper_bound_batches"]["B"]
        if c["case_id"] in ("unindexed", "a75") and c["left"]["work_field"] == "scored_total":
            lat = Z.compare(x, y, c["workload"], c["family"], "latency", unindexed=unindexed)
            assert lat["decision"] == got["work_decision"], (c["case_id"], lat["decision"])
        seen.add(c["case_id"])
    assert seen == set(exp), set(exp) ^ seen


def test_schedule():
    s = Z.schedule()
    prim = Counter(r[3] for r in s if r[0] == "primary")
    assert prim == {"A9-A": 14, "A9-B": 56, "A9-C": 70}, prim
    f16 = [r for r in s if r[0] == "f16q"]
    assert {r[1] for r in f16} == {"llama-128-ip"} and Counter(r[3] for r in f16) == {"A9-A": 2, "A9-B": 8}
    assert not [r for r in s if r[3] == "A9-C" and r[1] not in Z.COSINE]
    assert len(set(s)) == len(s)


def test_a75_restriction():
    """A killed arm with batches 0-19 against a complete arm: R uses batches 1-19 only, with no decision."""
    m = json.loads((FIX / "manifest.json").read_text())
    c = next(c for c in m["comparisons"] if c["case_id"] == "a75")
    x, y = fixture_arm(c["left"]), fixture_arm(c["right"])
    assert sorted(x.work()) == list(range(21)) and sorted(y.work()) == list(range(20))
    r = Z.compare(x, y, "W1", "A9-B")
    assert r["decision"] is None and r["labels"] == [Z.A75] and r["attained_both"] == 19


def test_merge():
    """Per-dataset parts merge into the full schedule once, in order; an incomplete or mixed set is refused."""
    head = {"analyzer": "a9_analyze.py", "analyzer_sha256": "a", "estimator_sha256": "e", "inputs_sha256": "i",
            "plain_tail_sha256": "p", "numpy": "n", "resamples": 1, "seed": 1, "family_sizes": Z.FAMILY_SIZE}
    parts = []
    for ds in reversed(Z.DATASETS):
        comps = [{"variant": v, "dataset": d, "workload": w, "family": f, "X": x, "Y": y, "metric": m, "R": None,
                  "decision": "supported" if f == "A9-A" else None}
                 for v, d, w, f, x, y, m in Z.schedule([ds])]
        parts.append({**head, "dataset": ds, "comparisons": comps})
    res = Z.merge(parts)
    keys = [(c["variant"], c["dataset"], c["workload"], c["family"], c["X"], c["Y"], c["metric"])
            for c in res["comparisons"]]
    assert keys == Z.schedule() and res["summary_A9_A"]["primary"]["supported"] == 14
    for bad in (parts[1:], [parts[0], {**parts[1], "inputs_sha256": "x"}] + parts[2:]):
        try:
            Z.merge(bad)
        except AssertionError:
            continue
        raise AssertionError("merge accepted a bad part set")


if __name__ == "__main__":
    for f in (test_schedule, test_merge, test_a75_restriction, test_fixture):
        f()
        print("ok", f.__name__)
    print("numpy", np.__version__)
