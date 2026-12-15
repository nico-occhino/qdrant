"""Tests for a13_analyze.py on synthetic window parts.    python3 -I test_a13_analyze.py"""
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import a13_analyze as Z  # noqa: E402

BUDGETS = [1, 2, 4, 8]
HITS = [21, 25, 28, 30]      # mean recall 0.70, 0.833, 0.933, 1.0: 0.90 bracketed between budgets 2 and 4
NQ = 6


def plan(n=21):
    return {"batches": [{"index": t, "live_count": 100 + t, "live_sha256": f"sha{t}",
                         "sets": {"test": {"n": NQ}, "val": {"n": NQ}} if t in Z.EVALUATED else {}}
                        for t in range(n)]}


def write(root, name, arm, scale, lo=0, hi=21, sets=("test",), hits=HITS, evaluated=Z.EVALUATED, exact=True):
    """A window run directory: batches lo..hi-1 logged, evaluated batches with work and timed rows."""
    d = Path(root) / name
    d.mkdir(parents=True)
    with open(d / "batches.jsonl", "w") as f:
        for t in range(lo, hi):
            f.write(json.dumps({"batch": t, "live": 100 + t, "live_sha256": f"sha{t}"}) + "\n")
    pol = Z.POLICY[arm]
    for t in [t for t in evaluated if lo <= t < hi]:
        b = d / f"batch_{t:02d}"
        b.mkdir()
        with open(b / "rows.jsonl", "w") as w, open(b / "timed_rows.jsonl", "w") as tm:
            for s in sets:
                for q in range(NQ):
                    for k, h in zip(BUDGETS, hits):
                        w.write(json.dumps({"set": s, "query": q, "policy": pol, "budget": k, "recall30_g1": h,
                                            "scored_total": scale * k * (1 + q % 2)}) + "\n")
                        tm.write(json.dumps({"set": s, "query": q, "policy": pol, "budget": k, "recall30_g1": h,
                                             "elapsed_ns": scale * k * 1000 * (1 + q % 2)}) + "\n")
                    if arm in Z.EXACT_POLICY and exact:
                        w.write(json.dumps({"set": s, "query": q, "policy": Z.EXACT_POLICY[arm], "budget": 0,
                                            "recall30_g1": 30, "scored_total": 10 ** 6}) + "\n")
    return d


def parts(root, arm, scale, split=6):
    out = []
    for lo, hi in ((0, split), (split, 21)):
        d = write(root, f"{arm}-{lo}", arm, scale, lo, hi)
        out.append({"arm": arm, "path": str(d).replace(str(root), "$ROOT"), "batches": f"{lo}:{hi}",
                    "cpu": "AMD EPYC 7543 32-Core Processor", "admission": Z.ADMISSION})
    return out


def quiet(*_, **__):
    pass


def test_review_window():
    """The blind review passes on a killed-but-finished window, fails on each planted fault, and prints no value."""
    import a13_review_window as V

    def job(root, name, label, lo, hi, complete):
        d = Path(root) / name
        write(d, "run", "CLI", 1, lo, hi)
        files = {"run.log": f"RESUME_OK after_batch={lo - 1} live=1\ntest result: ok. 1 passed; 0 failed; 0 ignored\n"
                            "\tExit status: 0\n", "job.log": "START x commit=abc\n", "unit-tests.log": "test result: ok. 2 passed",
                 "binary.sha256": "aa  bin\n", "run-env.txt": f"A=1\nDLI_P3_BATCH_WINDOW={lo}:{hi}\n", "plan-check.txt": "ok\n",
                 "hardware.txt": "Model name:   AMD EPYC 7543\n", "save-state.time": ""}
        if complete:
            files["COMPLETE.json"] = json.dumps({"label": label})
        for f, text in files.items():
            (d / f).write_text(text)
        return d

    def result(fault=None):
        with tempfile.TemporaryDirectory() as t:
            prev = job(t, "prev", "window-CLI-w11-16", 11, 16, True)
            d = job(t, "last", None, 16, 21, False)
            if fault:
                fault(d, prev)
            return V.review(d, "CLI", "16:21", prev, plan())
    out = result()
    assert out["pass"], [k for k, v in out["checks"].items() if not v]
    assert all(isinstance(v, bool) for v in out["checks"].values()) and out["rows"]["run/batch_20/rows.jsonl"] == NQ * 4
    rows = "run/batch_20/rows.jsonl"
    cut = lambda d, _: (d / rows).write_text((d / rows).read_text() + '{"set": "val", "bro')
    sub = lambda f, a, b: lambda d, _: (d / f).write_text((d / f).read_text().replace(a, b))
    for name, fault in {"panic": sub("run.log", "test result: ok. 1", "test result: FAILED. 0"),
                        "exit": sub("run.log", "Exit status: 0", "Exit status: 101"), "env": sub("run-env.txt", "A=1", "A=2"),
                        "binary": sub("binary.sha256", "aa", "bb"), "cpu": sub("hardware.txt", "7543", "7351"),
                        "reopen": sub("run.log", "after_batch=15", "after_batch=14"),
                        "ledger": sub("run/batches.jsonl", "sha20", "shaXX")}.items():
        assert not result(fault)["pass"], name
    for fault in (cut,):
        try:
            assert not result(fault)["pass"]
        except ValueError:
            pass                                         # the frozen loader refuses a half-written row outright


def test_w090_only_timing_gate():
    """E-9: CLI and C-CLI may time only the W@0.90 grid point (budget 4 here); every other arm must time every knob."""
    def run(arm, keep, change=None, hits=HITS):
        with tempfile.TemporaryDirectory() as t:
            d = write(t, "w", arm, 1, 16, 21, hits=hits)
            (Path(t) / "run.log").write_text("RESUME_OK after_batch=15 live=115\n")
            f = d / "batch_20" / "timed_rows.jsonl"
            rows = [r for r in map(json.loads, open(f)) if r["budget"] in keep]
            if change:
                rows[0].update(change)
            f.write_text("".join(json.dumps(r) + "\n" for r in rows))
            return Z.gates({"arm": arm, "path": str(d), "batches": "16:21", "log": str(Path(t) / "run.log")}, plan())
    for arm in ("CLI", "C-CLI"):
        assert run(arm, [4])["pass"] and run(arm, BUDGETS)["pass"]
        for keep in ([2], [8], [4, 8], [1, 2, 4]):
            g = run(arm, keep)
            assert not g["pass"] and not g["timed_matches_work"], (arm, keep)
        assert not run(arm, [4], {"recall30_g1": 27})["timed_matches_work"]
        assert not run(arm, [])["completeness"]                                  # 0.90 is reached but nothing was timed
        g = run(arm, [], hits=[21, 22, 23, 26])                                  # no knob reaches 0.90: nothing to time
        assert g["completeness"] and g["timed_matches_work"] and not g["known_answer"]
    for arm in ("E1", "DLI-best", "IVF5"):
        assert run(arm, BUDGETS)["pass"] and not run(arm, [4])["timed_matches_work"]


def test_families():
    scales = {"E1": 2, "DLI-best": 1, "HNSW": 2, "IVF5": 1, "CLI": 4, "C-CLI": 2}
    with tempfile.TemporaryDirectory() as t:
        runs = [e for arm, s in scales.items() for e in parts(t, arm, s)]
        out = Z.families({"runs": runs}, t, resamples=200, log=quiet)
    by = {(c["X"], c["Y"], c["metric"]): c for c in out["comparisons"]}
    assert len(out["comparisons"]) == 15, len(out["comparisons"])
    a = by[("DLI-best", "E1", "work")]
    assert a["family"] == "A-100M" and abs(a["R"] - 0.5) < 1e-12 and a["decision"] == "supported", a
    assert a["batches"] == [5, 10, 15, 20], a["batches"]             # batch 0 is descriptive (A13.2)
    assert by[("DLI-best", "HNSW", "latency")]["decision"] == "better"
    assert by[("DLI-best", "IVF5", "work")]["decision"] == "equivalent"
    c = by[("CLI", "E1", "work")]
    assert c["family"] == "CLI-100M" and abs(c["R"] - 2.0) < 1e-12 and c["decision"] == "worse", c
    assert by[("C-CLI", "CLI", "work")]["decision"] == "exploratory"
    assert by[("CLI", "HNSW", "latency")]["decision"] == "descriptive"
    assert out["arms"]["CLI"]["ranges"] == ["0:6", "6:21"]


def test_missing_arm_and_gap():
    with tempfile.TemporaryDirectory() as t:
        runs = parts(t, "DLI-best", 1) + parts(t, "E1", 2)
        out = Z.families({"runs": runs}, t, resamples=50, log=quiet)
        assert sum(c["decision"] == "not run" for c in out["comparisons"]) == 14
        gap = [e for e in runs if not (e["arm"] == "E1" and e["batches"] == "0:6")]
        try:
            Z.families({"runs": gap}, t, resamples=50, log=quiet)
        except AssertionError:
            pass
        else:
            raise AssertionError("a part list not starting at batch 0 must be refused")


def test_gates():
    p = plan()
    with tempfile.TemporaryDirectory() as t:
        d = write(t, "ok", "HNSW", 1, 6, 21)
        (Path(t) / "job.log").write_text("START\nRESUME_OK after_batch=5 live=105\n")
        part = {"arm": "HNSW", "path": str(d), "batches": "6:21", "log": str(Path(t) / "job.log")}
        g = Z.gates(part, p)
        assert g["pass"] and g["evaluated"] == [10, 15, 20], g
        assert not Z.gates({**part, "log": None}, p)["reopen"]
        assert not Z.gates({**part, "batches": "6:20"}, p)["ledger"]
        bad = plan()
        bad["batches"][7]["live_sha256"] = "other"
        assert not Z.gates(part, bad)["ledger"]
        d = write(t, "noexact", "HNSW", 1, 0, 6, exact=False)
        g = Z.gates({"arm": "HNSW", "path": str(d), "batches": "0:6"}, p)
        assert not g["known_answer"] and "reopen" not in g, g
        d = write(t, "low", "DLI-best", 1, 0, 6, hits=[21, 25, 28, 29])
        g = Z.gates({"arm": "DLI-best", "path": str(d), "batches": "0:6"}, p)
        assert not g["known_answer"] and g["completeness"], g
        d = write(t, "short", "E1", 1, 0, 6, evaluated=(0,))
        g = Z.gates({"arm": "E1", "path": str(d), "batches": "0:6"}, p)
        assert not g["completeness"] and g["missing_batches"] == [5], g


def test_monotone_and_widening():
    p = plan()
    with tempfile.TemporaryDirectory() as t:
        for arm in ("IVF5", "E1"):
            d = write(t, arm, arm, 1, 0, 6)
            f = d / "batch_05" / "rows.jsonl"
            rows = [json.loads(x) for x in open(f)]
            for r in rows:       # IVF widening restart: work(1) = s(1) + work(2); a drop below K = 30 per query
                if r["budget"] == 1:
                    r["scored_total"] = r["scored_total"] + 2 * (1 + r["query"] % 2) + 5
            f.write_text("".join(json.dumps(r) + "\n" for r in rows))
            g = Z.gates({"arm": arm, "path": str(d), "batches": "0:6"}, p)
            if arm == "IVF5":
                assert g["monotone_work"] and g["widening_restart_points"], g
            else:
                assert not g["monotone_work"] and g["non_monotone_points"], g


def test_pilot():
    with tempfile.TemporaryDirectory() as t:
        runs = [{"arm": "DLI-best", "path": str(write(t, "a", "DLI-best", 1, 0, 6, sets=("val",)))},
                {"arm": "HNSW", "path": str(write(t, "b", "HNSW", 1, 0, 6, sets=("val",), hits=[20, 22, 24, 26]))},
                {"arm": "IVF5", "path": str(write(t, "c", "IVF5", 1, 0, 6, sets=("val",), hits=[27, 28, 29, 30]))},
                {"arm": "CLI", "path": str(write(t, "d", "CLI", 1, 0, 6, sets=("val",), evaluated=(0,)))}]
        out = Z.pilot(runs)
    assert out["DLI-best"]["verdict"] == "brackets"
    assert out["DLI-best"]["batches"]["5"]["bracket_knobs"] == [2, 4]
    assert out["HNSW"]["verdict"] == "extend the grid above (A13.4)"
    assert out["IVF5"]["verdict"].startswith("brackets (upper bound")
    assert out["CLI"]["verdict"] == "missing batches"


if __name__ == "__main__":
    tests = [test_families, test_missing_arm_and_gap, test_gates, test_monotone_and_widening, test_pilot,
             test_w090_only_timing_gate, test_review_window]
    for f in tests:
        f()
    print(f"ok {len(tests)}")
