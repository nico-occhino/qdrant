"""Tests for a10_3_analyze.py on synthetic runs.    python3 -I test_a10_3_analyze.py"""
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import a10_3_analyze as Z  # noqa: E402

NQ = 6
KNOBS = [100, 200, 400, 800]


def write(root, name, arm, scale, queries=range(NQ), batches=3):
    run = Path(root) / name
    for b in range(batches):
        d = run / f"batch_{b:02d}"
        d.mkdir(parents=True)
        rows, timed = [], []
        for q in queries:
            for i, k in enumerate(KNOBS):
                g1 = [15, 24, 28, 30][i]
                rows.append({"set": "test", "query": q, "policy": Z.POLICY[arm], "budget": k, "recall30_g1": g1,
                             "scored_total": k * scale, "elapsed_ns": 1})
                timed.append({"set": "test", "query": q, "policy": Z.POLICY[arm], "budget": k, "recall30_g1": g1,
                              "elapsed_ns": scale * (i + 1) * (q + 1)})
        (d / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        (d / "timed_rows.jsonl").write_text("\n".join(json.dumps(r) for r in timed) + "\n")
    return str(run).replace(str(root), "$ROOT")


def entry(path, arm, s, queries=None):
    e = {"arm": arm, "S": s, "path": path, "admission": "A10.3 gates passed", "cpu": "test"}
    if queries:
        e["queries"] = queries
    return e


def test_family_d():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        runs = []
        for arm, base in (("DLI-best", 4), ("HNSW", 1)):
            for s, f in ((1, 1), (2, 2), (4, 3)):
                runs.append(entry(write(root, f"{arm}-{s}", arm, base * f), arm, s))
        # DLI-best S=4 split in two query parts must give the same result as one job.
        runs_split = [r for r in runs if not (r["arm"] == "DLI-best" and r["S"] == 4)]
        runs_split += [entry(write(root, "d4a", "DLI-best", 12, range(0, 3)), "DLI-best", 4, "0:3"),
                       entry(write(root, "d4b", "DLI-best", 12, range(3, NQ)), "DLI-best", 4, "3:6")]
        quiet = lambda *_, **__: None
        out = Z.analyze({"runs": runs}, str(root), resamples=200, log=quiet)
        out2 = Z.analyze({"runs": runs_split}, str(root), resamples=200, log=quiet)
        comps = out["comparisons"]
        assert len(comps) == 18
        by = {(c["X"], c["Y"], c["metric"]): c for c in comps}
        assert sum(c["decision"] == "not run" for c in comps) == 6       # S = 8 not run
        r = by[("DLI-best S=2", "DLI-best S=1", "work")]
        assert abs(r["R"] - 2.0) < 1e-12 and r["decision"] == "worse", r
        r = by[("DLI-best S=4", "HNSW S=4", "latency")]
        assert abs(r["R"] - 4.0) < 1e-12, r
        for a, b in zip(comps, out2["comparisons"]):
            assert a.get("R") == b.get("R") and a.get("ci95") == b.get("ci95"), (a["X"], a["Y"])


if __name__ == "__main__":
    test_family_d()
    print("ok 1")
