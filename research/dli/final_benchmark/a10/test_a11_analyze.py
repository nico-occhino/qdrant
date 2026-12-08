"""Tests for a11_analyze.py on synthetic runs.    python3 -I test_a11_analyze.py"""
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import a11_analyze as Z  # noqa: E402

BUDGETS = [100, 200, 400, 800]
NQ = 6


def write(root, name, arm, queries, lat_scale, batches=3):
    run = root / name / "run"
    for b in range(batches):
        d = run / f"batch_{b:02d}"
        d.mkdir(parents=True)
        rows, timed = [], []
        for q in queries:
            for i, budget in enumerate(BUDGETS):
                hits = [15, 24, 28, 30][i]
                rows.append({"set": "test", "query": q, "policy": Z.POLICY[arm], "budget": budget, "recall30_g1": hits,
                             "scored_total": budget, "elapsed_ns": 1})
                timed.append({"set": "test", "query": q, "policy": Z.POLICY[arm], "budget": budget,
                              "elapsed_ns": lat_scale * (i + 1) * (1 + q), "recall30_g1": hits})
        rows.append({"set": "test", "query": 0, "policy": "other", "budget": 1, "recall30_g1": 0, "scored_total": 0,
                     "elapsed_ns": 0})
        (d / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        (d / "timed_rows.jsonl").write_text("\n".join(json.dumps(r) for r in timed) + "\n")
    return str(run).replace(str(root), "$ROOT")


def entry(path, arm, queries=None):
    e = {"workload": "W2", "arm": arm, "path": path, "admission": "A11 gates passed", "cpu": "test"}
    if queries:
        e["queries"] = queries
    return e


def test_split_equals_whole():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        whole = [entry(write(root, "cli", "CLI", range(NQ), 2), "CLI"),
                 entry(write(root, "dli", "DLI-best", range(NQ), 1), "DLI-best")]
        split = [entry(write(root, "cli-a", "CLI", range(0, 2), 2), "CLI", "0:2"),
                 entry(write(root, "cli-b", "CLI", range(2, NQ), 2), "CLI", "2:6"), whole[1]]
        a = Z.analyze({"runs": whole}, str(root), resamples=200, log=lambda *_, **__: None)
        b = Z.analyze({"runs": split}, str(root), resamples=200, log=lambda *_, **__: None)
        ra, rb = a["comparisons"][0], b["comparisons"][0]
        assert (ra["X"], ra["Y"]) == ("CLI", "DLI-best")
        # Knob: first budget with mean recall >= 0.90 is 400 (28/30); latency median at index 2 scales by 2.
        assert abs(ra["R"] - 2.0) < 1e-12, ra["R"]
        assert ra["R"] == rb["R"] and ra["ci95"] == rb["ci95"]
        assert ra["batches"] == [1, 2] and len(b["arms"]["W2/CLI"]["parts"]) == 2


def test_overlap_and_gap_rejected():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        dli = entry(write(root, "dli", "DLI-best", range(NQ), 1), "DLI-best")
        for name, rngs in (("overlap", [range(0, 3), range(2, NQ)]), ("gap", [range(0, 2), range(3, NQ)])):
            runs = [entry(write(root, f"{name}{i}", "CLI", r, 2), "CLI", f"{r.start}:{r.stop}") for i, r in enumerate(rngs)]
            try:
                Z.analyze({"runs": runs + [dli]}, str(root), resamples=10, log=lambda *_, **__: None)
            except AssertionError:
                continue
            raise SystemExit(f"{name} not rejected")


if __name__ == "__main__":
    test_split_equals_whole()
    test_overlap_and_gap_rejected()
    print("ok 2")


def test_load_batch_range_parts():
    """2026-12-08: a run cut short (batches 0..1, plus a half-written batch 2) and its resumed part (batch 2) merge per
    batch; the half-written batch of the first part is not read."""
    import json as _json
    import tempfile as _tf
    from pathlib import Path as _P
    import a11_analyze as L
    pol = L.POLICY["DLI-best"]
    with _tf.TemporaryDirectory() as root:
        def write(name, batches, n_queries, mark):
            for t in batches:
                d = _P(root) / name / f"batch_{t:02d}"
                d.mkdir(parents=True)
                with open(d / "rows.jsonl", "w") as f:
                    for q in range(n_queries):
                        f.write(_json.dumps({"set": L.PANEL, "policy": pol, "query": q, "budget": 10,
                                             "recall30_g1": 30, "scored_total": mark, "elapsed_ns": 1}) + "\n")
        write("cut", [0, 1, 2], 2, 111)          # batch 2 half-written (would conflict)
        write("resumed", [2], 2, 222)
        parts = [(str(_P(root) / "cut"), (0, 2)), (str(_P(root) / "resumed"), (2, 21))]
        out = L.load(parts, "rows.jsonl", pol)
        assert sorted(out) == [0, 1, 2]
        assert out[1]["work"][0, 0] == 111 and out[2]["work"][0, 0] == 222
