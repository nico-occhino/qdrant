"""Tests for a13_windows.py.    python3 -I test_a13_windows.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a13_windows as W  # noqa: E402

LIVE = {t: 10_000_000 + 4_500_000 * t for t in range(21)}


def pilot(ingest0=800.0, per_live=2e-5, eval0=1000.0, rebuild=None):
    rows, el = [], 0.0
    for t in range(6):
        ing = ingest0 if t == 0 else per_live * LIVE[t]
        if rebuild and t % 5 == 0:
            ing = rebuild * LIVE[t]
        el += ing + (eval0 if t == 1 else 0.0)  # batch 0's evaluation runs before batch 1 is logged
        rows.append({"batch": t, "live": LIVE[t], "ingest_seconds": ing, "elapsed_seconds": el})
    return rows


def test_projection_and_windows():
    sec = W.project(pilot(), LIVE, "HNSW", timed_factor=1.0, safety=1.0)
    assert abs(sec[3] - 2e-5 * LIVE[3]) < 1e-6, sec[3]                  # a plain batch: the fitted line
    assert abs(sec[10] - (2e-5 * LIVE[10] + 1000.0 / LIVE[0] * LIVE[10] * 2)) < 1e-6   # evaluated: test + timed
    win, bad = W.windows(sec, 20)
    assert not bad and win[0]["window"].startswith("0:") and win[-1]["window"].endswith(":21")
    bounds = [tuple(map(int, w["window"].split(":"))) for w in win]
    assert all(a[1] == b[0] for a, b in zip(bounds, bounds[1:]))       # contiguous, covering 0..21
    assert all(w["projected_hours"] <= 20 for w in win)
    win1, _ = W.windows(sec, 1)
    assert len(win1) > len(win)                                          # a smaller target gives more windows


def test_ivf5_rebuilds_and_infeasible():
    sec = W.project(pilot(rebuild=1e-3), LIVE, "IVF5", safety=1.0)
    assert sec[10] > 5 * sec[9], "rebuild batches project from the rebuild line"
    _, bad = W.windows(sec, 0.5)
    assert 10 in bad and 20 in bad


def test_cli_fields_and_chain():
    rows = [{"batch": t, "live": LIVE[t], "writes_seconds": 100.0 * (t + 1), "maintenance_seconds": 10.0,
             **({"eval_seconds": 500.0} if t == 0 else {})} for t in range(6)]
    sec = W.project(rows, LIVE, "CLI", safety=1.0)
    assert abs(sec[0] - (110.0 + 500.0 * 2)) < 1e-6
    script = W.chain({"arm": "CLI", "windows": [{"window": "0:6"}, {"window": "6:21"}]}, "CLI", "/in", "/pbs", after="123")
    assert "prev=123" in script and script.count("qsub") == 2 and "WINDOW=6:21" in script and "afterok:$prev" in script
    assert "walltime=24:00:00" in script
    assert "walltime=60:00:00" in W.chain({"arm": "IVF5", "windows": [{"window": "0:21"}]}, "IVF5", "/in", "/pbs")


if __name__ == "__main__":
    tests = [test_projection_and_windows, test_ivf5_rebuilds_and_infeasible, test_cli_fields_and_chain]
    for f in tests:
        f()
    print(f"ok {len(tests)}")
