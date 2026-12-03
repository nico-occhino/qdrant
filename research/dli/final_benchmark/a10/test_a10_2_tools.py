"""Tests for a10_2_tools.py.    python3 -I test_a10_2_tools.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a10_2_tools as T  # noqa: E402


def test_knob():
    rows = []
    for q in range(4):
        rows += [{"policy": "p", "set": "test", "budget": 100, "query": q, "recall30_g1": 24},
                 {"policy": "p", "set": "test", "budget": 200, "query": q, "recall30_g1": 27 if q < 3 else 26},
                 {"policy": "p", "set": "test", "budget": 300, "query": q, "recall30_g1": 30},
                 {"policy": "other", "set": "test", "budget": 50, "query": q, "recall30_g1": 30}]
    k = T.knob(rows, "p", "test")
    assert k["knob"] == 300, k  # 200 averages (27*3 + 26) / 4 / 30 = 0.8917 < 0.90
    rows.append({"policy": "p", "set": "test", "budget": 200, "query": 4, "recall30_g1": 30})
    assert T.knob(rows, "p", "test")["knob"] == 200  # now (81 + 26 + 30) / 5 / 30 = 0.913
    try:
        T.knob([r for r in rows if r["budget"] == 100], "p", "test")
        raise AssertionError("no knob must fail")
    except SystemExit:
        pass


def test_compare_and_summary():
    timed = [{"policy": "p", "set": "test", "query": q, "budget": 7, "recall30_g1": 20 + q} for q in range(3)]
    mem = [{"pass": p, "set": "test", "query": q, "budget": 7, "recall30_g1": 20 + q, "elapsed_ns": 1e6 * (p + q)}
           for p in (1, 2, 3) for q in range(3)]
    assert T.compare(timed, mem, "p", 7)["pass"]
    bad = [dict(r) for r in mem]
    bad[4]["recall30_g1"] = 0
    c = T.compare(timed, bad, "p", 7)
    assert not c["pass"] and c["mismatch_count"] == 1 and c["mismatches"][0] == [2, "test", 1]
    assert not T.compare(timed, mem[:-1], "p", 7)["pass"]  # pass 3 incomplete
    s = T.summary(mem, {"passes": [{"pass": p, "major_faults": 10 * p} for p in (1, 2, 3)], "peak_rss_kib": 5})
    assert s["passes"][0]["p50_ms"] == 2.0 and s["passes"][2]["major_faults"] == 30 and s["peak_rss_kib"] == 5
    assert abs(s["passes"][0]["recall30_g1"] - 21 / 30) < 1e-12


if __name__ == "__main__":
    for f in (test_knob, test_compare_and_summary):
        f()
        print("ok", f.__name__)
