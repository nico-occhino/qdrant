"""Tests for t43_independent.py on synthetic data with planted answers.

    python3 -m pytest research/dli/final_benchmark/pg_task43_independent/test_t43_independent.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import t43_independent as T  # noqa: E402

BUDGETS = [1000, 2000, 4000]


def batch(hits, work, k=30, lat=None):
    hits = np.asarray(hits, dtype=np.int64)
    work = np.asarray(work, dtype=float)
    lat = np.zeros_like(work) if lat is None else np.asarray(lat, dtype=float)
    return {"budgets": BUDGETS, "queries": list(range(hits.shape[0])), "k": k, "hits": hits, "work": work,
            "iwork": work, "lat": lat}


def test_c1_exact_boundary():
    # 10 queries, k = 30: 0.90 needs S = 270 exactly.
    assert T.reaches(270, 10, 30)
    assert not T.reaches(269, 10, 30)


def test_w_interpolation_and_upper_bound():
    n = 10
    hits = np.tile([24, 27, 30], (n, 1))            # means 0.8, 0.9, 1.0
    work = np.tile([100.0, 200.0, 400.0], (n, 1))
    w, info = T.batch_w(batch(hits, work))
    assert info["kind"] == "interpolated" and info["bracket"] == [0, 1]
    assert w == 200.0                                  # S1 = 270 = 0.9 n k exactly -> fraction 1
    hits2 = np.tile([25, 28, 30], (n, 1))            # 0.8333, 0.9333: fraction (270 - 250) / (280 - 250) = 2/3
    w2, _ = T.batch_w(batch(hits2, work))
    assert abs(w2 - (100 + 2 / 3 * 100)) < 1e-12
    w3, info3 = T.batch_w(batch(np.tile([27, 28, 30], (n, 1)), work))
    assert info3["kind"] == "upper_bound" and w3 == 100.0
    w4, info4 = T.batch_w(batch(np.tile([20, 21, 26], (n, 1)), work))
    assert w4 is None and info4["kind"] == "not_attained"


def test_latency_order_statistic():
    # 4 queries, all reach at grid point 1; latency there 10, 20, 30, 40: s[floor(4/2)] = s[2] = 30 (not 25).
    hits = np.array([[20, 30, 30]] * 4)
    lat = np.array([[0, 10, 0], [0, 40, 0], [0, 20, 0], [0, 30, 0]], dtype=float)
    assert T.batch_latency(batch(hits, np.ones((4, 3)), lat=lat)) == 30.0


def planted(scale, seed=1, nq=50):
    rng = np.random.default_rng(seed)
    out = {}
    for t in range(0, 21):
        h = np.minimum(30, np.sort(rng.integers(20, 31, size=(nq, 3)), axis=1))
        w = np.sort(rng.uniform(100, 1000, size=(nq, 3)), axis=1)
        out[t] = batch(h, w)
    return out, {t: batch(d["hits"], d["work"] * scale) for t, d in out.items()}


def test_planted_ratio_and_decisions():
    y, x = planted(0.5)
    r = T.ratio(x, y, 200)
    assert abs(r["R"] - 0.5) < 1e-12
    assert abs(r["ci95"][0] - 0.5) < 1e-12 and abs(r["ci95"][1] - 0.5) < 1e-12
    assert T.decide_b(r) == "better" and T.decide_fa(r) == "supported"
    same = T.ratio(y, y, 200)
    assert same["R"] == 1.0 and T.decide_b(same) == "equivalent" and T.decide_fa(same) == "not supported"


def test_bound_rule():
    r = {"per_batch": {1: {"A": 1.0, "B": 2.0, "A_info": {"kind": "upper_bound"}, "B_info": {"kind": "interpolated"}}}}
    assert T.bound_rule(dict(r), "better") == "better"
    rr = dict(r)
    assert T.bound_rule(rr, "worse") == "not decidable (upper bound)" and rr["decision_before_bound_rule"] == "worse"
    r2 = {"per_batch": {1: {"A": 1.0, "B": 2.0, "A_info": {"kind": "interpolated"}, "B_info": {"kind": "upper_bound"}}}}
    assert T.bound_rule(dict(r2), "worse") == "worse"
    assert T.bound_rule(dict(r2), "better") == "not decidable (upper bound)"


def test_bootstrap_matches_shared_convention():
    """Same draws, same R and interval as Qdrant's analyze_final.ratio on the same data (k = 30, work metric)."""
    import analyze_final as A
    y, x = planted(0.7, seed=3)
    rng = np.random.default_rng(7)
    for t in x:   # perturb X so the ratio is not constant
        x[t]["work"] = x[t]["work"] * rng.uniform(0.8, 1.2, size=x[t]["work"].shape)
    mine = T.ratio(x, y, 300)
    to_a = lambda d: {t: {"budgets": v["budgets"], "recall": v["hits"] / 30.0, "work": v["work"]} for t, v in d.items()}
    ref = A.ratio(to_a(x), to_a(y), "W1", 300, np.random.default_rng(A.SEED))
    assert abs(mine["R"] - ref["R"]) <= 1e-12 * abs(ref["R"])
    for i in (0, 1):
        assert abs(mine["ci95"][i] - ref["ci95"][i]) <= 1e-12 * abs(ref["ci95"][i])
    assert mine["resamples_not_reached"] == ref["resamples_not_reached"]


def write_run(root, name, arm, set_, rows, oracle):
    d = Path(root) / name / "run" / "W1"
    d.mkdir(parents=True)
    with open(d / "rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps({"workload": "W1", "arm": arm, "set": set_, **r}) + "\n")
    with open(d / "oracle.jsonl", "w") as f:
        for o in oracle:
            f.write(json.dumps({"workload": "W1", "arm": arm, "set": set_, **o}) + "\n")
    return str(Path(root) / name)


def test_fpg_load_merges_windows_and_runs_gates(tmp_path):
    ties = list(range(1, 31))
    rows1, rows2, orc = [], [], []
    for t in (1, 2):
        for q in (0, 1):
            orc.append({"batch": t, "query": q, "ids": ties, "ties": ties})
            for b in (1000, 2_000_000):
                ids = ties if b == 2_000_000 else ties[:27] + [99, 98, 97]
                row = {"batch": t, "query": q, "budget": b, "ids": ids, "hits": 30 if b == 2_000_000 else 27,
                       "k_eff": 30, "index_scored": 10, "rerank_scored": 5, "scored_total": 15, "elapsed_ns": 1}
                (rows1 if t == 1 else rows2).append(row)
    p1 = write_run(tmp_path, "w-b1", "dli_best", "test_ind_1", rows1, [o for o in orc if o["batch"] == 1])
    p2 = write_run(tmp_path, "w-b2", "dli_best", "test_ind_1", rows2, [o for o in orc if o["batch"] == 2])
    data, rep = T.fpg_load([p1, p2], "dli_best", "test_ind_1")
    assert sorted(data) == [1, 2] and rep["pass"] and rep["hits_mismatch"] == 0
    assert rep["known_answer"] == {"1": True, "2": True}
    # a wrong `hits` and a work-sum mismatch are caught
    bad = [dict(r) for r in rows1]
    bad[0]["hits"] = 30
    bad[1]["scored_total"] = 16
    p3 = write_run(tmp_path, "bad", "dli_best", "test_ind_1", bad, [o for o in orc if o["batch"] == 1])
    _, rep3 = T.fpg_load([p3], "dli_best", "test_ind_1")
    assert rep3["hits_mismatch"] == 1 and rep3["sum_mismatch"] == 1 and not rep3["pass"]
    # the same batch in two windows is a duplicate
    _, rep4 = T.fpg_load([p1, p1], "dli_best", "test_ind_1")
    assert rep4["duplicate_rows"] == len(rows1) and not rep4["pass"]


def _mpg_eval_dir(root, name, hits, scored, lat_ms, limit, peak, build_hits=None):
    d = Path(root) / name
    (d / "eval").mkdir(parents=True)
    with open(d / "eval" / "rows.jsonl", "w") as f:
        for ps in range(1, len(hits) + 1):
            for q, (h, sc, l) in enumerate(zip(hits[ps - 1], scored[ps - 1], lat_ms[ps - 1])):
                f.write(json.dumps({"arm": "x", "pass": ps, "query": q, "knob": 7, "recall30_g1": h,
                                    "build_recall30_g1": (build_hits or hits[0])[q], "consistent": True,
                                    "scored": sc, "client_ns": int(l * 1e6), "server_ns": 0}) + "\n")
    (d / "cgroup-host.json").write_text(json.dumps({"requested_bytes": limit, "limit_verified": True, "observation": {
        "memory_limit_bytes": limit, "memory_plus_swap_limit_bytes": limit, "peak_charged_bytes": peak}}))
    (d / "eval" / "passes.json").write_text(json.dumps({"passes": [
        {"pass": ps, "server_major_faults": 10 * ps, "server_read_bytes": 100 * ps, "cgroup_peak": {"charged": peak}}
        for ps in range(1, len(hits) + 1)]}))
    return d


def test_mpg_eval_recomputes_and_checks(tmp_path):
    """2026-12-09: the capped-evaluation check (recall, order-statistic latency, consistency, cap) on planted data."""
    n, mib = 1000, 2 ** 20
    hits = [[27] * n] * 3                                   # mean G1 recall exactly 0.9
    scored = [[7000 + q for q in range(n)]] * 3
    lat = [[float(q + 1) for q in range(n)]] * 3            # 1..1000 ms
    budget = 900 * mib
    d = _mpg_eval_dir(tmp_path, "ok", hits, scored, lat, budget, budget - 5)
    u = _mpg_eval_dir(tmp_path, "uncapped", hits, scored, lat, 96 * 2 ** 30, 10)
    r = T.mpg_eval(d, budget, uncapped=u)
    p1 = r["passes"][0]
    assert abs(p1["mean_recall_g1"] - 0.9) < 1e-12 and p1["queries"] == n
    assert p1["p50_client_ms"] == 501.0 and p1["p95_client_ms"] == 951.0, p1   # s[500], s[950]
    assert r["consistent"] and r["cap_enforced"] and r["recorded"][2]["server_major_faults"] == 30
    assert not T.mpg_eval(d, budget + mib, uncapped=u)["cap_enforced"], "budget different from the limit"
    bad = [list(h) for h in hits]
    bad[2] = [27] * (n - 1) + [26]
    r2 = T.mpg_eval(_mpg_eval_dir(tmp_path, "bad", bad, scored, lat, budget, budget), budget, uncapped=u)
    assert not r2["consistent"] and r2["mismatches"]["across_passes"] == 1 and r2["mismatches"]["against_build"] == 1
    assert not T.mpg_eval(_mpg_eval_dir(tmp_path, "over", hits, scored, lat, budget, budget + 1), budget)["cap_enforced"]
    u2 = _mpg_eval_dir(tmp_path, "uncapped2", hits, [[7001 + q for q in range(n)]] * 3, lat, 96 * 2 ** 30, 10)
    r3 = T.mpg_eval(_mpg_eval_dir(tmp_path, "ok2", hits, scored, lat, budget, budget), budget, uncapped=u2)
    assert r3["mismatches"]["against_uncapped"] == n and not r3["consistent"]
