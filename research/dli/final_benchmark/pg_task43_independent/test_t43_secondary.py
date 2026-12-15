"""Tests for t43_secondary.py with hand-computed answers; synthetic data only."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t43_independent as T  # noqa: E402
import t43_secondary as S  # noqa: E402


def data(hits, work, lat=None, k=30, raw=None, budgets=None):
    hits, work = np.array(hits, dtype=np.int64), np.array(work, dtype=float)
    lat = np.ones_like(work) if lat is None else np.array(lat, dtype=float)
    return {"budgets": budgets or [2 ** i for i in range(hits.shape[1])], "k": k, "queries": list(range(len(hits))),
            "hits": hits, "work": work, "iwork": work, "rerank": work * 0 + 3, "lat": lat,
            "raw": work * 0 - 1 if raw is None else np.array(raw, dtype=float)}


def test_fixed_work_scan():
    h = [[15, 24, 30]] * 2
    v, how = S.at_fixed(data(h, [[20_000, 60_000, 90_000]] * 2))
    assert v == pytest.approx(0.5 + 0.3 * 0.75) and how == "interpolated"
    assert S.at_fixed(data(h, [[20_000, 50_000, 90_000]] * 2)) == (0.8, "exact")
    assert S.at_fixed(data(h, [[60_000, 70_000, 90_000]] * 2)) == (None, "unreachable")
    assert S.at_fixed(data(h, [[1, 2, 3]] * 2)) == (1.0, "capped")
    # ascending-knob scan: the first straddle wins when mean work is not monotone
    v, how = S.at_fixed(data(h, [[40_000, 60_000, 45_000]] * 2))
    assert v == pytest.approx(0.5 + 0.3 * 0.5) and how == "interpolated"


def test_cell_target_service_and_flags():
    good = data([[20, 28], [20, 28]], [[1, 2], [1, 2]], [[5, 10], [5, 30]], raw=[[4, 6], [4, 10]])
    c = S.cell({1: good, 2: good}, [1, 2])
    assert c["batches"]["1"]["target"] == {"knob": 2, "recall": 56 / 60, "p50_ns": 30.0, "p95_ns": 30.0, "mean_ns": 20.0,
                                           "raw_candidates": 8.0}
    assert c["service"] == {"qps": 1 / 2e-8, "search_mean_s": 2e-8} and c["capped"]["n"] == 2 and c["at_50k"] == {"n": 0}
    bad = data([[20, 26], [20, 26]], [[1, 2], [1, 2]])
    c = S.cell({1: good, 2: bad, 3: {**good, "k": 0}}, [1, 2, 3])
    assert c["service"] is None and c["unattained"] == [2] and c["excluded"] == [3]
    assert c["batches"]["3"] == {"excluded": "k=0"} and c["batches"]["2"]["target"] is None
    assert c["target"]["recall"]["n"] == 1
    assert S.cell({1: data([[30]], [[1]])}, [1])["target"]["raw_candidates"] == {"n": 0}


def test_order_statistics():
    x = np.arange(1000)[::-1]
    assert S.order_stat(x, 1, 2) == 500 and S.order_stat(x, 95, 100) == 950
    assert S.order_stat(np.array([1, 2, 3]), 1, 2) == 2


def test_break_even():
    # X: maintenance 900 s, search 1 ms; Y: 450 s, 3 ms. Equal at (900 - 450) / (45000 * 0.002) = 5.
    q = S.break_even(900, 0.001, 450, 0.003)
    assert q == pytest.approx(5)
    assert 0.001 + 900 / (45_000 * q) == pytest.approx(0.003 + 450 / (45_000 * q))
    assert S.break_even(1, 1, 2, 2) == "X cheaper" and S.break_even(2, 2, 1, 1) == "Y cheaper"
    assert S.break_even(1, 1, 1, 1) == "equal"
    assert S.break_even(1, 1, 1, 2) == "X cheaper" and S.break_even(1, 2, 1, 1) == "Y cheaper"
    assert S.break_even(1, 1, 2, 1) == "X cheaper" and S.break_even(2, 1, 1, 1) == "Y cheaper"


def test_proxy():
    c = {"unattained": [], "target": {"p50_ns": {"n": 20, "mean": 2e6, "range": [1, 3]}}}
    live = {a: {t: 100_000 + 45_000 * t for t in range(21)} for a in ("dli_best", "hnsw")}
    comp = {"dli_best": {t: 90.0 for t in range(1, 21)}, "hnsw": {t: 45.0 for t in range(1, 21)}}
    p = S.proxy("dpg", 2, {"dli_best": c, "hnsw": c}, comp, live)
    a = p["arms"]["dli_best"]
    assert a["mean_composite_s"] == 90 and a["harness_inserts_per_s"] == 500 and a["client_p50_mean_s"] == 0.002
    assert dict(map(tuple, a["harness_ac_s"]))[1] == 0.002 + 90 / 45_000 and p["break_even_qf"] == "Y cheaper"
    del comp["hnsw"][7]
    p = S.proxy("dpg", 2, {"dli_best": c, "hnsw": {**c, "unattained": [3]}}, comp, live)
    assert p["arms"]["hnsw"] == {"unavailable": "incomplete stream"} and p["break_even_qf"] is None


def archive(root, files):
    root.mkdir(parents=True, exist_ok=True)
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    sums = "".join(f"{hashlib.sha256(t.encode()).hexdigest()}  ./{r}\n" for r, t in files.items())
    (root / "SHA256SUMS").write_text(sums)
    return hashlib.sha256(sums.encode()).hexdigest()


def test_archive_detects_changes(tmp_path):
    sha = archive(tmp_path / "a", {"x/rows.jsonl": '{"a": 1}\n{"a": 2}'})
    assert [r["a"] for r in S.Archive(tmp_path / "a", sha).records("x/rows.jsonl")] == [1, 2]
    (tmp_path / "a/x/rows.jsonl").write_text('{"a": 1}\n{"a": 3}')
    with pytest.raises(ValueError, match="differs from SHA256SUMS"):
        list(S.Archive(tmp_path / "a", sha).records("x/rows.jsonl"))
    with pytest.raises(ValueError, match="differs from the input list"):
        S.Archive(tmp_path / "a", "0" * 64)


def row(t, q, b, hits=3, **kw):
    ids = list(range(hits)) + list(range(900, 930 - hits))
    r = {"arm": "hnsw", "set": "p", "batch": t, "query": q, "budget": b, "ids": ids, "hits": hits, "recall30_g1": hits,
         "k_eff": 30, "index_scored": 10 * b, "rerank_scored": 1, "scored_total": 10 * b + 1, "raw_candidates": 4,
         "server_ns": 7, "elapsed_ns": 7}
    return {**r, **kw}


def test_reduce_rows():
    rows = [row(t, q, b) for t in (4, 5, 6) for q in (2, 3) for b in (2, 1)]
    out = S.reduce_rows(rows, "hnsw", "p", (5, 7), (2, 4), "fpg", {(t, q): {0, 1, 2} for t in (5, 6) for q in (2, 3)})
    assert sorted(out) == [5, 6] and out[5]["budgets"] == [1, 2] and out[5]["work"].tolist() == [[11, 21]] * 2
    for bad, why in ((rows + [row(5, 2, 1)], "repeated"), (rows[:-1], "incomplete window"),
                     (rows[:8], "batches missing"), (rows + [row(5, 9, 1)], "outside the window"),
                     (rows[:-1] + [row(6, 3, 1, k_eff=29)], "k_eff varies"),
                     (rows[:-1] + [row(6, 3, 1, scored_total=5)], "work or time")):
        with pytest.raises(ValueError, match=why):
            S.reduce_rows(bad, "hnsw", "p", (5, 7), (2, 4), "fpg")
    with pytest.raises(ValueError, match="oracle"):
        S.reduce_rows(rows, "hnsw", "p", (5, 7), (2, 4), "fpg", {(t, q): {0, 1} for t in (5, 6) for q in (2, 3)})


def windows():
    f = lambda lo, hi, v: {"budgets": [1], "k": 30, "q": (lo, hi), **{x: np.full((hi - lo, 1), v) for x in S.FIELDS}}
    log = lambda v: {0: {"control_vacuum_s": None}, 1: {"control_vacuum_s": v}, 2: {"control_vacuum_s": v + 1}}
    return [({1: f(500, 1000, 2)}, log(9.0), {}), ({1: f(0, 500, 1)}, log(0.5), {}), ({2: f(0, 1000, 3)}, log(4.0), {})]


def test_merge_and_query_zero_ownership():
    m = S.merge(windows())
    assert m[1]["hits"][:, 0].tolist() == [1] * 500 + [2] * 500 and m[1]["work"].dtype == float
    assert S.owner_log(windows(), "control_vacuum_s") == {1: 0.5, 2: 5.0}      # not the second part, not the replay
    with pytest.raises(ValueError, match="do not tile"):
        S.merge(windows()[:1])


def test_matched_pair():
    o = data([[20, 28]] * 2, [[10, 20]] * 2, [[1, 8]] * 2)
    m = data([[20, 29]] * 2, [[10, 30]] * 2, [[1, 5]] * 2)
    p = S.pair(o, m)
    assert p["original"]["W"] == pytest.approx(10 + 7 / 8 * 10) and p["matched"]["W"] == pytest.approx(10 + 7 / 9 * 20)
    assert p["delta"]["median_ns"] == -3 and p["delta"]["recall"] == pytest.approx(1 / 30)
    assert p["fixed_recall_delta"] == {"1": 0, "2": pytest.approx(1 / 30)}
    bound = S.pair(o, data([[27, 29]] * 2, [[10, 30]] * 2))
    assert bound["matched"]["upper"] and "W" not in bound["delta"]
    s = S.pair_summary({"1": p, "2": bound})
    assert s["original_W"]["n"] == 2 and s["matched_W"]["n"] == 1 and s["delta_W"]["n"] == 1 and s["delta_fixed_1"]["n"] == 2
    none = S.pair(o, data([[20, 26]] * 2, [[10, 30]] * 2))
    assert "delta" not in none and none["matched"]["W"] is None and none["matched"]["knob"] is None
    k0 = S.pair({**o, "k": 0}, {**m, "k": 0})
    assert k0 == {"original": {"k_eff": 0, "excluded": True}, "matched": {"k_eff": 0, "excluded": True}}


def test_sensitivity_row_is_descriptive_and_uses_released_estimator():
    rng = np.random.default_rng(2)
    arm = lambda f: {t: data(np.tile([24, 29], (30, 1)), f * np.sort(rng.uniform(1, 9, (30, 2)))) for t in range(0, 21)}
    a, b = arm(1), arm(2)
    r = S.sens_task((("dli_best", "hnsw", "test_ind_1", "work", "F-PG-B"), a, b, 40))
    ref = T.ratio(a, b, 40, "work", 22)
    assert r["R"] == ref["R"] and r["ci_bonferroni"] == ref["ci_bonferroni"] and r["family_size"] == 22
    assert r["decision"] == "descriptive" and r["batches"] == list(range(1, 21)) and r["index_only"]["R"] == ref["R"]
