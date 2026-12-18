"""Tests for t43_primary.py on synthetic archives; no PostgreSQL output is used.

    python3 -m pytest research/dli/final_benchmark/pg_task43_independent/test_t43_primary.py
"""
import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t43_independent as T  # noqa: E402
import t43_primary as W  # noqa: E402

NQ, QSPLIT = 4, 2                       # miniature panel: queries 0:2 and 2:4 in batches 0-1, 0:4 after that
EMPTY = {(2, 1, 1), (2, 2, 1), (3, 1, 3)}   # (batch, probes, query) planted in the named window 2:4


def is_empty(arm, t, g, q):
    return arm == "ivfflat" and (t, g, q) in EMPTY


def reply(arm, t, g, q, grid):
    """(ids, index work, executor work, server ns) of a planted request; the ties are ids 1..30."""
    i, n = grid.index(g), len(grid)
    ns = 1000 * (i + 1) + 10 * q + t
    if is_empty(arm, t, g, q):
        return [], 0, 0, ns
    hits = 30 if i == n - 1 else min(30, 20 + 2 * i)
    scale = {"e1": 2, "dli_best": 1}.get(arm, 3)
    return list(range(1, hits + 1)) + list(range(101, 131 - hits)), 100 * scale * (i + 1), 30, ns


def seal(d):
    files = sorted(f for f in d.rglob("*") if f.is_file() and f.name != "SHA256SUMS")
    (d / "SHA256SUMS").write_text("".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  ./{f.relative_to(d)}\n"
                                          for f in files))
    return hashlib.sha256((d / "SHA256SUMS").read_bytes()).hexdigest()


def dump(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def make(root, arm, job, batches, queries, named, panel="test", wl="W5"):
    (lo, hi), (qlo, qhi) = W.span(batches), W.span(queries)
    d = root / f"run-{job}"
    (d / arm).mkdir(parents=True)
    rows, oracle, audit = [], [], []
    counts = {(t, g): {"batch": t, "budget": g, "warmup": 0, "measured": 0} for t in range(lo, hi) for g in W.GRID[arm]}
    for t in range(lo, hi):
        for q in range(qlo, qhi):
            base = {"arm": arm, "S": 1, "batch": t, "set": panel, "query": q}
            oracle.append({**base, "ties": list(range(1, 31)), "independent_agrees": True})
            for g in W.GRID[arm]:
                ids, index, execu, ns = reply(arm if wl == "W5" or arm != "ivfflat" else "hnsw_like", t, g, q, W.GRID[arm])
                rows.append({**base, "budget": g, "ids": ids, "recall30_g1": len([i for i in ids if i <= 30]),
                             "k_eff": 30, "scored_total": index + execu, "shard_scored": [index + execu],
                             "index_scored": [index], "executor_scored": [execu], "shard_server_ns": [ns],
                             **({"delta_scored": 0} if arm in W.STATIC else {})})
                if not ids:
                    for phase in ("warmup", "measured"):
                        audit.append({**base, "phase": phase, "budget": g, "raw_ids": None, "raw_distances": None,
                                      "traces": W.ZERO_TRACE, "executor_scored": 0,
                                      "server_ns": ns if phase == "measured" else ns + 5})
                        counts[(t, g)][phase] += 1
    a = d / arm
    dump(a / "rows.jsonl", rows)
    dump(a / "oracle.jsonl", oracle)
    dump(a / "batches.jsonl", [{"batch": t, "live_sha256_u32le": f"live{t}", "maintenance_seconds": 1.5 + t}
                               for t in range(hi)])
    (a / "gates.json").write_text(json.dumps({"pass": True}))
    (a / "driver_complete.json").write_text("{}")
    if named:
        dump(a / "empty_replies.jsonl", audit)
        (a / "empty_counts.json").write_text(json.dumps(list(counts.values())))
    return d


TEST_WINDOWS = (("0:2", "0:2"), ("0:2", "2:4"), ("2:21", "0:4"))


@pytest.fixture
def study(tmp_path, monkeypatch):
    """The whole W3-W5 study with four queries and a short grid. W5 windows 0:2 (second part) and 2:21 are named."""
    monkeypatch.setattr(W, "NQ", NQ)
    monkeypatch.setattr(W, "NAMED", {("W5", "0:2", "2:4"): "900", ("W5", "2:21", "0:4"): "901"})
    for arm, grid in list(W.GRID.items()):
        monkeypatch.setitem(W.GRID, arm, grid[:5] + grid[-1:])
    runs, job = [], 100
    for s, batches in W.expected("w3-w5", "anchor").items():
        _, wl, seed, panel, S, arm = s
        for b, q in TEST_WINDOWS if wl != "W3" else (("0:20", "0:4"),):
            named = arm == "ivfflat" and (wl, b, q) in W.NAMED
            d = make(tmp_path, arm, job, b, q, named, panel, wl)
            runs.append({"job": str(job), "dir": f"$OUT/{d.name}", "sha256sums_sha256": seal(d), "workload": wl,
                         "seed": seed, "arm": arm, "S": S, "panel": panel, "batches": b, "queries": q,
                         "grid": W.GRID[arm], "dataset": "anchor", "plan_sha256": f"{wl}{seed}"})
            job += 1
    new = {(e["batches"], e["queries"]): e["job"] for e in runs if (e["arm"], e["workload"]) == ("ivfflat", "W5")}
    rejected = [{"job": "900", "reason": "failed", "replacement_job": new[("0:2", "2:4")]},
                {"job": "901", "reason": "failed", "replacement_job": new[("2:21", "0:4")]}]
    return tmp_path, {"study": "w3-w5", "complete": True, "not_admitted": rejected, "runs": runs}


def run(study, resamples=20, workers=1):
    """In-process (no pool), so the monkeypatched miniature constants apply."""
    class Serial:
        def __init__(self, n): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def imap_unordered(self, f, xs, chunksize=1): return map(f, xs)
        def map(self, f, xs, chunksize=1): return [f(x) for x in xs]
    old, W.Pool = W.Pool, Serial
    try:
        return W.analyze(study[1], {"$OUT": str(study[0])}, None, resamples)
    finally:
        W.Pool = old


def entry(study, arm, batches, queries, wl="W5"):
    return next(e for e in study[1]["runs"]
                if (e["arm"], e["batches"], e["queries"], e["workload"]) == (arm, batches, queries, wl))


def edit(study, e, name, change):
    """Change one file of an archive and re-seal it, so only the rule under test can reject it."""
    d = study[0] / e["dir"].removeprefix("$OUT/")
    f = d / e["arm"] / name
    if name.endswith(".jsonl"):
        rows = [json.loads(x) for x in f.read_text().splitlines()]
        dump(f, change(rows) or rows)
    else:
        x = json.loads(f.read_text())
        f.write_text(json.dumps(change(x) or x))
    e["sha256sums_sha256"] = seal(d)


def load(study, e):
    """Only the window under test, not the whole study."""
    s = ("anchor", e["workload"], e["seed"], e["panel"], 1, e["arm"])
    return W.load_window((e, s, str(study[0] / e["dir"].removeprefix("$OUT/")), None))


def rejects(study, why, e=None):
    with pytest.raises(W.Rejected, match=why):
        W.check_list(study[1]) if e is None else load(study, e)


NAMED_WINDOW = ("ivfflat", "2:21", "0:4")


def test_named_windows_match_the_recovery_table():
    table = [("W4", "26516056", 4, 496), ("W4", "26516033", 8, 615), ("W5", "26516309", 1, 397),
             ("W5", "26516071", 2, 329), ("W5", "26516057", 5, 69), ("W5", "26516034", 8, 329),
             ("W5", "26516019", 10, 428), ("W5", "26516011", 12, 329), ("W5", "26516009", 14, 727),
             ("W5", "26511683", 18, 834)]
    assert len(W.NAMED) == 10
    for wl, job, t, q in table:
        hit = [j for (w, b, r), j in W.NAMED.items()
               if w == wl and W.span(b)[0] <= t < W.span(b)[1] and W.span(r)[0] <= q < W.span(r)[1]]
        assert hit == [job]


def test_zero_work_rows_move_W_recall_and_latency_as_hand_computed():
    """Four queries, three settings. Query 3 is empty at the first two settings."""
    d = {"budgets": [1, 2, 4], "queries": [0, 1, 2, 3], "k": 30,
         "hits": np.array([[28, 30, 30]] * 3 + [[0, 0, 30]]),
         "work": np.array([[100.0, 200, 400]] * 3 + [[0, 0, 400]]),
         "lat": np.array([[10.0, 20, 50], [11, 21, 60], [12, 22, 70], [1, 2, 80]])}
    w, info = T.batch_w(d)
    # means: hits 84, 90, 120 of 120 (need 108); work 75, 150, 400. Fraction (108 - 90) / 30 = 0.6.
    assert info["bracket"] == [1, 2] and abs(w - (150 + 0.6 * 250)) < 1e-12
    assert T.batch_latency(d) == 70.0                             # order statistic 2 of 4 at the crossing
    dropped = {**d, "queries": [0, 1, 2], **{k: d[k][:3] for k in ("hits", "work", "lat")}}
    assert T.batch_w(dropped) == (100.0, {"kind": "upper_bound", "bracket": [0, 0]})     # dropping it would change W
    assert W.at_fixed(d, 50) == (None, "unreachable")             # the first mean is 75
    assert W.at_fixed(d, 75) == (84 / 120, "exact")
    v, how = W.at_fixed(d, 100)
    assert how == "interpolated" and abs(v - (84 + 6 * 25 / 75) / 120) < 1e-12


def test_empty_row_at_the_latency_crossing_counts_with_its_time():
    hits = np.array([[30]] * 19 + [[0]])                          # 19 of 20 full: mean 0.95 reaches 0.90
    d = {"budgets": [1], "queries": list(range(20)), "k": 30, "hits": hits, "work": np.where(hits > 0, 100.0, 0.0),
         "lat": np.array([[100.0 + i] for i in range(19)] + [[1.0]])}
    assert T.batch_latency(d) == 109.0                            # [1, 100, ..., 118][10]: the fast empty row holds a rank
    assert T.batch_w(d)[0] == 95.0
    d["lat"][19, 0] = 500.0
    assert T.batch_latency(d) == 110.0


def test_zero_work_rows_are_drawn_in_the_bootstrap():
    nq, rng = 40, np.random.default_rng(5)
    def arm(empty):
        out = {}
        for t in range(1, 21):
            h = np.tile([29, 30], (nq, 1))
            w = rng.uniform(50, 150, (nq, 2))
            if empty:
                h[0], w[0] = 0, 0.0
            out[t] = {"budgets": [1, 2], "queries": list(range(nq)), "k": 30, "hits": h, "work": w, "lat": w}
        return out
    x, y = arm(False), arm(True)
    r = T.ratio(x, y, 100)
    gen, want = np.random.default_rng(T.SEED), []
    for _ in range(100):
        sx = sy = 0.0
        for t in range(1, 21):
            i = gen.integers(0, nq, nq)
            wx, wy = T.batch_w(x[t], i)[0], T.batch_w(y[t], i)[0]
            if wx is None or wy is None:      # shared convention (analyze_final.ratio): a rejected resample stops drawing
                sx = None
                break
            sx, sy = sx + wx, sy + wy
        if sx is not None:
            want.append(sx / sy)
    assert 0 < len(want) and r["resamples_not_reached"] == 100 - len(want)
    assert np.allclose(r["ci95"], np.quantile(want, [0.025, 0.975]), rtol=1e-12)


def test_zero_work_rows_stay_in_every_denominator(study):
    ws = [load(study, e) for e in study[1]["runs"] if (e["arm"], e["workload"]) == ("ivfflat", "W5")]
    data, maintenance, empty = W.merge(ws, range(0, 21), "ivfflat")
    d = data[2]
    assert d["hits"].shape == (NQ, 6) and empty == {(2, 1): 1, (2, 2): 1, (3, 1): 1}
    assert d["hits"][1, 0] == d["work"][1, 0] == d["iwork"][1, 0] == d["rerank"][1, 0] == 0
    assert d["lat"][1, 0] == 1000 + 10 + 2                        # the measured time, not 0 and not the warm-up's
    assert d["work"][:, 0].mean() == 3 * 330 / 4                  # mean over all 4 queries, not over the 3 nonempty
    assert d["hits"][:, 0].mean() / 30 == 3 * 20 / 4 / 30
    assert maintenance == {t: 1.5 + t for t in range(21)}


def test_full_study(study):
    out = run(study)
    assert len(out["comparisons"]) == 8 * 7 and len(out["per_arm"]) == 5 * 8 and len(out["replication"]) == 3 * 7
    w3 = [c for c in out["comparisons"] if c["workload"] == "W3"]
    assert len(w3) == 42 and all(c["batches"] == list(range(0, 20)) and c["eligible"] == 20 for c in w3)
    assert set(w3[0]["per_batch"]) == {str(t) for t in range(20)}
    a = w3[0]
    assert (a["family"], a["family_size"], a["X"], a["Y"], a["decision"]) == ("W3-W5-A", 5, "dli_best", "e1", "supported")
    assert abs(a["index_only"]["R"] - 0.5) < 1e-12
    rest = [c for c in out["comparisons"] if c["workload"] != "W3"]
    assert all(c["decision"] == "descriptive" and c["batches"] == list(range(1, 21)) and "ci_bonferroni" in c for c in rest)
    assert {c["family_size"] for c in out["comparisons"] if c["family"] == "W3-W5-B"} == {30}
    assert set(out["baseline"]) == {f"anchor/{w}/20261201/test/1/{x}" for w in ("W4", "W5") for x in W.W_ARMS}
    assert set(out["fixed_work"]) == set(out["baseline"]) and "0" not in out["per_arm"]["anchor/W5/20261201/test/1/hnsw"]
    ivf = out["diagnostics"]["anchor/W5/20261201/test/1/ivfflat"]
    assert ivf["empty_replies"] == [{"batch": 2, "budget": 1, "measured": 1}, {"batch": 2, "budget": 2, "measured": 1},
                                    {"batch": 3, "budget": 1, "measured": 1}]
    assert all(r["replicated"] == (r["decisions"][0] == r["decisions"][1] and r["decisions"][0] in W.REPLICABLE)
               for r in out["replication"])
    assert any(r["replicated"] for r in out["replication"])
    json.dumps(out, allow_nan=False)


def test_w3_shift_leaves_the_estimator_unchanged():
    rng = np.random.default_rng(1)
    arm = lambda f: {t: {"budgets": [1, 2], "queries": list(range(9)), "k": 30, "hits": np.tile([24, 29], (9, 1)),
                         "work": (w := f * np.sort(rng.uniform(1, 9, (9, 2)))), "iwork": w, "lat": w, "rerank": w}
                     for t in range(20)}
    a, b = arm(1), arm(2)
    s = lambda x: ("anchor", "W3", 20261201, "mq", 1, x)
    c = W.compare(("W3-W5-B", 30, s("dli_best"), s("hnsw"), "work", True, a, b, 1, 30))
    direct = sum(T.batch_w(a[t])[0] for t in range(20)) / sum(T.batch_w(b[t])[0] for t in range(20))
    assert c["R"] == pytest.approx(direct, rel=1e-14) and c["batches"] == list(range(20))


def test_replication_rule():
    def two(x, y):
        c = [{"workload": "W3", "dataset": "a", "panel": "mq", "X": "x", "Y": "y", "metric": "work", "seed": s, "decision": d}
             for s, d in zip(W.W3_SEEDS, (x, y))]
        return W.replication(c[::-1])[0]
    assert two("better", "better")["replicated"] and two("not supported", "not supported")["replicated"]
    assert two("better", "worse") == {"dataset": "a", "panel": "mq", "X": "x", "Y": "y", "metric": "work",
                                      "decisions": ["better", "worse"], "replicated": False}
    for d in ("inconclusive", "not decidable (upper bound)", "not attained", "descriptive"):
        assert not two(d, d)["replicated"]


def test_family_sizes_match_the_freeze():
    n = lambda study: {f: sum(c[0] == f for c in W.contrasts(study, "x")) for f in {c[0] for c in W.contrasts(study, "x")}}
    assert n("a14.3") == {"D-CLI": 16}
    assert n("a9") == {"A9-A": 10, "A9-B": 40, "A9-C": 70}        # frozen sizes 14, 56, 70; two datasets unavailable
    assert len(W.unavailable("a9")) == 21 and len(W.expected("a9", None)) == 5 * 2 * 6 + 3
    one = [c for c in W.contrasts("w3-w5", "x") if c[2][2:4] == (20261201, "mq") or c[2][2:4] == (20261201, "ids")
           or c[2][2:4] == (20261201, "ood") or c[2][1] in ("W4", "W5")]
    assert sum(c[0] == "W3-W5-A" for c in one) == 5 and sum(c[0] == "W3-W5-B" for c in one) == 30   # per W3 seed
    for study in ("w3-w5", "a9", "a14.3"):
        assert all(x in W.expected(study, "x") and y in W.expected(study, "x") for _, _, x, y, _, _ in W.contrasts(study, "x"))


# ---------- empty replies: IVFFlat ----------

def test_both_empty_array_forms_are_accepted(study):
    def f(rows):
        for r in rows:
            r["raw_ids"], r["raw_distances"] = [], []
    e = entry(study, *NAMED_WINDOW)
    edit(study, e, "empty_replies.jsonl", f)
    assert sum(load(study, e)["empty"].values()) == 3


@pytest.mark.parametrize("change,why", [
    (lambda r: r.update(traces=[]), "zero-work trace"),
    (lambda r: r.update(traces=W.ZERO_TRACE * 2), "zero-work trace"),
    (lambda r: r.update(traces=["IVFFlat candidate distance calls=7"]), "zero-work trace"),
    (lambda r: r.update(raw_ids=[]), "malformed"),
    (lambda r: r.update(raw_ids=[3], raw_distances=[0.1]), "malformed"),
    (lambda r: r.update(executor_scored=1), "executor scored"),
    (lambda r: r.update(executor_scored=None), "executor scored"),
    (lambda r: r.update(server_ns=0), "audited time"),
    (lambda r: r.update(batch=1), "out of scope"),
    (lambda r: r.update(budget=10000), "exhaustive setting"),
])
def test_bad_audit_record_rejects(study, change, why):
    e = entry(study, *NAMED_WINDOW)
    edit(study, e, "empty_replies.jsonl", lambda rows: change(rows[1]))
    rejects(study, why, e)


def test_warmup_empty_alone_changes_no_row(study):
    """The amendment allows an empty warm-up on its own; it supplies no row."""
    e = entry(study, *NAMED_WINDOW)
    before = load(study, e)
    edit(study, e, "empty_replies.jsonl", lambda rows: rows + [{**rows[0], "budget": 8, "phase": "warmup"}])
    rejects(study, "empty_counts.json differs", e)
    def add(cells):
        for c in cells:
            if (c["batch"], c["budget"]) == (2, 8):
                c["warmup"] = 1
    edit(study, e, "empty_counts.json", add)
    after = load(study, e)
    assert all((before["rows"][t] == after["rows"][t]).all() for t in before["rows"]) and before["empty"] == after["empty"]


def test_missing_or_duplicate_audit_record_rejects(study):
    e = entry(study, *NAMED_WINDOW)
    edit(study, e, "empty_replies.jsonl", lambda rows: rows + [copy.deepcopy(rows[0])])
    rejects(study, "duplicate audit", e)
    edit(study, e, "empty_replies.jsonl",
         lambda rows: [r for r in rows[:-1] if not (r["phase"] == "measured" and r["batch"] == 3)])
    rejects(study, "empty_counts.json differs", e)                # the counts still hold it
    def fix(cells):
        for c in cells:
            if (c["batch"], c["budget"]) == (3, 1):
                c["measured"] = 0
    edit(study, e, "empty_counts.json", fix)
    rejects(study, "without an audited trace", e)                 # counts agree, the row is still unproven


def test_count_cells_must_be_complete(study):
    e = entry(study, *NAMED_WINDOW)
    edit(study, e, "empty_counts.json", lambda cells: [c for c in cells if (c["batch"], c["budget"]) != (3, 4)])
    rejects(study, "empty_counts.json differs", e)                # a missing zero cell is not a zero


def first_empty(rows):
    return next(r for r in rows if not r["ids"])


@pytest.mark.parametrize("change,why", [
    (lambda r: r.update(index_scored=[5], scored_total=5, shard_scored=[5]), "with work or hits"),
    (lambda r: r.update(shard_server_ns=[7]), "differs from the audited time"),
    (lambda r: r.update(k_eff=0), "k_eff"),
    (lambda r: r.update(recall30_g1=1), "invalid reply"),
    (lambda r: r.update(ids=[1], recall30_g1=1), "zero work"),
])
def test_bad_empty_row_rejects(study, change, why):
    e = entry(study, *NAMED_WINDOW)
    edit(study, e, "rows.jsonl", lambda rows: change(first_empty(rows)))
    rejects(study, why, e)


def test_dropping_an_empty_row_rejects(study):
    e = entry(study, *NAMED_WINDOW)
    edit(study, e, "rows.jsonl", lambda rows: [r for r in rows if r is not first_empty(rows)])
    rejects(study, "audited empties without a row", e)


ZERO = dict(ids=[], recall30_g1=0, scored_total=0, index_scored=[0], executor_scored=[0])


@pytest.mark.parametrize("arm,wl,b,q", [("ivfflat", "W5", "0:2", "0:2"), ("ivfflat", "W3", "0:20", "0:4"),
                                        ("hnsw", "W5", "2:21", "0:4"), ("e1", "W4", "2:21", "0:4"),
                                        ("dli_best", "W5", "2:21", "0:4")])
def test_empty_reply_outside_the_rules_rejects(study, arm, wl, b, q):
    e = entry(study, arm, b, q, wl)
    edit(study, e, "rows.jsonl", lambda rows: rows[0].update(ZERO, shard_scored=[0]))
    rejects(study, "outside the named windows", e)


def test_audit_files_outside_the_named_windows_reject(study):
    e = entry(study, "ivfflat", "0:2", "0:2")
    d = study[0] / e["dir"].removeprefix("$OUT/")
    (d / "ivfflat" / "empty_replies.jsonl").write_text("")
    e["sha256sums_sha256"] = seal(d)
    rejects(study, "outside the named windows", e)


# ---------- empty replies: S-LMI ----------

@pytest.mark.parametrize("wl,b,q", [("W3", "0:20", "0:4"), ("W5", "2:21", "0:4")])
def test_slmi_empty_row_is_kept(study, wl, b, q):
    e = entry(study, "slmi", b, q, wl)
    edit(study, e, "rows.jsonl", lambda rows: rows[0].update(ZERO))
    w = load(study, e)
    t = W.span(b)[0]
    assert w["empty"] == {(t, 1): 1}
    assert w["rows"][t][0, 0].tolist() == [0, 0, 0, 0, 1000 + t]  # no hits, no work, the measured time
    assert w["rows"][t].shape[0] == NQ and w["rows"][t][:, 0, 1].mean() == 3 * 330 / 4


@pytest.mark.parametrize("change,why", [
    (dict(ZERO, delta_scored=1), "with delta work"),
    (dict(ZERO, scored_total=1, executor_scored=[1]), "with work or hits"),
    (dict(ZERO, scored_total=1, index_scored=[1]), "with work or hits"),
    (dict(ZERO, recall30_g1=1), "invalid reply"),
    (dict(ZERO, shard_server_ns=[0]), "invalid time"),
    (dict(ZERO, k_eff=0), "k_eff"),
    (dict(ZERO, budget=10000), "exhaustive setting"),
    (dict(scored_total=0, index_scored=[0], executor_scored=[0]), "zero work"),
])
def test_bad_slmi_row_rejects(study, change, why):
    e = entry(study, "slmi", "2:21", "0:4")
    edit(study, e, "rows.jsonl", lambda rows: rows[0].update(change))
    rejects(study, why, e)


def test_slmi4_may_answer_from_the_delta_alone():
    r = {"batch": 1, "budget": 1, "query": 0, "k_eff": 30, "index_scored": [0], "executor_scored": [90], "scored_total": 90,
         "delta_scored": 60, "shard_server_ns": [5], "ids": list(range(30)), "recall30_g1": 2}
    assert W.check_row(r, "slmi4", 1, None) == (2, 90, 0, 90, 5)


# ---------- distributed rows, coverage, identity ----------

def test_distributed_row_sums_shards_and_uses_client_time():
    r = {"batch": 1, "budget": 1000, "query": 0, "k_eff": 30, "index_scored": [5, 7], "executor_scored": [30, 30],
         "shard_scored": [35, 37], "scored_total": 72, "shard_server_ns": [4, 9], "ids": list(range(30)), "recall30_g1": 1,
         "_client": 20}
    assert W.check_row(r, "cli", 2, None) == (1, 72, 12, 60, 20)
    for bad in (dict(shard_scored=[35, 36]), dict(index_scored=[12]), dict(shard_server_ns=[4, 0])):
        with pytest.raises(W.Rejected):
            W.check_row({**r, **bad}, "cli", 2, None)
    with pytest.raises(W.Rejected, match="zero work"):
        W.check_row({**r, "index_scored": [0, 12], "shard_scored": [30, 42]}, "cli", 2, None)


def test_a14_3_uses_the_client_time_at_one_shard_and_other_studies_the_server_time():
    r = {"batch": 1, "budget": 1000, "query": 0, "k_eff": 30, "index_scored": [5], "executor_scored": [30], "shard_scored": [35],
         "scored_total": 35, "shard_server_ns": [4], "ids": list(range(30)), "recall30_g1": 1}
    assert W.check_row(r, "cli", 1, None)[4] == 4
    assert W.check_row(dict(r, _client=20), "cli", 1, None)[4] == 20


def test_original_attempts_are_refused(study):
    e = entry(study, *NAMED_WINDOW)
    old = e["job"]
    e["job"] = "901.pbs-m1.metacentrum.cz"
    rejects(study, "original failed attempt admitted")
    e["job"] = old
    study[1]["not_admitted"].pop()
    rejects(study, "missing from not_admitted")


def test_replacement_chain(study):
    e = entry(study, *NAMED_WINDOW)
    study[1]["not_admitted"][1]["replacement_job"] = "555"
    rejects(study, "does not lead to the admitted job")
    study[1]["not_admitted"].append({"job": "555", "reason": "node lost", "replacement_job": e["job"]})
    W.check_list(study[1])


def test_list_and_coverage_gates(study):
    inputs = study[1]
    e = entry(study, "hnsw", "2:21", "0:4")
    edit(study, e, "rows.jsonl", lambda rows: rows[1:])
    rejects(study, "missing rows", e)
    e["sha256sums_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA256SUMS differs"):
        load(study, e)
    w = [load(study, entry(study, "e1", *x)) for x in TEST_WINDOWS]
    with pytest.raises(W.Rejected, match="do not tile"):
        W.merge(w[1:], range(0, 21), "e1")
    with pytest.raises(W.Rejected, match="do not tile"):
        W.merge(w + w[1:2], range(0, 21), "e1")
    with pytest.raises(W.Rejected, match="batches missing"):
        W.merge(w[:2], range(0, 21), "e1")
    runs = list(inputs["runs"])
    inputs["runs"] = [x for x in runs if (x["workload"], x["arm"], x["seed"]) != ("W3", "slmi", 20261205)]
    rejects(study, "series missing")
    inputs["runs"] = runs
    runs[0]["grid"] = runs[0]["grid"][1:]
    rejects(study, "grid differs")
    inputs["complete"] = False
    rejects(study, "not complete")


def test_metric_follow_up_lists_the_frozen_comparisons():
    c = list(W.contrasts("a9-metrics", None))
    assert len(c) == 20 and all(conf for *_, conf in c)
    assert [sum(f == fam and n == size for f, n, *_ in c) for fam, size in (("A9-A", 14), ("A9-B", 56))] == [4, 16]
    assert {m for f, _, _, _, m, _ in c if f == "A9-A"} == {"work"} and {x[5] for _, _, x, *_ in c} == {"dli_best"}
    want = W.expected("a9-metrics", None)
    assert len(want) == 16 and all(x in want and y in want for _, _, x, y, *_ in c)


def metric_list():
    runs = [{"dataset": s[0], "workload": s[1], "seed": s[2], "panel": s[3], "S": s[4], "arm": s[5], "job": str(i), "build": "1",
             "grid": W.GRID[s[5]], "plan_sha256": s[0] + s[1], "batches": "0:21", "queries": "0:1000",
             "metric": W.METRIC[s[0]][0], "dimension": W.METRIC[s[0]][1]}
            for i, s in enumerate(W.expected("a9-metrics", None))]
    return {"study": "a9-metrics", "complete": True, "not_admitted": [], "runs": runs}


def test_metric_follow_up_input_list():
    assert len(W.check_list(metric_list())) == 16
    for change, why in ((lambda x: x["runs"][0].update(metric="cosine"), "metric"), (lambda x: x["runs"].pop(), "missing"),
                        (lambda x: x["runs"][3].update(build="2"), "one build"),
                        (lambda x: x["not_admitted"].append({"job": "99"}), "failed window")):
        x = metric_list()
        change(x)
        with pytest.raises(W.Rejected, match=why):
            W.check_list(x)


def test_tie_sets_are_compared_between_arms():
    w = lambda *h: [{"ties": {(0, i): x for i, x in enumerate(h)}}]
    got = W.tie_sets({("d", "W1", 1, "test", 1, "e1"): w(b"a", b"b"), ("d", "W1", 1, "test", 1, "hnsw"): w(b"a", b"c")})
    assert got == {"d/W1": {"pairs": 2, "differ": 1}}
