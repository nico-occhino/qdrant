"""Tests for t43_w45.py on synthetic archives; no PostgreSQL output is used.

    python3 -m pytest research/dli/final_benchmark/pg_task43_independent/test_t43_w45.py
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
import t43_w45 as W  # noqa: E402

NQ, QSPLIT = 4, 2                       # miniature panel: queries 0:2 and 2:4 in batches 0-1, 0:4 after that
EMPTY = {(2, 1, 1), (2, 2, 1), (3, 1, 3)}   # (batch, probes, query) planted in the named window 2:4


def is_empty(arm, t, g, q):
    return arm == "ivfflat" and (t, g, q) in EMPTY


def reply(arm, t, g, q):
    """(ids, index work, executor work, server ns) of a planted request; the ties are ids 1..30."""
    i, n = W.GRID[arm].index(g), len(W.GRID[arm])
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


def make(root, arm, job, batches, queries, named):
    (lo, hi), (qlo, qhi) = W.span(batches), W.span(queries)
    d = root / f"run-{job}"
    (d / arm).mkdir(parents=True)
    rows, oracle, audit = [], [], []
    counts = {(t, g): {"batch": t, "budget": g, "warmup": 0, "measured": 0} for t in range(lo, hi) for g in W.GRID[arm]}
    for t in range(lo, hi):
        for q in range(qlo, qhi):
            base = {"arm": arm, "S": 1, "batch": t, "set": "test", "query": q}
            oracle.append({**base, "ties": list(range(1, 31)), "independent_agrees": True})
            for g in W.GRID[arm]:
                ids, index, execu, ns = reply(arm, t, g, q)
                rows.append({**base, "budget": g, "ids": ids, "recall30_g1": len([i for i in ids if i <= 30]),
                             "k_eff": 30, "scored_total": index + execu, "shard_scored": [index + execu],
                             "index_scored": [index], "executor_scored": [execu], "shard_server_ns": [ns]})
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


@pytest.fixture
def study(tmp_path, monkeypatch):
    """W5 in miniature: batches 0-3, four queries. Windows 0:2 (second query part) and 2:4 are named."""
    monkeypatch.setattr(W, "NAMED", {("W5", "0:2", "2:4"): "900", ("W5", "2:4", "0:4"): "901",
                                     ("W4", "4:6", "0:4"): "902"})
    runs, job = [], 100
    for arm in W.ARMS:
        for batches, queries in (("0:2", "0:2"), ("0:2", "2:4"), ("2:4", "0:4")):
            named = arm == "ivfflat" and ("W5", batches, queries) in W.NAMED
            d = make(tmp_path, arm, job, batches, queries, named)
            runs.append({"job": str(job), "dir": f"$ROOT/{d.name}", "sha256sums_sha256": seal(d), "workload": "W5",
                         "seed": W.SEED_STREAM, "arm": arm, "S": 1, "panel": "test", "batches": batches,
                         "queries": queries, "grid": W.GRID[arm], "dataset": "anchor", "plan_sha256": "p"})
            job += 1
    ivf = {(e["batches"], e["queries"]): e["job"] for e in runs if e["arm"] == "ivfflat"}
    rejected = [{"job": "900", "reason": "failed", "replacement_job": ivf[("0:2", "2:4")]},
                {"job": "901", "reason": "failed", "replacement_job": ivf[("2:4", "0:4")]}]
    return tmp_path, {"study": "w5", "complete": True, "not_admitted": rejected, "runs": runs}


def run(study, resamples=50):
    root, inputs = study
    return W.analyze(inputs, str(root), resamples, batches=range(0, 4), n_queries=NQ)


def entry(study, arm, batches, queries):
    return next(e for e in study[1]["runs"] if (e["arm"], e["batches"], e["queries"]) == (arm, batches, queries))


def edit(study, e, name, change):
    """Change one file of an archive and re-seal it, so only the rule under test can reject it."""
    d = study[0] / e["dir"].removeprefix("$ROOT/")
    f = d / e["arm"] / name
    if name.endswith(".jsonl"):
        rows = [json.loads(x) for x in f.read_text().splitlines()]
        dump(f, change(rows) or rows)
    else:
        x = json.loads(f.read_text())
        f.write_text(json.dumps(change(x) or x))
    e["sha256sums_sha256"] = seal(d)


def rejects(study, why):
    with pytest.raises(W.Rejected, match=why):
        run(study)


NAMED_WINDOW = ("ivfflat", "2:4", "0:4")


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


def test_zero_work_rows_stay_in_every_denominator(study):
    root, inputs = study
    es = [e for e in inputs["runs"] if e["arm"] == "ivfflat"]
    data, rep = W.load_arm(es, str(root), "ivfflat", "W5", range(0, 4), NQ)
    d = data[2]
    assert d["hits"].shape == (NQ, len(W.PROBES)) and rep["empty_rows"] == 3
    assert d["hits"][1, 0] == d["work"][1, 0] == d["iwork"][1, 0] == d["rerank"][1, 0] == 0
    assert d["lat"][1, 0] == 1000 + 10 + 2                        # the measured time, not 0 and not the warm-up's
    assert d["work"][:, 0].mean() == 3 * 330 / 4                  # mean over all 4 queries, not over the 3 nonempty
    assert d["hits"][:, 0].mean() / 30 == 3 * 20 / 4 / 30
    cells = {(c["batch"], c["budget"]): (c["warmup"], c["measured"]) for c in rep["empty_cells_audited"]}
    assert cells[(2, 1)] == cells[(2, 2)] == cells[(3, 1)] == (1, 1) and cells[(3, 2)] == (0, 0)
    assert rep["maintenance_seconds"] == {0: 1.5, 1: 2.5, 2: 3.5, 3: 4.5}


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
    # at 50 scored vectors: first mean is 75 > 50
    assert W.recall_50k(d, 50) == (None, "unreachable")
    assert W.recall_50k(d, 75) == (84 / 120, "exact")
    v, how = W.recall_50k(d, 100)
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


def test_full_study(study):
    out = run(study)
    assert len(out["comparisons"]) == 7 and len(out["per_arm"]) == 5
    a = out["comparisons"][0]
    assert (a["family"], a["family_size"], a["eligible"], a["descriptive"]) == ("A", 5, 3, True)
    assert a["batches"] == [1, 2, 3] and 0 not in a["batches"]
    assert abs(a["index_only"]["R"] - 0.5) < 1e-12 and a["decision"] == "supported"
    assert {c["family_size"] for c in out["comparisons"][1:]} == {30}
    ivf = out["per_arm"]["anchor/W5/20261201/test/1/ivfflat"]
    assert ivf["empty_rows"] == 3 and ivf["nonmonotone_batches"] == []
    json.dumps(out, allow_nan=False)


def test_both_empty_array_forms_are_accepted(study):
    def f(rows):
        for r in rows:
            r["raw_ids"], r["raw_distances"] = [], []
    edit(study, entry(study, *NAMED_WINDOW), "empty_replies.jsonl", f)
    run(study)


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
    edit(study, entry(study, *NAMED_WINDOW), "empty_replies.jsonl", lambda rows: change(rows[1]))
    rejects(study, why)


def test_warmup_empty_alone_is_counted_and_changes_no_row(study):
    """The amendment allows an empty warm-up on its own; it is reported but supplies no row."""
    e = entry(study, *NAMED_WINDOW)
    before = run(study, 5)
    edit(study, e, "empty_replies.jsonl", lambda rows: rows + [{**rows[0], "budget": 8, "phase": "warmup"}])
    def add(cells):
        for c in cells:
            if (c["batch"], c["budget"]) == (2, 8):
                c["warmup"] = 1
    edit(study, e, "empty_counts.json", add)
    after = run(study, 5)
    assert before["comparisons"] == after["comparisons"]


def test_missing_audit_record_rejects(study):
    e = entry(study, *NAMED_WINDOW)
    edit(study, e, "empty_replies.jsonl", lambda rows: [r for r in rows if not (r["phase"] == "measured" and r["batch"] == 3)])
    rejects(study, "empty_counts.json differs")                  # the counts still hold it
    def fix(cells):
        for c in cells:
            if (c["batch"], c["budget"]) == (3, 1):
                c["measured"] = 0
    edit(study, e, "empty_counts.json", fix)
    rejects(study, "without an audited trace")                   # counts agree, the row is still unproven


def test_duplicate_audit_record_rejects(study):
    edit(study, entry(study, *NAMED_WINDOW), "empty_replies.jsonl", lambda rows: rows + [copy.deepcopy(rows[0])])
    rejects(study, "duplicate audit")


def test_count_cells_must_be_complete_and_equal(study):
    e = entry(study, *NAMED_WINDOW)
    edit(study, e, "empty_counts.json", lambda cells: [c for c in cells if (c["batch"], c["budget"]) != (3, 4)])
    rejects(study, "empty_counts.json differs")                  # a missing zero cell is not a zero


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
    edit(study, entry(study, *NAMED_WINDOW), "rows.jsonl", lambda rows: change(first_empty(rows)))
    rejects(study, why)


def test_dropping_an_empty_row_rejects(study):
    edit(study, entry(study, *NAMED_WINDOW), "rows.jsonl",
         lambda rows: [r for r in rows if r is not first_empty(rows)])
    rejects(study, "audited empties without a row")


@pytest.mark.parametrize("arm,batches,queries", [("ivfflat", "0:2", "0:2"), ("hnsw", "2:4", "0:4"),
                                                 ("slmi", "2:4", "0:4"), ("dli_best", "2:4", "0:4")])
def test_empty_reply_outside_the_named_windows_rejects(study, arm, batches, queries):
    def f(rows):
        rows[0].update(ids=[], recall30_g1=0, scored_total=0, shard_scored=[0], index_scored=[0], executor_scored=[0])
    edit(study, entry(study, arm, batches, queries), "rows.jsonl", f)
    rejects(study, "outside the named windows")


def test_audit_files_outside_the_named_windows_reject(study):
    e = entry(study, "ivfflat", "0:2", "0:2")
    d = study[0] / e["dir"].removeprefix("$ROOT/")
    (d / "ivfflat" / "empty_replies.jsonl").write_text("")
    e["sha256sums_sha256"] = seal(d)
    rejects(study, "outside the named windows")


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
    r = study[1]["not_admitted"][1]
    r["replacement_job"] = "555"
    rejects(study, "does not lead to the admitted job")
    study[1]["not_admitted"].append({"job": "555", "reason": "node lost", "replacement_job": e["job"]})
    run(study, 5)


def test_coverage_checksums_and_grid(study):
    root, inputs = study
    e = entry(study, "hnsw", "2:4", "0:4")
    edit(study, e, "rows.jsonl", lambda rows: rows[1:])
    rejects(study, "missing rows")
    e["sha256sums_sha256"] = "0" * 64
    rejects(study, "SHA256SUMS differs")
    inputs["runs"][0]["grid"] = W.GRID["e1"][1:]
    rejects(study, "grid differs")
    inputs["complete"] = False
    rejects(study, "not complete")
