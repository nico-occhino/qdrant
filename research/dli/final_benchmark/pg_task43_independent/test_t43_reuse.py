import copy
import hashlib
import json

import numpy as np
import pytest

import t43_reuse as R


def write(path, files):
    sums = ""
    for name, text in files.items():
        f = path / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
        sums += f"{hashlib.sha256(text.encode()).hexdigest()}  ./{name}\n"
    (path / "SHA256SUMS").write_text(sums)
    return hashlib.sha256(sums.encode()).hexdigest()


def jl(rows):
    return "".join(json.dumps(r) + "\n" for r in rows)


def pair_files(factor=1.0, damage=None):
    rng = np.random.default_rng(1)
    grid, out = list(R.BUDGETS) + [R.EXHAUSTIVE], {"driver_complete.json": '{"complete": true}'}
    base = {(t, b, q): int(rng.integers(10**6, 2 * 10**6)) for t in R.BATCHES for b in grid for q in range(R.NQ)}
    ids = list(range(30))
    for s in R.SETTINGS:
        rows = [{"arm": "e1", "S": 1, "batch": t, "set": "test", "query": q, "budget": b, "ids": ids, "recall30_g1": 30, "k_eff": 30,
                 "scored_total": b + 30, "shard_scored": [b + 30], "index_scored": [b], "executor_scored": [30],
                 "shard_server_ns": [int(ns * (factor if s == "on" else 1))]} for (t, b, q), ns in base.items()]
        if damage and s == "on":
            damage(rows)
        models = [{"model_sha256": f"m{i}" if s == "off" or i != 3 else "x"} for i in range(21 if s == "off" else 22)]
        opts = [f"{o}=true" for o in ("recycle_drained_buffer", "recycle_buffer_anchors", "recycle_metadata")] if s == "on" else []
        opts += ["recycle_postings=true"]
        out |= {f"config-{s}.json": json.dumps({"arm": "e1", "metric": "cosine", "set": "test", "threads": 1, "last_batch": 20,
                                                "eval_batches": list(R.BATCHES), "query_start": 0, "query_end": R.NQ, "grid": grid,
                                                "page_reuse": s == "on"}),
                f"{s}/gates.json": json.dumps({"arm": "e1", "S": 1, "pass": True}),
                f"{s}/oracle.jsonl": jl({"batch": t, "query": q, "ties": ids, "independent_agrees": True} for t in R.BATCHES for q in range(R.NQ)),
                f"{s}/rows.jsonl": jl(rows),
                f"{s}/batches.jsonl": jl({"batch": t, "live_sha256_u32le": f"l{t}",
                                          "shards": [{"publications": models[t:t + 1] if t < 20 else models[20:]}]} for t in range(21)),
                f"{s}/census.json": json.dumps({"options": opts, "index_bytes": 1000 if s == "off" else 750,
                                                "census": {"unclassified_unreachable_pages": 9 if s == "off" else 0, "reusable_pages": 4}})}
    return out


def load(tmp_path, **kw):
    sha = write(tmp_path, pair_files(**kw))
    return R.load_pair(({"workload": "W1", "arm": "e1", "order": "off-on", "sha256sums_sha256": sha}, str(tmp_path), None))[1]


def test_planted_ratio_models_and_sizes(tmp_path):
    d = load(tmp_path, factor=1.02)
    c = R.cell((("W1", "e1"), {o: d for o in R.ORDERS}, 200))
    assert c["latency_ratio"] == pytest.approx(1.02, abs=1e-5) and c["decision"] == "within tolerance"
    o = c["orders"]["off-on"]
    assert (o["rows"], o["identical_all"], o["differing_models"], o["publications"]) == (6000, 6000, [3, 21], {"off": 21, "on": 22})
    assert o["index_ratio"] == 0.75 and o["unreachable_pages"] == {"off": 9, "on": 0}
    assert R.cell((("W1", "e1"), {o: load(tmp_path, factor=1.2) for o in R.ORDERS}, 50))["decision"] == "author decides"


def test_bootstrap_matches_a_plain_loop(tmp_path):
    rng = np.random.default_rng(3)
    orders = [{s: {t: rng.integers(10**6, 3 * 10**6, (5, R.NQ)) for t in R.BATCHES} for s in R.SETTINGS} for _ in range(2)]
    got = R.bootstrap(orders, 20)
    g, want = np.random.default_rng(R.SEED), []
    for _ in range(20):
        logs = []
        for t in R.BATCHES:
            i = g.integers(0, R.NQ, R.NQ)
            for o in orders:
                for b in range(5):
                    m = [sorted(o[s][t][b][i])[125] for s in ("on", "off")]
                    logs.append(np.log(m[0] / m[1]))
        want.append(np.exp(sum(logs) / 40))
    assert got[1] == pytest.approx(list(np.percentile(want, [2.5, 97.5])), rel=1e-12)


@pytest.mark.parametrize("damage", [lambda r: r.pop(), lambda r: r.append(copy.deepcopy(r[0])), lambda r: r[0].update(recall30_g1=29),
                                    lambda r: r[0].update(scored_total=1), lambda r: r[0].update(shard_server_ns=[0])])
def test_damaged_rows_are_rejected(tmp_path, damage):
    with pytest.raises(ValueError):
        load(tmp_path, damage=damage)


def test_changed_file_is_rejected(tmp_path):
    sha = write(tmp_path, pair_files())
    (tmp_path / "on/gates.json").write_text('{"arm": "e1", "S": 1, "pass": true }')
    with pytest.raises(ValueError):
        R.load_pair(({"workload": "W1", "arm": "e1", "order": "off-on", "sha256sums_sha256": sha}, str(tmp_path), None))


def test_caps_published_before_the_run():
    assert [R.cap(4252149050, d) // R.MIB for d in (1, 2, 4)] == [4459, 2432, 1418]
    assert [R.cap(4816176442, d) // R.MIB for d in (1, 2, 4)] == [4997, 2701, 1552]


def test_b2_order_statistics_and_released(tmp_path):
    F, limit = 4252149050, 4459 * R.MIB
    rows = [{"arm": "e1", "pass": p, "query": q, "knob": 28000, "recall30_g1": 27, "build_recall30_g1": 27, "consistent": True,
             "scored": 100, "client_ns": (q * 7 % 1000 + 1) * 10**6} for p in (1, 2, 3) for q in range(1000)]
    passes = [{"pass": p, "mean_recall": 0.9, "p50_client_ms": 501.0, "p95_client_ms": 951.0, "server_read_bytes": 1,
               "server_major_faults": 2, "cgroup_peak": {"charged": 3}} for p in (1, 2, 3)]
    host = {"limit_verified": True, "requested_bytes": limit, "observation": {
        "memory_limit_bytes": limit, "memory_plus_swap_limit_bytes": limit, "peak_charged_bytes": 5}}
    files = {"cgroup-host.json": json.dumps(host), "eval/gate.json": '{"pass": true, "inconsistent_rows": 0}', "eval/rows.jsonl": jl(rows),
             "eval/passes.json": json.dumps({"arm": "e1", "knob": 28000, "batch": 20, "cgroup_limit_bytes": limit, "passes": passes})}
    e = {"arm": "e1", "f": "1/1", "F": F, "knob": 28000, "limit": limit, "sha256sums_sha256": write(tmp_path, files)}
    out = R.evaluation(e, str(tmp_path), None, {("e1", 1, p): p for p in (1, 2, 3)})
    assert [(v["p50_ms"], v["p95_ms"], v["released"]) for v in out] == [(501.0, 951.0, p) for p in (1, 2, 3)]
    with pytest.raises(ValueError):
        R.evaluation(dict(e, limit=limit + R.MIB), str(tmp_path), None, {})
