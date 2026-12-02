"""Tests for a10_gates.py on a synthetic two-batch run.    python3 -I test_a10_gates.py"""
import copy
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import a10_gates as G  # noqa: E402

BUDGETS = [1000, 5000, 2_000_000]


def make(root, k_effs, exhaustive_hits=None, indexed=("r", "rc"), timed_keff=True):
    plan = {"seed": 20261201, "batches": []}
    run = root / "run"
    run.mkdir()
    log = []
    for b, k in enumerate(k_effs):
        plan["batches"].append({"index": b, "live_count": 10 + b, "live_sha256": f"h{b}",
                                "sets": {"s": {"n": 3, "k_eff": k, "filter": {"key": "r", "lt": 5}}}})
        log.append({"batch": b, "live": 10 + b, "live_sha256": f"h{b}",
                    "segments": [{"uuid": "x", "indexed_payload": list(indexed)}]})
        d = run / f"batch_{b:02d}"
        d.mkdir()
        rows = []
        for qi in range(3):
            for i, budget in enumerate(BUDGETS):
                hits = min(k, [k // 3, (2 * k) // 3, k][i])
                if i == 2 and exhaustive_hits is not None:
                    hits = exhaustive_hits
                rows.append({"set": "s", "query": qi, "policy": "mdn_code", "budget": budget, "k_eff": k,
                             "recall30_g1": hits, "scored_total": budget // 10, "elapsed_ns": 1000 * (i + 1)})
        (d / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        timed = rows if timed_keff else [{k: v for k, v in r.items() if k != "k_eff"} for r in rows]
        (d / "timed_rows.jsonl").write_text("\n".join(json.dumps(r) for r in timed) + "\n")
    (run / "batches.jsonl").write_text("\n".join(json.dumps(x) for x in log) + "\n")
    (root / "plan.json").write_text(json.dumps(plan))
    return run, root / "plan.json"


def check(k_effs, **kw):
    with tempfile.TemporaryDirectory() as t:
        run, plan = make(Path(t), k_effs, **kw)
        return G.gates(run, plan, "W1", "E1", ["s"])


def test_pass_and_keff_normalisation():
    g = check([12, 30])
    assert g["pass"], g
    assert g["known_answer_min"] == 1.0 and g["a10_known_answer_checked"] == 6
    data = None
    with tempfile.TemporaryDirectory() as t:
        run, _ = make(Path(t), [12, 30])
        data = G.load_rows_keff(run, "rows.jsonl", "mdn_code", "s")
    assert data[0]["k_eff"] == 12 and abs(data[0]["recall"][0, 0] - 4 / 12) < 1e-12


def test_timed_rows_without_k_eff_use_the_plan():
    # The harness writes k_eff into rows.jsonl only; timed recall must still be normalised by the plan's k_eff.
    g = check([12, 30], timed_keff=False)
    assert g["pass"] and g["timed_mismatches"] == 0, g


def _drop(root, extra_lo, extra_hi, selectivity=0.01):
    """A one-batch run whose work drops from budget 1000 to 5000 for every query; returns the gates."""
    run, plan_path = make(root, [30])
    plan = json.loads(plan_path.read_text())
    plan["batches"][0]["sets"]["s"]["selectivity"] = selectivity
    plan_path.write_text(json.dumps(plan))
    f = run / "batch_00" / "rows.jsonl"
    rows = [json.loads(x) for x in f.read_text().splitlines()]
    for r in rows:
        if r["budget"] == 1000:
            r.update(scored_total=900, **extra_lo)
        elif r["budget"] == 5000:
            r.update(scored_total=300, **extra_hi)
    f.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return G.gates(run, plan_path, "W1", "E1", ["s"])


def test_a10_8_filtered_transitions():
    route = lambda exact, widenings: {"filtered_route": {"exact_members": exact, "widenings": widenings,
                                                         "routed_members": 1, "surviving": 0}}
    with tempfile.TemporaryDirectory() as t:  # plan switch: more exact members per step at the higher knob
        g = _drop(Path(t), route(0, 0), route(2, 0))
        assert g["monotone_work"] and g["pass"], g
        assert g["filtered_transition_points"][0]["queries"] == {"plan_switch": 3}
    with tempfile.TemporaryDirectory() as t:  # widening restart at the lower knob
        g = _drop(Path(t), route(0, 2), route(0, 0))
        assert g["monotone_work"] and g["filtered_transition_points"][0]["queries"] == {"widening_restart": 3}, g
    with tempfile.TemporaryDirectory() as t:  # S-LMI fields
        g = _drop(Path(t), {"filtered_exact_plans": 0, "widened": 0}, {"filtered_exact_plans": 1, "widened": 0})
        assert g["monotone_work"], g
    with tempfile.TemporaryDirectory() as t:  # neither: still fails
        g = _drop(Path(t), route(1, 0), route(1, 0))
        assert not g["monotone_work"] and not g["pass"] and g["non_monotone_points"][0]["unexplained_queries"] == 3
    with tempfile.TemporaryDirectory() as t:  # s = 1 keeps the primary rule
        g = _drop(Path(t), route(0, 2), route(0, 0), selectivity=1)
        assert not g["monotone_work"] and not g["filtered_transition_points"], g


def test_zero_matches_dropped_not_failed():
    g = check([0, 30])
    assert g["pass"], g
    with tempfile.TemporaryDirectory() as t:
        run, _ = make(Path(t), [0, 30])
        assert sorted(G.load_rows_keff(run, "rows.jsonl", "mdn_code", "s")) == [1]


def test_failures():
    g = check([12, 30], exhaustive_hits=11)
    assert not g["pass"] and not g["a10_known_answer"] and g["a10_known_answer_failures"] > 0
    g = check([12, 30], indexed=("r",))
    assert not g["pass"] and not g["a10_payload_indexed"]


if __name__ == "__main__":
    for fn in (test_pass_and_keff_normalisation, test_timed_rows_without_k_eff_use_the_plan,
               test_a10_8_filtered_transitions, test_zero_matches_dropped_not_failed, test_failures):
        fn()
        print("ok", fn.__name__)
