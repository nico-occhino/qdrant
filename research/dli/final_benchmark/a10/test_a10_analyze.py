"""Tests for a10_analyze.py on synthetic runs.    python3 -I test_a10_analyze.py"""
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import a10_analyze as Z  # noqa: E402

BUDGETS = [100, 200, 400, 800]


def write_arm(root, wl, arm, sets, plan, work_scale, keff_fn):
    run = root / f"{wl}-{arm}" / "run"
    for meta in plan["batches"]:
        b = meta["index"]
        d = run / f"batch_{b:02d}"
        d.mkdir(parents=True)
        rows = []
        for st in sets:
            k = keff_fn(st, b)
            for q in range(5):
                for i, budget in enumerate(BUDGETS):
                    hits = min(k, [k // 2, (3 * k) // 4, (19 * k) // 20, k][i])
                    rows.append({"set": st, "query": q, "policy": Z.POLICY[arm], "budget": budget, "k_eff": k,
                                 "recall30_g1": hits, "scored_total": budget * work_scale, "elapsed_ns": 1000 * work_scale})
        (d / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        (d / "timed_rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return str(run).replace(str(root), "$ROOT")


def plans(keff_fn):
    out = {}
    for wl in ("W1", "W2"):
        sets = [Z.set_name("ind", s) for s in Z.IND[wl]] + [Z.set_name("cor", s) for s in Z.COR.get(wl, [])]
        out[wl] = {"batches": [{"index": b, "sets": {st: {"k_eff": keff_fn(st, b)} for st in sets}} for b in range(4)]}
    return out


def build(root, keff_fn):
    p = plans(keff_fn)
    runs = []
    scale = {"E1": 3, "DLI-best": 2, "HNSW": 1, "S-LMI4": 4}
    for wl in ("W1", "W2"):
        sets = list(p[wl]["batches"][0]["sets"])
        for arm in Z.POLICY:
            runs.append({"workload": wl, "arm": arm, "sets": sets, "admission": "A10.8 gates passed",
                         "path": write_arm(root, wl, arm, sets, p[wl], scale[arm], keff_fn)})
    return {"runs": runs}, p


def test_families_and_keff():
    # k_eff 12 for the most selective set in batch 1, 0 (no match) in batch 2; 30 elsewhere.
    def keff(st, b):
        if st == "test_ind_0.003":
            return {1: 12, 2: 0}.get(b, 30)
        return 30
    with tempfile.TemporaryDirectory() as t:
        inputs, p = build(Path(t), keff)
        comps = Z.analyze(inputs, t, p, ["W1", "W2"], resamples=50, log=lambda *a, **k: None)
    fam = {}
    for c in comps:
        fam[c["family"]] = fam.get(c["family"], 0) + 1
    assert fam == {"F-A": 11, "F-B": 44, "correlated": 10}, fam
    # DLI-best scores 2/3 of E1 at every budget, with identical recall curves: R = 2/3 exactly.
    a = [c for c in comps if c["family"] == "F-A"]
    assert all(abs(c["R"] - 2 / 3) < 1e-12 for c in a), [c["R"] for c in a]
    assert all(c["decision"] == "supported" for c in a)
    # k_eff: with k = 12, 19*12//20 = 11 hits = 0.917 >= 0.90 at budget 400, so the crossing is the same as with 30.
    sel = [c for c in a if c["set"] == "test_ind_0.003" and c["workload"] == "W1"][0]
    assert sel["per_batch"].keys() == {"1", "3"}, sel["per_batch"].keys()  # batch 0 not eligible, batch 2 dropped
    cor = [c for c in comps if c["family"] == "correlated"]
    assert all(c["decision"] == Z.EXPLORATORY and c["family_size"] is None for c in cor)
    b = [c for c in comps if c["family"] == "F-B" and c["Y"] == "HNSW" and c["metric"] == "work"]
    assert all(c["decision"] == "worse" for c in b)  # 2x HNSW's work


def test_two_runs_for_one_set_refused():
    with tempfile.TemporaryDirectory() as t:
        inputs, p = build(Path(t), lambda st, b: 30)
        inputs["runs"].append(dict(inputs["runs"][0]))
        try:
            Z.analyze(inputs, t, p, ["W1"], resamples=10, log=lambda *a, **k: None)
            raise AssertionError("duplicate set must be refused")
        except AssertionError as e:
            assert "two admitted runs" in str(e), e
        inputs["runs"].pop()
        inputs["runs"][0]["admission"] = "failed"
        try:
            Z.analyze(inputs, t, p, ["W1"], resamples=10, log=lambda *a, **k: None)
            raise AssertionError("a run without A10.8 admission must be refused")
        except AssertionError as e:
            assert "failed" in str(e), e


if __name__ == "__main__":
    for f in (test_families_and_keff, test_two_runs_for_one_set_refused):
        f()
        print("ok", f.__name__)
