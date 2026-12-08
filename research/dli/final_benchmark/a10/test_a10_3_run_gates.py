"""Tests for a10_3_run_gates.py on synthetic driver output.    python3 -I test_a10_3_run_gates.py"""
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import a10_3_run_gates as G  # noqa: E402

NQ = 4


def plan(batches=2):
    return {"batches": [{"index": b, "live_count": 100, "live_sha256": f"h{b}", "sets": {"test": {"n": NQ}}}
                        for b in range(batches)]}


def write(root, arm, queries=range(NQ), known=30, zero=False, fallback=None, drop_timed=False):
    run = Path(root) / arm
    knobs = [10, 20] if arm == "DLI-best" else [30, 64]
    log = []
    for b in range(2):
        d = run / f"batch_{b:02d}"
        d.mkdir(parents=True)
        rows = []
        for q in queries:
            for i, k in enumerate(knobs):
                g1 = known if (arm == "DLI-best" and i == len(knobs) - 1) else 20
                rows.append({"set": "test", "query": q, "policy": G.POLICY[arm], "budget": k, "recall30_g1": g1,
                             "scored_total": 0 if zero else k})
            if arm == "HNSW":
                rows.append({"set": "test", "query": q, "policy": G.EXACT[arm], "budget": 0, "recall30_g1": known,
                             "scored_total": 100})
        (d / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        timed = rows[:-1] if drop_timed else rows
        (d / "timed_rows.jsonl").write_text("\n".join(json.dumps(r) for r in timed) + "\n")
        log.append({"batch": b, "live": 100, "live_sha256": f"h{b}", "fallbacks": fallback or {}})
    (run / "batches.jsonl").write_text("\n".join(json.dumps(x) for x in log) + "\n")
    return run


def test_pass_and_failures():
    with tempfile.TemporaryDirectory() as t:
        for arm in ("DLI-best", "HNSW"):
            assert G.gates(write(Path(t) / "ok", arm), plan(), arm)["pass"], arm
        g = G.gates(write(Path(t) / "known", "HNSW", known=29), plan(), "HNSW")
        assert not g["known_answer"] and not g["pass"]
        g = G.gates(write(Path(t) / "zero", "HNSW", zero=True), plan(), "HNSW")
        assert not g["work_recorded"] and g["zero_work_rows"] > 0
        g = G.gates(write(Path(t) / "route", "DLI-best", fallback={"topology": 1}), plan(), "DLI-best")
        assert not g["route"]
        assert G.gates(write(Path(t) / "nb", "DLI-best", fallback={"no_learned_member": 3}), plan(), "DLI-best")["pass"]
        g = G.gates(write(Path(t) / "timed", "DLI-best", drop_timed=True), plan(), "DLI-best")
        assert not g["completeness"]


def test_query_range():
    with tempfile.TemporaryDirectory() as t:
        run = write(Path(t) / "part", "DLI-best", queries=range(2, 4))
        assert G.gates(run, plan(), "DLI-best", queries=(2, 4))["pass"]
        assert not G.gates(run, plan(), "DLI-best", queries=(0, 4))["completeness"]


if __name__ == "__main__":
    test_pass_and_failures()
    test_query_range()
    print("ok 2")


def test_batch_ranges():
    """2026-12-08: a part cut short (batches 0..k-1 logged and evaluated) and a resumed part (batches 0..k-1 replayed and
    logged without rows, k..end evaluated) each pass on their own range; rows outside the range fail."""
    import shutil
    with tempfile.TemporaryDirectory() as root:
        p3 = plan(3)
        run = write(root, "DLI-best")                     # batches 0 and 1 evaluated, log of 2 batches
        assert not G.gates(run, p3, "DLI-best")["pass"]   # the whole 3-batch plan: batch 2 missing
        cut = G.gates(run, p3, "DLI-best", batches=(0, 2))
        assert cut["pass"] and cut["evaluated_batches"] == [0, 2]
        # resumed part: replays 0..1 (logged), evaluates batch 2
        res = Path(root) / "resumed"
        shutil.copytree(run, res)
        shutil.rmtree(res / "batch_00")
        shutil.rmtree(res / "batch_01")
        shutil.copytree(run / "batch_01", res / "batch_02")
        log = [json.loads(l) for l in open(run / "batches.jsonl")]
        log.append({"batch": 2, "live": 100, "live_sha256": "h2", "fallbacks": {}})
        (res / "batches.jsonl").write_text("\n".join(json.dumps(x) for x in log) + "\n")
        assert G.gates(res, p3, "DLI-best", batches=(2, 3))["pass"]
        shutil.copytree(run / "batch_00", res / "batch_00")  # a row in a replayed batch is an error
        bad = G.gates(res, p3, "DLI-best", batches=(2, 3))
        assert not bad["pass"] and [0, "rows outside the evaluated range"] in bad["missing"]


def test_incomplete_last_batch():
    """A run killed during batch k has rows for batch k but logs only 0..k-1: gating 0..k passes and records k."""
    with tempfile.TemporaryDirectory() as root:
        run = write(root, "DLI-best")                     # batches 0, 1 evaluated and logged
        log = [json.loads(l) for l in open(run / "batches.jsonl")][:1]
        (run / "batches.jsonl").write_text(json.dumps(log[0]) + "\n")   # killed during batch 1: not logged
        g = G.gates(run, plan(2), "DLI-best", batches=(0, 1))
        assert g["pass"] and g["incomplete_batch_excluded"] == 1
