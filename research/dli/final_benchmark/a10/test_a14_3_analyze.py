"""Tests for a14_3_analyze.py on synthetic runs.    python3 -I test_a14_3_analyze.py"""
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import a14_3_analyze as Z  # noqa: E402
from test_a10_3_analyze import entry, write  # noqa: E402


def runs_for(root, cpu_cli):
    cli, hnsw = [], []
    for arm, base in (("CLI", 4), ("C-CLI", 2)):
        for s, f in ((1, 1), (2, 2), (4, 3)):
            e = entry(write(root, f"{arm}-{s}", arm, base * f), arm, s)
            e["cpu"] = cpu_cli
            cli.append(e)
    for s, f in ((1, 1), (2, 2), (4, 3)):
        e = entry(write(root, f"HNSW-{s}", "HNSW", f), "HNSW", s)
        e["cpu"] = Z.A10_3_CPU
        hnsw.append(e)
    return {"runs": cli}, {"runs": hnsw}


def test_family_d_cli():
    quiet = lambda *_, **__: None
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        out = Z.analyze(*runs_for(root, Z.A10_3_CPU), str(root), resamples=200, log=quiet)
    comps = out["comparisons"]
    assert len(comps) == 16 and out["family_size"] == 16
    by = {(c["X"], c["Y"], c["metric"]): c for c in comps}
    r = by[("CLI S=2", "CLI S=1", "work")]
    assert abs(r["R"] - 2.0) < 1e-12 and r["decision"] == "worse", r
    r = by[("C-CLI S=4", "HNSW S=4", "work")]
    assert abs(r["R"] - 2.0) < 1e-12, r            # C-CLI scale 2*3 against HNSW 1*3
    assert all(c["decision"] != Z.CPU_DESCRIPTIVE for c in comps)
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        out = Z.analyze(*runs_for(root, "AMD EPYC 9554 64-Core Processor"), str(root), resamples=200, log=quiet)
    lat_hnsw = [c for c in out["comparisons"] if c["metric"] == "latency" and c["Y"].startswith("HNSW")]
    assert len(lat_hnsw) == 4 and all(c["decision"] == Z.CPU_DESCRIPTIVE and "decision_rule" in c for c in lat_hnsw)
    others = [c for c in out["comparisons"] if c not in lat_hnsw]
    assert all(c["decision"] != Z.CPU_DESCRIPTIVE for c in others)


def test_missing_s_not_run():
    quiet = lambda *_, **__: None
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        cli, hnsw = runs_for(root, Z.A10_3_CPU)
        cli["runs"] = [e for e in cli["runs"] if not (e["arm"] == "CLI" and e["S"] == 4)]
        out = Z.analyze(cli, hnsw, str(root), resamples=200, log=quiet)
    assert sum(c["decision"] == "not run" for c in out["comparisons"]) == 4  # CLI S=4: 2 comparisons x 2 metrics


if __name__ == "__main__":
    test_family_d_cli()
    test_missing_s_not_run()
    print("ok 2")
