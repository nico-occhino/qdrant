"""Tests for a10_3_make_inputs.py on synthetic job directories.    python3 -I test_a10_3_make_inputs.py"""
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import a10_3_make_inputs as M  # noqa: E402

SUFFIX = ".pbs-m1.example"


def job(a10, arm, s, num, queries=None, passed=True, end="complete", models=None):
    q = f"-q{queries[0]}-{queries[1]}" if queries else ""
    d = Path(a10) / "a10_3" / f"a10-3-{arm}-S{s}{q}-{num}{SUFFIX}"
    (d / "run").mkdir(parents=True)
    (d / "gates.json").write_text(json.dumps({"pass": passed}))
    if end == "complete":
        (d / "COMPLETE.json").write_text("{}")
    else:
        (d / "FAILED.json").write_text(json.dumps({"phase": end, "exit": 1}))
    models = models or ["AMD EPYC 9554 64-Core Processor"] * s
    (d / "hardware.txt").write_text("".join(f"host{i}\nModel name:  {m}\nCPU(s): 128\n" for i, m in enumerate(models)))
    return num


def full(a10):
    jobs = [job(a10, "DLI-best", 1, 100 + i, (125 * i, 125 * i + 125)) for i in range(8)]
    for s, base in ((2, 200), (4, 300)):
        jobs += [job(a10, "DLI-best", s, base + i, (250 * i, 250 * i + 250)) for i in range(4)]
    jobs += [job(a10, "HNSW", s, 400 + s, end="persist" if s < 4 else "complete") for s in (1, 2, 4)]
    return [str(j) for j in jobs]


def expect_error(fn, text):
    try:
        fn()
    except ValueError as e:
        assert text in str(e), (text, str(e))
        return
    raise AssertionError(f"no error containing {text!r}")


def test_full_design():
    with tempfile.TemporaryDirectory() as root:
        a10 = f"{root}/a10"
        out = M.make(a10, full(a10), root)
        assert len(out["runs"]) == 19 and "partial" not in out
        assert all(r["path"].startswith("$ROOT/a10/a10_3/") and r["path"].endswith("/run") for r in out["runs"])
        hnsw1 = [r for r in out["runs"] if r["arm"] == "HNSW" and r["S"] == 1][0]
        assert hnsw1["completion"] == "persist cleanup fault" and "queries" not in hnsw1
        assert hnsw1["job"] == f"401{SUFFIX}" and hnsw1["admission"] == M.ADMITTED
        assert [r["queries"] for r in out["runs"] if r["S"] == 1 and r["arm"] == "DLI-best"][:2] == ["0:125", "125:250"]


def test_rejections():
    with tempfile.TemporaryDirectory() as root:
        a10 = f"{root}/a10"
        jobs = full(a10)
        expect_error(lambda: M.make(a10, jobs[:-1], root), "no admitted job")
        assert len(M.make(a10, jobs[:-1], root, partial=True)["runs"]) == 18
        expect_error(lambda: M.make(a10, jobs[1:], root, partial=True), "do not partition")
        expect_error(lambda: M.make(a10, jobs + [jobs[0]], root), "listed twice")
        bad = str(job(a10, "HNSW", 2, 900, passed=False))
        expect_error(lambda: M.make(a10, [bad], root, partial=True), "not passed")
        run_fail = str(job(a10, "HNSW", 2, 901, end="run"))
        expect_error(lambda: M.make(a10, [run_fail], root, partial=True), "persist-phase")
        mixed = str(job(a10, "HNSW", 2, 902, models=["AMD EPYC 9554", "AMD EPYC 9555"]))
        expect_error(lambda: M.make(a10, [mixed], root, partial=True), "hardware.txt")
        short = str(job(a10, "HNSW", 4, 903, models=["AMD EPYC 9554"] * 3))
        expect_error(lambda: M.make(a10, [short], root, partial=True), "hardware.txt")
        expect_error(lambda: M.make(a10, ["999"], root, partial=True), "expected one directory")
        over = str(job(a10, "DLI-best", 2, 904, (0, 1250)))
        expect_error(lambda: M.make(a10, [over], root, partial=True), "end at 1250")


def test_cli_design():
    with tempfile.TemporaryDirectory() as root:
        a10 = f"{root}/a10"
        jobs = [job(a10, arm, s, 700 + 10 * i + s) for i, arm in enumerate(("CLI", "C-CLI")) for s in (1, 2, 4)]
        out = M.make(a10, jobs, root, design=M.DESIGN_CLI)
        assert len(out["runs"]) == 6 and {r["arm"] for r in out["runs"]} == {"CLI", "C-CLI"}
        expect_error(lambda: M.make(a10, jobs, root), "no admitted job")  # the A10.3 design wants DLI-best and HNSW


if __name__ == "__main__":
    test_full_design()
    test_rejections()
    test_cli_design()
    print("ok 3")
