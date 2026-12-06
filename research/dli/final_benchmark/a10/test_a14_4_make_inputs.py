"""Tests for a14_4_make_inputs.py on synthetic job directories.    python3 -I test_a14_4_make_inputs.py"""
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import a14_4_make_inputs as M  # noqa: E402


def job(a10, wl, arm, s, num, q=None, passed=True, complete=True):
    tag = f"-q{q[0]}-{q[1]}" if q else ""
    d = Path(a10) / "results" / f"a10f-{wl}-{arm}-s{s}{tag}-{num}.pbs-m1.example"
    (d / "run").mkdir(parents=True)
    (d / "gates.json").write_text(json.dumps({"pass": passed}))
    if complete:
        (d / "COMPLETE.json").write_text("{}")
    return str(num)


def full(a10):
    jobs, n = [], 100
    for arm in M.ARMS:
        for s in M.IND["W1"]:
            for q in ((0, 500), (500, 1000)):
                n += 1
                jobs.append(job(a10, "W1", arm, s, n, q))
        for s in M.IND["W2"]:
            n += 1
            jobs.append(job(a10, "W2", arm, s, n))
    return jobs


def expect(fn, text):
    try:
        fn()
    except ValueError as e:
        assert text in str(e), (text, str(e))
        return
    raise AssertionError(f"no error with {text!r}")


def test_design_and_rejections():
    with tempfile.TemporaryDirectory() as root:
        a10 = f"{root}/a10"
        jobs = full(a10)
        out = M.make(a10, root, jobs)
        assert len(out["runs"]) == 34
        r = out["runs"][0]
        assert r["path"].startswith("$ROOT/a10/results/") and r["admission"] == M.ADMITTED and r["set"].startswith("test_ind_")
        expect(lambda: M.make(a10, root, jobs[1:]), "do not partition")
        expect(lambda: M.make(a10, root, jobs[:-1]), "no admitted job")
        expect(lambda: M.make(a10, root, jobs + [jobs[0]]), "listed twice")
        bad = job(a10, "W2", "CLI", "1", 900, passed=False)
        expect(lambda: M.make(a10, root, [bad]), "gates not passed")
        inc = job(a10, "W2", "CLI", "1", 901, complete=False)
        expect(lambda: M.make(a10, root, [inc]), "no COMPLETE.json")


if __name__ == "__main__":
    test_design_and_rejections()
    print("ok 1")
