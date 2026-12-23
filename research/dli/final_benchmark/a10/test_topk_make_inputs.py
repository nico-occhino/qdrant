"""Tests of topk_make_inputs.py on synthetic job directories."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import topk_make_inputs as T  # noqa: E402
from a10_3_make_inputs import check_cover  # noqa: E402


def fake(topk):
    for es in T.planned():
        for e in es:
            d = Path(e["path"].replace("$TOPK", str(topk))).parent
            d.mkdir(parents=True)
            (d / "COMPLETE.json").write_text(json.dumps({"job": e["job"], "commit": T.COMMIT}))
            (d / "gates.json").write_text('{"pass": true}')
            (d / "setting-check.txt").write_text("materialize_topk true\n")
            (d / "hardware.txt").write_text("Model name:   AMD EPYC X\n" * e.get("S", 1))


def refuses(f):
    try:
        f()
    except ValueError:
        return True
    return False


def covers(runs):
    spans = sorted(tuple(map(int, r.get("queries", "0:1000").split(":"))) for r in runs)
    return spans[0][0] == 0 and spans[-1][1] == 1000 and all(a[1] == b[0] for a, b in zip(spans, spans[1:]))


plan = T.build()
for new, old in (("a11_inputs_topk.json", "a11_inputs.json"), ("a10_3_inputs_topk.json", "a10_3_inputs.json")):
    was = json.loads((HERE / old).read_text())["runs"]
    now = plan[new]["runs"]
    assert [r for r in now if r["arm"] != "DLI-best"] == [r for r in was if r["arm"] != "DLI-best"]
    key = lambda r: (r.get("workload"), r.get("S"), r.get("queries"))  # noqa: E731
    assert sorted(map(str, map(key, now))) == sorted(map(str, map(key, was))), "same cells and query ranges as before"
    assert not {r["job"] for r in now if r["arm"] == "DLI-best"} & {r["job"] for r in was}
assert len({e["job"] for es in T.planned() for e in es}) == 20
assert covers([r for r in T.planned()[0] if r["workload"] == "W1"])
print("planned lists: OK")

with tempfile.TemporaryDirectory() as t:
    fake(t)
    done = T.build(t)
    assert all("gates passed" in r["admission"] for s in done.values() for r in s["runs"])
    check_cover(done["a10_3_inputs_topk.json"]["runs"], partial=False)
    lst = Path(t) / "l.json"
    lst.write_text(json.dumps(done["a11_inputs_topk.json"]))
    run = lambda src, out: subprocess.run([sys.executable, "-I", str(HERE / "topk_make_inputs.py"), "resolve", "--in",  # noqa: E731
                                           str(src), "--topk", t, "--out", str(out)], capture_output=True).returncode
    assert run(lst, Path(t) / "r.json") == 0 and "$TOPK" not in (Path(t) / "r.json").read_text()
    lst.write_text(json.dumps(plan["a11_inputs_topk.json"]))
    assert run(lst, Path(t) / "r2.json") != 0, "a pending list must be refused"
    d = Path(T.planned()[1][9]["path"].replace("$TOPK", t)).parent     # an S = 2 part
    for name, bad in (("setting-check.txt", "materialize_topk false\n"), ("gates.json", '{"pass": false}'),
                      ("hardware.txt", "Model name: A\nModel name: B\n"),
                      ("COMPLETE.json", json.dumps({"job": T.planned()[1][9]["job"], "commit": "0" * 40}))):
        good = (d / name).read_text()
        (d / name).write_text(bad)
        assert refuses(lambda: T.build(t)), name
        (d / name).write_text(good)
    (d / "FAILED.json").write_text("{}")
    assert refuses(lambda: T.build(t)), "a failed run"
    # 2026-12-23: one study can be finalized while the other is incomplete, and only that one.
    one = T.build(t, "a11")
    assert list(one) == ["a11_inputs_topk.json"] and one["a11_inputs_topk.json"] == done["a11_inputs_topk.json"]
    assert refuses(lambda: T.build(t, "a10_3")), "the incomplete study is still refused"
print("finalize, resolve and refusals: OK")
