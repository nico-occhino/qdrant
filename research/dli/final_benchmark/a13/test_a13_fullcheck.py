"""Known-answer tests of a13_fullcheck.py on hand-made files. Run: python3 -I test_a13_fullcheck.py"""
import copy
import json
import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a13_fullcheck as C

N, LIVE, P = 4, 100, "proportional_native"
PLAN = {"batches": [{"live_count": LIVE, "sets": {"test": {"n": N, "gold": "g", "tie": "t", "tie_offsets": "o"}}}]}
TOPO = {"total_live": LIVE, "members": [{"uuid": "a", "level": 1, "live": LIVE, "bucket_sizes": [60, 40]}]}


def row(policy, budget, q, scored, g1=30, unselected=0):
    return {"set": "test", "query": q, "policy": policy, "budget": budget, "scored_total": scored, "recall30_g1": g1,
            "miss_bucket_unselected": unselected, "miss_plain_unselected": 0, "elapsed_ns": budget + q}


def write(d, rs, topo=TOPO):
    d.mkdir(parents=True)
    (d / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
    (d / "topology.json").write_text(json.dumps(topo))
    return d


with tempfile.TemporaryDirectory() as tmp:
    tmp, i = Path(tmp), 0
    window = [row(P, b, q, b + 5, 29, 1) for b in (10, 50) for q in range(N)]
    replay = [{**row(P, 50, q, 55, 29, 1), "elapsed_ns": 7} for q in range(N)] + [row(P, 200, q, LIVE) for q in range(N)]
    control = [row(p, b, q, b + 5) for p in (P, "proportional") for b in (10, 50) for q in range(N)]
    ref = write(tmp / "ref", window)

    def verdict(rs=replay, topo=TOPO, ctl=control):
        global i
        i += 1
        r = C.full(write(tmp / f"r{i}", rs, topo), ref, PLAN, 0, P, write(tmp / f"c{i}", ctl) if ctl else None)
        return r["pass"], [k for k, v in r["checks"].items() if not v]

    def edit(rs, j, **kw):
        rs = copy.deepcopy(rs)
        rs[j].update(kw)
        return rs

    assert verdict() == (True, []) and verdict(ctl=None) == (True, [])
    assert verdict(edit(replay, 7, scored_total=99))[1] == ["every query scored every live point"]
    assert verdict(edit(replay, 7, recall30_g1=29))[1] == ["known answer >= 0.999 at full search"]
    assert verdict(edit(replay, 0, recall30_g1=28))[1] == ["window's last-budget rows reproduced"]
    assert not verdict(replay[:-1])[0] and not verdict(replay[1:])[0]
    assert verdict([{**r, "budget": 150} if r["budget"] == 200 else r for r in replay])[1] == ["budget at least twice the live count"]
    other = {**TOPO, "members": [{**TOPO["members"][0], "bucket_sizes": [61, 39]}]}
    assert verdict(topo=other)[1] == ["topology equals the window's"]
    for bad in (edit(control, -1, scored_total=54), control[:-1], control[: len(control) // 2]):
        assert verdict(ctl=bad)[1] == ["native equals control in every row (gate 5)"]

    # attribution: query 0 has one source-gold id outside its tie set, the others none
    gold = [list(range(q * 100 + 1, q * 100 + 31)) for q in range(N)]
    ties = [[999] + gold[0][1:]] + gold[1:]
    u64 = lambda v: struct.pack(f"<{len(v)}Q", *v)
    (tmp / "g").write_bytes(u64(sum(gold, [])))
    (tmp / "t").write_bytes(u64(sum(ties, [])))
    (tmp / "o").write_bytes(u64([30 * q for q in range(N + 1)]))
    att = lambda name, rs: C.attribution(write(tmp / name, rs), PLAN, tmp, 0, P)
    assert att("a0", window)["pass"]
    ok = att("a1", [row(P, 10, 0, 15, 29, 0)] + [row(P, 10, q, 15) for q in range(1, N)])
    assert ok["pass"] and ok["queries_with_all_source_gold_searched"] == 4 and ok["of_these_recall_30_of_30"] == 3
    lost = att("a2", [row(P, 10, 0, 15), row(P, 10, 1, 15, 29, 0)] + [row(P, 10, q, 15) for q in (2, 3)])
    assert not lost["pass"] and lost["unexplained"] == [[10, 1]]
    assert not att("a3", window[:-1])["pass"]
print("a13_fullcheck tests passed")
