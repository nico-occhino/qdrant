#!/usr/bin/env python3
"""compare_metrics.py MINE.json THEIRS.json: both outputs of the PostgreSQL AG News/Llama follow-up, key by key.

The PostgreSQL baseline has no batch level ("0"); nothing else is remapped. Every remaining difference is printed. Exit 1
if a number differs by more than 1e-9 relative or a shared value differs; keys on one side only are listed, not failed.
"""
import json
import re
import sys
from collections import Counter

from compare_json import walk

KEYS = ["family", "X", "Y", "dataset", "workload", "seed", "panel", "S_X", "S_Y", "metric", "arm"]
mine, theirs = (json.load(open(p)) for p in sys.argv[1:3])
mine["baseline"] = {s: d["0"] for s, d in mine["baseline"].items()}
out = {"numbers": 0, "other": 0, "max_rel": 0.0, "diff": []}
walk(mine, theirs, "", KEYS, out)
f = lambda c: tuple(c[k] for k in ("family", "X", "Y", "dataset", "workload", "metric"))
a, b = ({f(c): c["decision"] for c in x["comparisons"]} for x in (mine, theirs))
print(f"numbers {out['numbers']}, other values {out['other']}, largest accepted relative difference {out['max_rel']:.2e}")
print(f"decisions equal: {sum(a[k] == b.get(k) for k in a)} of {len(a)}; theirs lists {len(b)}")
sides = Counter((kind, re.sub(r"/\d+(?=/|$)", "/*", re.sub(r"\[\]/[^/]+", "[]", p)).replace("/20261206/test/1", ""))
                for p, kind, _ in out["diff"] if kind.startswith("only"))
for (kind, p), n in sorted(sides.items()):
    print(f"{n:5} {kind:15} {p}")
bad = [d for d in out["diff"] if not d[1].startswith("only")]
print("DIFFERENT:", len(bad), *bad[:20], sep="\n  ")
raise SystemExit(bool(bad) or a != b)
