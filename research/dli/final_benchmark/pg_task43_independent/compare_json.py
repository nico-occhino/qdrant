#!/usr/bin/env python3
"""Compare two analyzer outputs key by key: numbers at 1e-9 relative, everything else exactly.

    compare_json.py MINE.json THEIRS.json [--key FIELD ...]

Lists of objects are matched by the given key fields, not by position. Prints the counts and every difference, grouped by
path with the changing parts replaced by *. Exit 0 only if nothing differs.
"""
import argparse
import json
import re
from collections import defaultdict


def walk(a, b, path, keys, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out["diff"].append((path + "/" + k, "only in " + ("theirs" if k not in a else "mine"), (a if k in a else b)[k]))
            else:
                walk(a[k], b[k], path + "/" + k, keys, out)
    elif isinstance(a, list) and isinstance(b, list) and a and b and isinstance(a[0], dict) and isinstance(b[0], dict) and keys:
        ident = lambda x: "|".join(str(x.get(k)) for k in keys if k in a[0] and k in b[0])
        walk({ident(x): x for x in a}, {ident(x): x for x in b}, path + "[]", keys, out)
        if len(a) != len(b):
            out["diff"].append((path, "list length", (len(a), len(b))))
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out["diff"].append((path, "list length", (a, b)))
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                walk(x, y, f"{path}/{i}", keys, out)
    elif type(a) in (int, float) and type(b) in (int, float):
        out["numbers"] += 1
        rel = abs(a - b) / max(abs(a), abs(b)) if a != b else 0.0
        out["max_rel"] = max(out["max_rel"], rel if rel <= 1e-9 else 0.0)
        if rel > 1e-9:
            out["diff"].append((path, "number", (a, b)))
    else:
        out["other"] += 1
        if a != b or type(a) is not type(b):
            out["diff"].append((path, "value", (a, b)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mine")
    p.add_argument("theirs")
    p.add_argument("--key", nargs="*", default=[])
    p.add_argument("--show", type=int, default=2)
    a = p.parse_args()
    out = {"numbers": 0, "other": 0, "max_rel": 0.0, "diff": []}
    walk(json.load(open(a.mine)), json.load(open(a.theirs)), "", a.key, out)
    print(f"numbers compared {out['numbers']}, other values {out['other']}, differences {len(out['diff'])}, "
          f"largest accepted relative difference {out['max_rel']:.2e}")
    groups = defaultdict(list)
    for path, kind, v in out["diff"]:
        groups[(re.sub(r"(?<=/)(\d+|[a-z0-9_.]+_\d[\w.]*|\[[^]]*\]|[^/]*\|[^/]*)(?=/|$)", "*", path), kind)].append((path, v))
    for (g, kind), xs in sorted(groups.items()):
        print(f"{len(xs):5} {kind:15} {g}")
        for path, v in xs[:a.show]:
            print("        ", path, str(v)[:230])
    raise SystemExit(bool(out["diff"]))


if __name__ == "__main__":
    main()
