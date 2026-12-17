#!/usr/bin/env python3
"""Compare t43_reuse.py's output with the PostgreSQL side's reuse.json after mapping both to one flat layout (1e-9 relative)."""
import json
import sys

m, t = (json.load(open(p)) for p in sys.argv[1:3])
A, B = {}, {}
for k in ("study", "seed", "resamples", "inputs_sha256"):
    A[k], B[k] = m[k], t[k]
for c in m["b1"]:
    w = (c["workload"], c["arm"])
    A[w, "ratio"], A[w, "lo"], A[w, "hi"], A[w, "decision"] = c["latency_ratio"], *c["ci95"], c["decision"]
    for o, d in c["orders"].items():
        A[w, o, "ratio"], A[w, o, "size"], A[w, o, "rows"] = d["latency_ratio"], d["index_ratio"], d["rows"]
        A[w, o, "identical"], A[w, o, "models"] = d["identical_all"], len(d["differing_models"])
        for s in ("off", "on"):
            A[w, o, s, "bytes"], A[w, o, s, "pubs"] = d["index_bytes"][s], d["publications"][s]
            A[w, o, s, "unreachable"], A[w, o, s, "reusable"] = d["unreachable_pages"][s], d["reusable_pages"][s]
            for b, x in d["per_batch_budget"][s].items():
                for g, v in x.items():
                    A[w, o, s, b, g, "recall"], A[w, o, s, b, g, "work"] = v["mean_recall"], v["mean_work"]
for c in t["b1"]:
    w, l = (c["workload"], c["arm"]), c["latency"]
    B[w, "ratio"], B[w, "lo"], B[w, "hi"], B[w, "decision"] = l["ratio"], *l["ci95"], l["decision"]
    for o, d in c["orders"].items():
        B[w, o, "ratio"], B[w, o, "size"], B[w, o, "rows"] = l["per_order"][o], d["size_ratio"], d["rows"]
        B[w, o, "identical"], B[w, o, "models"] = d["rows_identical"], d["models_different"]
        for s in ("off", "on"):
            x = d[s]
            B[w, o, s, "bytes"], B[w, o, s, "pubs"] = x["index_bytes"], x["publications"]
            B[w, o, s, "unreachable"], B[w, o, s, "reusable"] = x["unreachable"], x["reusable"]
            for f in ("recall", "work"):
                for k, v in x[f].items():
                    B[(w, o, s, *k.split("/"), f)] = v
for X, rows, n in ((A, m["b2"], dict(F="F", cap="cap", recall="mean_recall", scored="mean_scored", read="server_read_bytes",
                                     faults="server_major_faults")),
                   (B, t["b2"], dict(F="F_bytes", cap="limit", recall="recall", scored="scored", read="read_bytes", faults="major_faults"))):
    for r in rows:
        for k, f in (n | {"p50": "p50_ms", "p95": "p95_ms"}).items():
            X[r["arm"], r["f"], r["pass"], k] = r[f]
        for k, v in r["cgroup_peak"].items():
            X[r["arm"], r["f"], r["pass"], "peak", k] = v
num = other = 0
worst, bad = 0.0, [(k, "only in " + ("mine" if k in A else "theirs")) for k in set(A) ^ set(B)]
for k in set(A) & set(B):
    a, b = A[k], B[k]
    if type(a) in (int, float) and type(b) in (int, float):
        num += 1
        rel = abs(a - b) / max(abs(a), abs(b)) if a != b else 0.0
        worst = max(worst, rel)
        if rel > 1e-9:
            bad.append((k, a, b))
    else:
        other += 1
        if a != b:
            bad.append((k, a, b))
print(f"numbers {num}, other values {other}, largest relative difference {worst:.2e}, differences {len(bad)}")
for x in sorted(bad, key=str)[:40]:
    print("  ", x)
raise SystemExit(bool(bad))
