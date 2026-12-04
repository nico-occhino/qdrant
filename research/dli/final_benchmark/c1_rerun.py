"""Correction C1 (PREREGISTRATION.md, dated 2026-12-04): re-run support.

    c1_rerun.py map --manifest M.json --root ROOT --out M_mapped.json     archived manifest -> MetaCentrum paths
    c1_rerun.py split-a8 --manifest M.json --root ROOT --outdir DIR        A8 manifest -> one part per (workload, seed)
    c1_rerun.py diff --old OLD.json --new NEW.json [--new ...] --label L --out D.json

`map`: run dirs `.../<fb-primary-...>/run` -> `$ROOT/final-benchmark-20261126/results/<fb-primary-...>/run`; plans
`.../plans/W1-20261201.json` -> `$ROOT/final-benchmark-20261126/plans/W1-20261201/plan.json`; `$ROOT` expanded.
`diff`: both outputs flattened to (path, value); lists of comparison records are keyed by their identifying fields, so
order does not matter; several `--new` parts are concatenated first (A8, A9 and A10.1 ran in parts). Reports every
number whose relative difference exceeds 1e-12, every string or boolean that differs, and every key present on one
side only. Decision fields are listed separately.
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

ID_FIELDS = ("dataset", "workload", "seed", "panel", "set", "family", "X", "Y", "metric", "arm", "baseline")
DECISION_KEYS = ("decision", "reading", "kind", "status")
TOL = 1e-12


def map_manifest(m, root):
    out = json.loads(json.dumps(m).replace("$ROOT", root))
    for r in out["runs"]:
        name = re.search(r"(fb-primary-[^/]+)/run", r["dir"])
        if name:
            r["dir"] = f"{root}/final-benchmark-20261126/results/{name.group(1)}/run"
        if "plan" in r:
            p = re.search(r"plans/(W\d-\d+)(?:\.json|/plan\.json)$", r["plan"])
            r["plan"] = f"{root}/final-benchmark-20261126/plans/{p.group(1)}/plan.json"
    return out


def key_of(item, i):
    if isinstance(item, dict):
        ks = [f"{k}={item[k]}" for k in ID_FIELDS if k in item and not isinstance(item[k], (dict, list))]
        if ks:
            return "[" + ",".join(ks) + "]"
    return f"[{i}]"


def flatten(x, prefix="", out=None):
    out = {} if out is None else out
    if isinstance(x, dict):
        for k, v in x.items():
            flatten(v, f"{prefix}.{k}" if prefix else str(k), out)
    elif isinstance(x, list) and x and all(isinstance(e, dict) for e in x):
        seen = defaultdict(int)
        for i, e in enumerate(x):
            k = key_of(e, i)
            seen[k] += 1
            flatten(e, f"{prefix}{k}" + (f"#{seen[k]}" if seen[k] > 1 else ""), out)
    else:
        out[prefix] = x
    return out


def merge_parts(parts):
    """A list of part outputs -> one object: list-valued top-level keys concatenated, dicts merged."""
    if len(parts) == 1:
        return parts[0]
    merged = {}
    for p in parts:
        for k, v in p.items():
            if isinstance(v, list):
                merged.setdefault(k, []).extend(v)
            elif isinstance(v, dict):
                merged.setdefault(k, {}).update(v)
            else:
                merged.setdefault(k, v)
    return merged


def differs(a, b):
    if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return a != b
    if a == b:
        return False
    return abs(a - b) / max(abs(a), abs(b)) > TOL


def diff(old, new, label, ignore=()):
    fo, fn = flatten(old), flatten(new)
    skip = lambda p: any(s in p for s in ignore)
    changed = [{"path": p, "old": fo[p], "new": fn[p]} for p in sorted(set(fo) & set(fn))
               if not skip(p) and differs(fo[p], fn[p])]
    only_old = sorted(p for p in set(fo) - set(fn) if not skip(p))
    only_new = sorted(p for p in set(fn) - set(fo) if not skip(p))
    decisions = [c for c in changed if c["path"].rsplit(".", 1)[-1] in DECISION_KEYS]
    return {"label": label, "values_compared": len(set(fo) & set(fn)), "changed": changed, "decisions_changed": decisions,
            "only_old": only_old[:200], "only_new": only_new[:200], "n_only_old": len(only_old), "n_only_new": len(only_new)}


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("map")
    m.add_argument("--manifest", required=True)
    m.add_argument("--root", required=True)
    m.add_argument("--out", required=True)
    s = sub.add_parser("split-a8")
    s.add_argument("--manifest", required=True)
    s.add_argument("--root", required=True)
    s.add_argument("--outdir", required=True)
    d = sub.add_parser("diff")
    d.add_argument("--old", required=True)
    d.add_argument("--new", required=True, nargs="+")
    d.add_argument("--label", required=True)
    d.add_argument("--ignore", nargs="*", default=["sha256", "analyzer", "source", "part_sha", "commit", "numpy",
                                                    "runtime", "job"])
    d.add_argument("--out", required=True)
    a = p.parse_args()
    if a.cmd == "map":
        Path(a.out).write_text(json.dumps(map_manifest(json.loads(Path(a.manifest).read_text()), a.root), indent=1))
    elif a.cmd == "split-a8":
        man = map_manifest(json.loads(Path(a.manifest).read_text()), a.root)
        groups = defaultdict(list)
        for r in man["runs"]:
            groups[(r["workload"], r["seed"])].append(r)
        Path(a.outdir).mkdir(parents=True, exist_ok=True)
        for (wl, seed), runs in sorted(groups.items()):
            Path(a.outdir, f"a8-{wl}-{seed}.json").write_text(json.dumps({**{k: v for k, v in man.items() if k != "runs"},
                                                                          "runs": runs}, indent=1))
        print(len(groups))
    else:
        old = json.loads(Path(a.old).read_text())
        new = merge_parts([json.loads(Path(f).read_text()) for f in a.new])
        res = diff(old, new, a.label, a.ignore)
        Path(a.out).write_text(json.dumps(res, indent=1, default=str))
        print(json.dumps({"label": a.label, "compared": res["values_compared"], "changed": len(res["changed"]),
                          "decisions_changed": len(res["decisions_changed"]), "only_old": res["n_only_old"],
                          "only_new": res["n_only_new"]}))


if __name__ == "__main__":
    main()
