"""A13.11 CLI code-equality gate: a run of the new CLI write path must reproduce a reference run of the old one.

    compare_runs.py --ref REF_RUN_DIR --new NEW_RUN_DIR --out RESULT.json

Both are `run/` directories of `a13.pbs MODE=parity` jobs on the 1M W1 plan at the same settings (b_max 500). Compared:
* every row of `batch_NN/rows.jsonl` and `batch_NN/parity_sequential/rows.jsonl`, in order, with `elapsed_ns` removed
  (work, recall and every other field must be equal);
* every record of `batches.jsonl`, with timing fields removed (any key ending in `seconds`, and `elapsed_ns`) and the
  segment `uuid`s (random per run by design, 2026-12-09): live count, live-set digest, segment sizes and the whole
  maintenance record (buckets, splits, replay, entropy, routing loss, ...).
  (2026-12-10, thread-count gate) Also removed: the random segment ids nested in optimizer publications
  (`source_uuids`, `destination_uuid`) and timing in microseconds (keys ending in `micros`); and the `segments` list of
  a batch record is compared as a set (sorted), because its order follows the random segment ids. Every other field
  of every publication (target level, expected and published points, order of publications) must still be equal.
Exit 0 and `"pass": true` only if everything is equal and the same files exist on both sides.
"""
import argparse
import json
import sys
from pathlib import Path


def strip(x):
    if isinstance(x, dict):
        out = {k: strip(v) for k, v in x.items()
               if not (k.endswith("seconds") or k.endswith("micros")
                       or k in ("elapsed_ns", "uuid", "source_uuids", "destination_uuid"))}
        if isinstance(out.get("segments"), list):
            out["segments"] = sorted(out["segments"], key=lambda s: json.dumps(s, sort_keys=True))
        return out
    if isinstance(x, list):
        return [strip(v) for v in x]
    return x


def records(path):
    return [strip(json.loads(line)) for line in open(path)]


def compare(ref, new):
    ref, new = Path(ref), Path(new)
    names = lambda d: sorted(str(p.relative_to(d)) for p in d.rglob("*.jsonl"))
    out = {"files_ref": names(ref), "files_new": names(new), "files": {}}
    ok = out["files_ref"] == out["files_new"] and bool(out["files_ref"])
    for name in out["files_ref"]:
        if not (new / name).exists():
            continue
        a, b = records(ref / name), records(new / name)
        diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        same = len(a) == len(b) and not diff
        out["files"][name] = {"rows_ref": len(a), "rows_new": len(b), "differing": len(diff),
                              "first_differing": diff[:5], "equal": same}
        ok &= same
    out["pass"] = ok
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ref", required=True)
    p.add_argument("--new", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    res = compare(a.ref, a.new)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k == "pass"} | {"files": {k: v["equal"] for k, v in res["files"].items()}}))
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
