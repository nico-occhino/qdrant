#!/usr/bin/env python3
"""Independent A15-PG recount (Qdrant side), written 2026-12-14 from the request
docs/research/engineering/A15_PG_CROSS_CHECK_REQUEST.md (postgresql commit d73c607) and the frozen protocol
architecture/A15_PG_A16_PG_PROPOSAL_2026-12-11.md only. Does not read the PostgreSQL side's results document,
recount or the jobs' classification.json.

For each archive: verify the checksum manifest's own sha256 against the request, re-hash every file it lists,
then count from run/trials.jsonl per (arm, kill point): trials, pass true, and each class. Separately re-derive
each crash trial's class from its evidence (descriptive check; the recorded class is what is counted).

Usage: a15pg_recount.py A10_DIR OUT.json
"""
import collections
import hashlib
import json
import os
import sys

ARCHIVES = [  # (archive directory, manifest file, expected sha256 of the manifest) from the request's table
    ("a15pg-e1-insert+delete+vacuum-26476056.pbs-m1.metacentrum.cz", "SHA256SUMS",
     "257122d5dec5ad798a083940e9ba309f62f2ca2798348d3f45b965bb082ac24e"),
    ("a15pg-e1-publication+checkpoint-26476057.pbs-m1.metacentrum.cz", "SHA256SUMS",
     "0e99e25b4c03901392c3a0df0367f988fe60ba80bda01c8a82db4db7722384ad"),
    ("a15pg-dli_best-insert+delete+vacuum-26476058.pbs-m1.metacentrum.cz", "SHA256SUMS",
     "7f8dfd1caa66b1b7e49b0d394df651b5cda92ad5d4b2710d093274b5de935d23"),
    ("a15pg-dli_best-publication+checkpoint-26476059.pbs-m1.metacentrum.cz", "SHA256SUMS",
     "ba043a2aaf143a3a65e5972d8f5a50d7dbd1aae73b8829641c4ca246544ac3f2"),
    ("a15pg-cli-insert+delete+vacuum-26476060.pbs-m1.metacentrum.cz", "SHA256SUMS.POSTHOC-2026-12-14",
     "248e71ccf2291b339851ce3d2c5d1a1be35ee4e10ecbfcc62e811b4c0828c2b2"),
    ("a15pg-cli-publication+checkpoint-26476061.pbs-m1.metacentrum.cz", "SHA256SUMS",
     "0eda4e372a9cad16289eb415135f87a40fb2aa7f7b57f3ed40f8df94759991c0"),
    ("a15pg-ccli-insert+delete+vacuum-26476062.pbs-m1.metacentrum.cz", "SHA256SUMS",
     "cae1b49ca0dd5a6d0ed3cc6d6914f9256c19cb6d65e9a7ef8fa0b6aa6c5a8208"),
    ("a15pg-ccli-publication+checkpoint-26476063.pbs-m1.metacentrum.cz", "SHA256SUMS.POSTHOC-2026-12-14",
     "3c343d99a2a9b67cfcf0aa595df3f61cabcc357eb17871b04e0c483fb2080973"),
    ("a15pg-hnsw-insert+delete+vacuum-26494423.pbs-m1.metacentrum.cz", "SHA256SUMS",
     "af6f66f67308d84d9cf4654bfd693e525ad758707c6bf244d8911239f122ef14"),
    ("a15pg-hnsw-publication+checkpoint-26494424.pbs-m1.metacentrum.cz", "SHA256SUMS",
     "6f9cc09828b0f5441b33b4d6cda3998c953d915349d1f5063759124a0cf0b22e"),
]
CLASSES = ["mid-statement proven", "kill after completion", "killed, not proven", "not reached"]
TRIALS_PER_POINT = 8


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def archive_scope(name):
    """(arm, kill points) the archive's name promises, e.g. a15pg-dli_best-insert+delete+vacuum-<job>."""
    body = name[len("a15pg-"):].split(".", 1)[0]  # drop ".pbs-m1.metacentrum.cz"
    arm, rest = body.split("-", 1)
    points = rest.rsplit("-", 1)[0].split("+")
    return arm, points


def derive_class(row):
    """Re-derive a row's class from its raw fields, by the rule quoted in the request: a kill that fired and
    landed inside the statement is proven if the statement's xid is aborted or never became durable, or if WAL
    was written inside the statement; for a checkpoint, if it started but did not complete in the log. A kill
    that fired after the statement completed is 'kill after completion'; a kill that never fired is 'not
    reached'; anything else that fired is 'killed, not proven'. Returns (class, reason)."""
    if not row.get("killed"):
        return "not reached", "killed is false"
    ev = row.get("evidence") or {}
    if row.get("mid_statement") is False:
        return "kill after completion", "mid_statement is false"
    if row.get("kill_point") == "checkpoint":
        started = ev.get("checkpoints_started")
        completed = ev.get("checkpoints_completed")
        if isinstance(started, int) and isinstance(completed, int) and started > completed:
            return "mid-statement proven", f"checkpoints started {started} > completed {completed}"
        return "killed, not proven", f"checkpoints started={started} completed={completed}"
    status = ev.get("xid_status")
    wal = ev.get("wal_bytes_in_statement")
    if status == "aborted" or (isinstance(status, str) and "never durable" in status):
        return "mid-statement proven", f"xid_status={status}"
    if isinstance(wal, (int, float)) and wal > 0:
        return "mid-statement proven", f"wal_bytes_in_statement={wal}"
    return "killed, not proven", f"xid_status={status} wal_bytes_in_statement={wal}"


def main(a10, out):
    result = {"tool": "a15pg_recount.py (Qdrant side, independent)", "archives": [], "cells": {},
              "not_applicable": [], "problems": [], "derivation": {"agree": 0, "disagree": []}}
    cells = collections.OrderedDict()
    for name, manifest, expected in ARCHIVES:
        d = os.path.join(a10, name)
        rec = {"archive": name, "manifest": manifest, "posthoc_manifest": "POSTHOC" in manifest}
        mpath = os.path.join(d, manifest)
        rec["manifest_sha256"] = sha256(mpath)
        rec["manifest_matches_request"] = rec["manifest_sha256"] == expected
        if not rec["manifest_matches_request"]:
            result["problems"].append(f"{name}: manifest sha256 differs from the request")
        bad, listed = [], []
        with open(mpath) as f:
            for line in f:
                if not line.strip():
                    continue
                digest, rel = line.rstrip("\n").split(None, 1)
                rel = rel.lstrip("*")
                listed.append(rel)
                p = os.path.normpath(os.path.join(d, rel))
                if not os.path.exists(p) or sha256(p) != digest:
                    bad.append(rel)
        rec["files_listed"] = len(listed)
        rec["files_mismatched"] = bad
        rec["trials_listed"] = any(os.path.normpath(r) == os.path.join("run", "trials.jsonl") for r in listed)
        if bad:
            result["problems"].append(f"{name}: files not matching manifest: {bad}")
        if not rec["trials_listed"]:
            result["problems"].append(f"{name}: run/trials.jsonl not covered by the manifest")
        tpath = os.path.join(d, "run", "trials.jsonl")
        rec["trials_sha256"] = sha256(tpath)
        arm_expected, points_expected = archive_scope(name)
        rows = [json.loads(x) for x in open(tpath) if x.strip()]
        rec["rows"] = len(rows)
        seen = collections.defaultdict(list)
        for i, row in enumerate(rows):
            arm, point = row.get("arm"), row.get("kill_point")
            if arm != arm_expected or point not in points_expected:
                result["problems"].append(f"{name} row {i}: arm/kill point {arm}/{point} outside the archive's scope")
            if row.get("classification") == "not applicable":
                result["not_applicable"].append({"archive": name, "arm": arm, "kill_point": point,
                                                 "trial": row.get("trial"), "pass": row.get("pass")})
                continue
            key = f"{arm}|{point}"
            c = cells.setdefault(key, {"arm": arm, "kill_point": point, "archive": name, "trials": 0,
                                       "pass_true": 0, "classes": {k: 0 for k in CLASSES}, "trial_ids": []})
            c["trials"] += 1
            c["pass_true"] += row.get("pass") is True
            cls = row.get("classification")
            if cls not in c["classes"]:
                result["problems"].append(f"{name} row {i}: unknown class {cls!r}")
                c["classes"][cls] = 0
            c["classes"][cls] += 1
            c["trial_ids"].append(row.get("trial"))
            seen[key].append(row.get("trial"))
            derived, why = derive_class(row)
            if derived == cls:
                result["derivation"]["agree"] += 1
            else:
                result["derivation"]["disagree"].append({"archive": name, "row": i, "arm": arm, "kill_point": point,
                                                         "trial": row.get("trial"), "recorded": cls,
                                                         "derived": derived, "reason": why,
                                                         "evidence": row.get("evidence"),
                                                         "killed": row.get("killed"),
                                                         "mid_statement": row.get("mid_statement")})
        for key, ids in seen.items():
            if sorted(ids) != list(range(TRIALS_PER_POINT)):
                result["problems"].append(f"{name} {key}: trial ids {sorted(ids)} are not 0..{TRIALS_PER_POINT - 1}")
        for p in points_expected:
            if f"{arm_expected}|{p}" not in seen and not any(
                    n["arm"] == arm_expected and n["kill_point"] == p for n in result["not_applicable"]):
                result["problems"].append(f"{name}: no rows for kill point {p}")
        result["archives"].append(rec)
    for c in cells.values():
        c["trial_ids"] = sorted(c["trial_ids"])
    result["cells"] = cells
    result["totals"] = {"cells": len(cells), "trials": sum(c["trials"] for c in cells.values()),
                        "pass_true": sum(c["pass_true"] for c in cells.values()),
                        "classes": {k: sum(c["classes"].get(k, 0) for c in cells.values()) for k in CLASSES}}
    with open(out, "w") as f:
        json.dump(result, f, indent=1, sort_keys=False)
        f.write("\n")
    print(sha256(out), out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
