#!/usr/bin/env python3
"""Independent analyzer for the PostgreSQL M-PG used-footprint sensitivity (descriptive).

    t43_mpg_used.py --inputs mpg-used_inputs.json --released mpg_inputs.json --census DIR --root ROOT --used USED
                    [--host HOST] --out OUT.json

Written on the Qdrant side from `mpg/MPG_USED_FOOTPRINT_2026-12-13.md` (with its warm-pass addendum) and the request of
15 December. The PostgreSQL analyzer (`tools/pg_mpg_used.py`) and its output were not opened. Every archive file read is
hashed against SHA256SUMS. For each arm and fraction the original capped evaluation and the used-footprint one are
recomputed from their rows. U and both budgets are recomputed from the census and from F. Read volumes and cgroup peaks
are taken as recorded: rows cannot give them.
"""
import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

import t43_secondary as S

B = 423_067_648
MIB = 1_048_576
RELEASED = "510f7f946b2a4e7d5d1cecbd2e61df6b4078c6a1d2537c7708184feb7468e3c5"
INPUTS = "4136f6a5f58e75683869f7174e5da40e1399701916dd80ed64437532c2fde8df"
ARCHIVES = {"26505456": "7e617393fcc66ea903dbb15c9c36820a4abd368f0d8a48460582e95a752afda9",
            "26505457": "78e70c60b60be45b75b37b99e8d6588a4245532314fc13d898f8ac53fdc3ada8",
            "26505459": "dbab0fe7ad31a4564cc53a5f31a492efb2415374b12e31e8f9d96ba7aee48b97",
            "26505460": "80a1d9396973395ecbf872e50d54f9031d8c9dc60f13201fe91070fe7757d15a"}
KNOB = {"e1": 28000, "dli_best": 20000}


def need(ok, *why):
    S.need(ok, *why)


def budget(size, f):
    """ceil((B + f * size) / MiB) MiB in bytes, in exact arithmetic."""
    x = (B + Fraction(f) * size) / MIB
    return -(-x.numerator // x.denominator) * MIB


def used_bytes(F, census):
    need(census["block_bytes"] == 8192 and census["generation"] == 201 and census["pending_retired_pages"] == 0, "census")
    return F - 8192 * (census["unclassified_unreachable_pages"] + census["reusable_pages"])


def by_pass(rows, arm, knob):
    out = {p: {} for p in (1, 2, 3)}
    for r in rows:
        need(r["arm"] == arm and r["knob"] == knob and r["pass"] in out and r["query"] not in out[r["pass"]], "row", r["query"])
        out[r["pass"]][r["query"]] = r
    need(all(sorted(v) == list(range(1000)) for v in out.values()), "each pass needs queries 0-999 once", arm)
    return out


def evaluation(a, arm, knob, limit, build, base, snapshot):
    """Passes 1-3 of one capped archive. `limit` None: the uncapped base."""
    rows = by_pass(a.records("eval/rows.jsonl"), arm, knob)
    need(json.loads(a.text("eval/gate.json"))["pass"] is True, "evaluation gate failed", a.path)
    need(snapshot in a.text("snapshot.sha256"), "another snapshot was restored", a.path)
    stop = a.text("stop.log")
    need("server stopped" in stop and "done" in stop, "no clean shutdown", a.path)
    log = json.loads(a.text("eval/passes.json"))
    need(log["arm"] == arm and log["knob"] == knob and log["settings"]["shared_buffers"] == "256MB", "settings", a.path)
    recorded = {p["pass"]: p for p in log["passes"]}
    need(sorted(recorded) == [1, 2, 3], "recorded passes", a.path)
    if limit is not None:
        host = json.loads(a.text("cgroup-host.json"))
        o = host["observation"]
        need(host["limit_verified"] is True and host["version"] == 1 and limit == host["requested_bytes"]
             == o["memory_limit_bytes"] == o["memory_plus_swap_limit_bytes"] == log["cgroup_limit_bytes"]
             and o["peak_charged_bytes"] <= limit, "cgroup limit", a.path, limit)
    out = {}
    for p, rs in rows.items():
        hits = sum(r["recall30_g1"] for r in rs.values())
        same = all(r["consistent"] is True and r["recall30_g1"] == r["build_recall30_g1"] == build[q][0]
                   and r["scored"] == build[q][1] == rows[1][q]["scored"] for q, r in rs.items())
        if base is not None:
            same = same and all((r["recall30_g1"], r["scored"]) == base[q] for q, r in rs.items())
        ns = np.sort([r["client_ns"] for r in rs.values()])
        need(recorded[p]["queries"] == 1000, "recorded query count", a.path)
        out[str(p)] = {"queries": 1000, "recall": hits / 30_000, "consistent": same, "p50_ms": float(ns[500]) / 1e6,
                       "p95_ms": float(ns[950]) / 1e6, "read_bytes": recorded[p].get("server_read_bytes"),
                       "major_faults": recorded[p].get("server_major_faults"),
                       "cgroup_peak": recorded[p].get("cgroup_peak")}
    return out, {q: (r["recall30_g1"], r["scored"]) for q, r in rows[1].items()}


def analyze(inputs, released, census_dir, places, host=None):
    def path(e):
        d = e["dir"]
        for k, v in places.items():
            d = d.replace(k, v)
        return d
    need(inputs["study"] == "mpg-used" and inputs["complete"] is True and not inputs["not_admitted"], "input list")
    need(inputs["released_sha256"] == RELEASED and len(inputs["evals"]) == 4, "input list")
    cells, cpus, setup = {}, set(), {}
    for e in inputs["evals"]:
        arm, f, job = e["arm"], e["f"], e["job"].split(".")[0]
        need(ARCHIVES.get(job) == e["sha256sums_sha256"] and KNOB[arm] == e["knob"], "evaluation identity", job)
        old = [x for x in released["evals"] if x["arm"] == arm and x["f"] == f]
        need(len(old) == 1 and old[0]["job"] == e["original_job"], "original evaluation", job)
        if arm not in setup:
            b = next(x for x in inputs["builds"] if x["arm"] == arm)
            full = next(x for x in inputs["base"] if x["arm"] == arm)
            need(b in released["builds"] and full in released["base"], "build or base is not the released one", arm)
            ba = S.Archive(path(b), b["sha256sums_sha256"], host)
            name = lambda suffix: next(n for n in ba.sums if n.startswith("nodes/") and n.endswith(suffix))
            F = int(ba.text(name(".F-bytes.txt")).split()[0])
            snap = ba.text(name(".snapshot.sha256")).split()[0]
            need([h for n, h in ba.sums.items() if n.startswith("snapshot-")] == [snap], "snapshot digest", arm)
            raw = (Path(census_dir) / arm / "census.json").read_bytes()
            rows = {r["query"]: (r["recall30_g1"], r["scored_total"]) for r in ba.records(f"{arm}/rows.jsonl")
                    if r["budget"] == KNOB[arm] and r["batch"] == 20}
            need(sorted(rows) == list(range(1000)), "build rows", arm)
            _, base = evaluation(S.Archive(path(full), full["sha256sums_sha256"], host), arm, KNOB[arm], None, rows, None, snap)
            setup[arm] = (F, snap, hashlib.sha256(raw).hexdigest(), used_bytes(F, json.loads(raw)), rows, base)
        F, snap, census_sha, U, rows, base = setup[arm]
        need((e["F_bytes"], e["U_bytes"], e["unread_bytes"], e["snapshot_sha256"], e["census_sha256"])
             == (F, U, F - U, snap, census_sha), "footprint fields", job)
        need(e["budget_bytes"] == budget(U, f) == e["budget_mib"] * MIB and old[0]["budget_bytes"] == budget(F, f), "budgets", job)
        out = {"knob": KNOB[arm], "F_bytes": F, "U_bytes": U, "unread_bytes": F - U}
        for label, x in (("original", old[0]), ("used", e)):
            a = S.Archive(path(x), x["sha256sums_sha256"], host)
            passes, _ = evaluation(a, arm, KNOB[arm], x["budget_bytes"], rows, base, snap)
            for p in ("2", "3"):                                        # the addendum: warm passes only, never summed
                v = passes[p]["read_bytes"]
                passes[p]["read_bytes_over_U"] = None if v is None else v / U
            cpu = S.cpu_of(a)
            out[label] = {"job": x["job"], "limit": x["budget_bytes"], "budget_mib": x["budget_bytes"] // MIB, "cpu": cpu,
                          "passes": passes}
            if label == "used":
                need(e["cpu"] in cpu, "CPU differs from the input list", job, cpu)
                cpus.add((e["cluster"], cpu))
        out["ratios"] = {p: {m: out["used"]["passes"][p][m + "_ms"] / d if (d := out["original"]["passes"][p][m + "_ms"])
                             else None for m in ("p50", "p95")} for p in ("1", "2", "3")}
        cells[f"{arm}/{f:g}"] = out
    need(sorted(cells) == ["dli_best/0.25", "dli_best/0.5", "e1/0.25", "e1/0.5"], "four cells", sorted(cells))
    need(len(cpus) == 1, "the four runs use different hardware", cpus)
    return cells


def main(argv=None):
    p = argparse.ArgumentParser()
    for x in ("inputs", "released", "census", "root", "used", "out"):
        p.add_argument("--" + x, required=True)
    p.add_argument("--host")
    a = p.parse_args(argv)
    blobs = {k: Path(getattr(a, k)).read_bytes() for k in ("inputs", "released")}
    for k, want in (("inputs", INPUTS), ("released", RELEASED)):
        need(hashlib.sha256(blobs[k]).hexdigest() == want, "list digest", k)
    cells = analyze(json.loads(blobs["inputs"]), json.loads(blobs["released"]), a.census,
                    {"$ROOT": a.root, "$USED": a.used}, a.host)
    S.write(a.out, {"study": "mpg-used", "descriptive": True, "inputs_sha256": INPUTS, "released_sha256": RELEASED,
                    "limitations": ["One snapshot per arm; hardware may differ from the original runs.",
                                    "U is a proxy for the bytes a search can reach; the leak's file layout is unchanged.",
                                    "Read counters do not identify blocks, so readahead cannot be separated."],
                    "cells": cells})


if __name__ == "__main__":
    main()
