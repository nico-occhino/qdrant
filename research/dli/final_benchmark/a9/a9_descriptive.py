"""A9 descriptive items (PREREGISTRATION.md A9.5 "Descriptive, not decided"; definitions in A9.6f).

    python3 -I a9_descriptive.py --inputs agreement_inputs.json --root $ROOT --out a9_descriptive.json

Reads only the admitted primary runs of the frozen input list (plan_variant "primary"), their plans, the converted
corpora and the VIBE source files. Decides nothing.

1. Maintenance and index overhead per run, as RESULTS_PRIMARY.md section 4 (`space_maintenance.py`):
   - native arms: `ingest_seconds` (writes plus settle) over the run's analysis batches, total and per batch; for
     S-LMI/4 also the mean over its rebuild batches and over the other batches;
   - CLI arms: the CLI's own `maintenance_seconds`, and the non-evaluation batch time (`batch_seconds` -
     `eval_seconds`), per batch; not comparable column-for-column with `ingest_seconds`;
   - index overhead, an ESTIMATE from the last analysis batch's topology, excluding vector storage:
     MLP-routed learned segment 4(d*h + h + h*B + B) + 4(live + deleted) + 8(B + 1); HNSW segment (index "hnsw" in
     topology.json; m = 16) (live + deleted)(4(2m + m/(m - 1)) + 8); plain and appendable segments 0. Not estimated
     for the CLI arms. Vector storage (Float16, 2d bytes per live point) is reported separately.
2. Relative contrast at k = 100 (VIBE's difficulty measure): per test query, VIBE's `avg_distances` divided by
   its `distances[:, 99]`, from the VIBE source HDF5 (sha256 checked against meta.json). The A9 test panel is the
   whole VIBE test set (1000 of 1000) on every VIBE dataset. Undefined where either value is <= 0. Not available for
   DreaMS. On imagenet and arxiv VIBE computed it on the full dataset, not on the 1M subset used here.
3. Exact duplicates: a test query has one in batch t if its Float16 rounding is byte-identical to a row of
   corpus.f16 that is live after batch t (live set rebuilt from the plan and checked against its live_sha256).
   Scaled copies are not counted.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

M_HNSW = 16


def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


def checked(inp, root, rel):
    """Return the run's file `rel` (relative to the run directory) after checking its sha256 against the checksum
    manifest the frozen input list names for it: the run's SHA256SUMS (paths relative to the run directory), or, for
    the killed A7.5 arm, the A7.5 gate job's killed-run.sha256 (paths relative to run/)."""
    run_dir = inp["path"].replace("$ROOT", root)
    manifest = inp["checksum_path"].replace("$ROOT", root)
    assert sha256_file(manifest) == inp["checksum_manifest_sha256"], manifest
    base = "" if os.path.basename(manifest) == "SHA256SUMS" else "run/"
    sums = {}
    for line in open(manifest):
        h, p = line.split(None, 1)
        sums[base + p.strip().lstrip("*").removeprefix("./")] = h
    if rel not in sums:
        return None
    path = os.path.join(run_dir, rel)
    assert sha256_file(path) == sums[rel], (run_dir, rel)
    return path


FROZEN_HIDDEN = 128  # section 3.2 model rule; used only where summary.json was never written (the killed A7.5 arm)


def learned_bytes(seg, d, h):
    b = seg.get("learned_buckets")
    if seg.get("appendable") or b is None:
        return 0
    return 4 * (d * h + h + h * b + b) + 4 * (seg.get("live", 0) + seg.get("deleted", 0)) + 8 * (b + 1)


def hnsw_bytes(seg, m=M_HNSW):
    if seg.get("index") != "hnsw":
        return 0
    return int((seg.get("live", 0) + seg.get("deleted", 0)) * (4 * (2 * m + m / (m - 1)) + 8))


def native_run(inp, root, d):
    batches = set(inp["analysis_batches"])
    rows = [json.loads(x) for x in open(checked(inp, root, "run/batches.jsonl"))]
    use = [r for r in rows if r["batch"] in batches]
    assert sorted(r["batch"] for r in use) == sorted(batches), inp["path"]
    summary_path = checked(inp, root, "run/summary.json")
    summary = json.load(open(summary_path)) if summary_path else None
    assert summary is not None or inp["admission"].startswith("incomplete"), inp["path"]
    last = max(use, key=lambda r: r["batch"])
    notes = []
    if inp["arm"] == "HNSW":
        assert summary["system"] == "hnsw"
        topo = json.load(open(checked(inp, root, f"run/batch_{last['batch']:02d}/topology.json")))
        idx = sum(hnsw_bytes(s) for s in topo["segments"])
    else:
        if summary is None:
            h = FROZEN_HIDDEN
            notes.append("summary.json never written (killed, A7.5): hidden width from the frozen model rule")
        else:
            h = summary["model"]["hidden_dim"]
        idx = sum(learned_bytes(s, d, h) for s in last["segments"])
    sec = [r["ingest_seconds"] for r in use]
    out = {"maintenance_seconds_total": sum(sec), "maintenance_seconds_per_batch": sum(sec) / len(sec),
           "maintenance_batches": len(sec), "final_batch": last["batch"], "final_live": last["live"],
           "index_overhead_bytes_estimate": idx, "index_overhead_bytes_per_live_point": idx / max(1, last["live"]),
           "vector_storage_bytes": last["live"] * d * 2, "notes": notes}
    if inp["arm"] == "S-LMI4":
        reb = [r["ingest_seconds"] for r in use if r.get("static_rebuild")]
        other = [r["ingest_seconds"] for r in use if not r.get("static_rebuild")]
        out.update({"rebuild_batches": [r["batch"] for r in use if r.get("static_rebuild")],
                    "seconds_per_rebuild_batch": sum(reb) / len(reb) if reb else None,
                    "seconds_per_other_batch": sum(other) / len(other) if other else None})
    return out


def cli_run(inp, root, d):
    batches = set(inp["analysis_batches"])
    rows = [json.loads(x) for x in open(checked(inp, root, "batches.jsonl"))]
    use = [r for r in rows if r["batch"] in batches]
    assert sorted(r["batch"] for r in use) == sorted(batches), inp["path"]
    m = [r["maintenance"]["maintenance_seconds"] for r in use]
    ne = [r["batch_seconds"] - r["eval_seconds"] for r in use]
    last = max(use, key=lambda r: r["batch"])
    return {"cli_maintenance_seconds_per_batch": sum(m) / len(m), "cli_non_eval_seconds_per_batch": sum(ne) / len(ne),
            "maintenance_batches": len(m), "final_batch": last["batch"], "final_buckets": last.get("buckets"),
            "final_live": last["maintenance"].get("live"), "index_overhead_bytes_estimate": None}


def relative_contrast(avg, dist, k=100):
    avg = np.asarray(avg, dtype=np.float64)
    dk = np.asarray(dist, dtype=np.float64)[:, k - 1]
    ok = (avg > 0) & (dk > 0)
    rc = np.full(len(avg), np.nan)
    rc[ok] = avg[ok] / dk[ok]
    return rc, int((~ok).sum())


def rc_summary(rc, undefined):
    v = rc[~np.isnan(rc)]
    if len(v) == 0:
        return {"queries": int(len(rc)), "undefined": undefined, "median": None}
    q = np.quantile(v, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {"queries": int(len(rc)), "undefined": undefined, "mean": float(v.mean()), "p05": float(q[0]),
            "p25": float(q[1]), "median": float(q[2]), "p75": float(q[3]), "p95": float(q[4])}


def row_hash(rows_u16, coef):
    return (rows_u16.astype(np.uint64) * coef).sum(axis=1, dtype=np.uint64)


def duplicate_rows(corpus_f16, queries_f32, chunk=200_000, seed=20261210):
    """For each query, the sorted corpus row indices whose Float16 bytes equal the query rounded to Float16."""
    n_dim = corpus_f16.shape[1]
    coef = np.random.default_rng(seed).integers(1, 2**63, size=n_dim, dtype=np.uint64) | np.uint64(1)
    q16 = np.asarray(queries_f32, dtype=np.float32).astype("<f2")
    qu = q16.view("<u2")
    qh = row_hash(qu, coef)
    order = np.argsort(qh)
    hits = [[] for _ in range(len(q16))]
    for s in range(0, corpus_f16.shape[0], chunk):
        block = np.asarray(corpus_f16[s: s + chunk]).view("<u2")
        bh = row_hash(block, coef)
        cand = np.flatnonzero(np.isin(bh, qh))
        for i in cand:
            lo, hi = np.searchsorted(qh[order], bh[i], "left"), np.searchsorted(qh[order], bh[i], "right")
            for j in order[lo:hi]:
                if np.array_equal(block[i], qu[j]):
                    hits[j].append(s + int(i))
    return [sorted(h) for h in hits]


def live_digest(live_rows):
    ids = np.sort(np.asarray(live_rows, dtype=np.int64) + 1).astype("<u4")
    return len(ids), hashlib.sha256(ids.tobytes()).hexdigest()


def duplicates_per_batch(plan_dir, n, hits):
    plan = json.load(open(plan_dir / "plan.json"))
    live = np.zeros(n, dtype=bool)
    out = {}
    for b in plan["batches"]:
        bd = plan_dir / f"batch_{b['index']:02d}"
        ins = np.fromfile(bd / "insert.u32", dtype="<u4").astype(np.int64) - 1
        dels = np.fromfile(bd / "delete.u32", dtype="<u4").astype(np.int64) - 1
        live[ins] = True
        live[dels] = False
        count, digest = live_digest(np.flatnonzero(live))
        assert (count, digest) == (b["live_count"], b["live_sha256"]), (plan_dir, b["index"])
        if b["index"] >= 1:
            out[b["index"]] = int(sum(1 for h in hits if any(live[r] for r in h)))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    a9 = Path(a.root) / "a9-20261130"
    inputs = [i for i in json.load(open(a.inputs))["inputs"] if i["plan_variant"] == "primary"]
    assert len(inputs) == 76, len(inputs)
    metas = {ds: json.load(open(a9 / "data" / ds / "meta.json")) for ds in sorted({i["dataset"] for i in inputs})}
    res = {"inputs_sha256": sha256_file(a.inputs), "runs": [], "relative_contrast_k100": {}, "duplicates": {}}

    for i in sorted(inputs, key=lambda i: (i["dataset"], i["workload"], i["arm"])):
        d = metas[i["dataset"]]["d"]
        r = cli_run(i, a.root, d) if i["arm"] in ("CLI", "C-CLI") else native_run(i, a.root, d)
        res["runs"].append({"dataset": i["dataset"], "workload": i["workload"], "arm": i["arm"], "job": i["job"],
                            "admission": i["admission"], **r})
        print(json.dumps({"run": i["job"], "arm": i["arm"]}), flush=True)

    for ds, m in metas.items():
        raw = a9 / "raw" / f"{ds}.hdf5"
        if not raw.exists():
            res["relative_contrast_k100"][ds] = {"available": False}
            continue
        import h5py
        assert sha256_file(raw) == m["source_sha256"], ds
        with h5py.File(raw, "r") as f:
            assert f["test"].shape[0] == m["queries"] == 1000, ds
            rc, und = relative_contrast(f["avg_distances"][:], f["distances"][:])
            res["relative_contrast_k100"][ds] = {"available": True, "vibe_distance": str(f.attrs.get("distance")),
                                                **rc_summary(rc, und)}

    for ds, m in metas.items():
        corpus_path = a9 / "data" / ds / "corpus.f16"
        assert sha256_file(corpus_path) == m["files"]["corpus.f16"], ds
        corpus = np.memmap(corpus_path, dtype="<f2", mode="r").reshape(m["n"], m["d"])
        per = {}
        for w in ("W1", "W2"):
            plan_dir = a9 / "plans" / f"{ds}-{w}"
            plan = json.load(open(plan_dir / "plan.json"))
            q = np.fromfile(plan_dir / plan["batches"][1]["sets"]["test"]["queries"], dtype="<f4").reshape(-1, m["d"])
            hits = duplicate_rows(corpus, q)
            per[w] = {"queries": len(q), "queries_with_any_duplicate_row": sum(1 for h in hits if h),
                      "duplicate_rows_total": sum(len(h) for h in hits),
                      "queries_with_live_duplicate_per_batch": duplicates_per_batch(plan_dir, m["n"], hits)}
        res["duplicates"][ds] = per
        print(json.dumps({"duplicates": ds}), flush=True)

    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
