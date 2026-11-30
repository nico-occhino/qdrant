"""Maintenance time and index-overhead estimate per primary arm (read-only over result directories).

    space_maintenance.py RESULTS_DIR > FILE.json

For every completed fb-primary-* run (COMPLETE.json present):
* **Maintenance**: per batch, `ingest_seconds` (writes plus settle, i.e. inserts, deletes, compaction or rebuild),
  summed over batches 1–20 and reported per batch. Query evaluation (frontier and timed) is excluded.
* **Index overhead at the final snapshot**, an ESTIMATE from the recorded topology, excluding vector storage and
  payload (as in Sommerová §4.1.4):
  - MLP-routed learned segment (S-LMI, E1/DLI-best levels): 4·(768·128 + 128 + 128·B + B) router bytes, plus
    4·(live + deleted) posting offsets, plus 8·(B + 1) boundaries;
  - IVF (centroid router): 4·(768·B + B), plus the same postings;
  - HNSW (m = 16): 4·(2m + m/(m − 1)) link bytes per point (full level-0 adjacency plus expected upper levels) plus
    8 bytes of offsets per point. This is an upper-bound-style estimate; Qdrant's real graph is smaller where
    adjacency is not full;
  - appendable plain segments: 0.
  Vector storage, the same for every arm (Float16, 1,536 bytes per point), is reported separately.
"""
import glob
import json
import os
import re
import sys

D, H = 768, 128


def seg_bytes(seg, system, arm):
    live, dead, b = seg.get("live", 0), seg.get("deleted", 0), seg.get("learned_buckets")
    if seg.get("appendable") or (b is None and system != "hnsw"):
        return 0
    if system == "hnsw":
        m = 16
        return int((live + dead) * (4 * (2 * m + m / (m - 1)) + 8))
    post = 4 * (live + dead) + 8 * (b + 1)
    router = 4 * (D * b + b) if arm == "IVF" else 4 * (D * H + H + H * b + b)
    return router + post


def main(root):
    out = []
    for d in sorted(glob.glob(os.path.join(root, "fb-primary-*"))):
        if not os.path.exists(os.path.join(d, "COMPLETE.json")):
            continue
        m = re.search(r"fb-primary-(W\d)-(\d+)-(DLI-best|E1|S-LMI|IVF|HNSW)(?:-\d+)?-(\d+)", d)
        w, seed, arm, job = m.groups()
        summary = json.load(open(os.path.join(d, "run", "summary.json")))
        rows = [json.loads(x) for x in open(os.path.join(d, "run", "batches.jsonl"))]
        maint = [r["ingest_seconds"] for r in rows if r["batch"] >= 1]
        last = rows[-1]
        idx = sum(seg_bytes(s, summary.get("system"), arm) for s in last["segments"])
        out.append({"workload": w, "seed": int(seed), "arm": arm, "job": job,
                    "maintenance_seconds_total": sum(maint), "maintenance_seconds_per_batch": sum(maint) / len(maint),
                    "maintenance_batches": len(maint), "final_live": last["live"],
                    "index_overhead_bytes_estimate": idx,
                    "index_overhead_bytes_per_live_point": idx / max(1, last["live"]),
                    "vector_storage_bytes": last["live"] * D * 2})
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
