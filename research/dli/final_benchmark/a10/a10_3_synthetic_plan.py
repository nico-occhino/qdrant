"""A small synthetic plan in the final-benchmark plan format, for local pipeline tests of the A10.3 driver and job.

    a10_3_synthetic_plan.py --out DIR [--rows 12000] [--dim 768] [--batches 3] [--queries 16] [--seed 1]

Writes DIR/corpus.f16 (row id i at offset (i - 1) * dim * 2) and DIR/plan/ (plan.json, batch_NN/insert.u32,
delete.u32, and one query set `test` per batch: queries, gold, tie, tie_offsets). Batch 0 inserts rows/batches
points; every later batch inserts as many and deletes 5% of the live set. Gold is the exact cosine top 30 over the
live points (float16 vectors as stored); the tie set is every live id scoring at least the 30th score (G1).
Pipeline checks only: no measurement uses it.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

TOP = 30


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rows", type=int, default=12_000)
    p.add_argument("--dim", type=int, default=768)
    p.add_argument("--batches", type=int, default=3)
    p.add_argument("--queries", type=int, default=16)
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)
    a.out.mkdir(parents=True, exist_ok=False)
    corpus = rng.standard_normal((a.rows, a.dim)).astype(np.float16)
    corpus.tofile(a.out / "corpus.f16")
    stored = corpus.astype(np.float32)
    stored /= np.linalg.norm(stored, axis=1, keepdims=True)
    plan_dir = a.out / "plan"
    plan_dir.mkdir()
    queries = rng.standard_normal((a.queries, a.dim)).astype(np.float32)
    (plan_dir / "test.queries.f32").write_bytes(queries.tobytes())
    qn = queries / np.linalg.norm(queries, axis=1, keepdims=True)
    per = a.rows // a.batches
    live, nxt, batches = [], 1, []
    for b in range(a.batches):
        d = plan_dir / f"batch_{b:02d}"
        d.mkdir()
        ins = np.arange(nxt, nxt + per, dtype="<u4")
        nxt += per
        dels = np.array([], dtype="<u4")
        if b > 0:
            dels = np.sort(rng.choice(np.array(live, dtype="<u4"), size=len(live) // 20, replace=False)).astype("<u4")
        ins.tofile(d / "insert.u32")
        dels.tofile(d / "delete.u32")
        live = sorted(set(live) - set(dels.tolist()) | set(ins.tolist()))
        ids = np.array(live, dtype=np.int64)
        scores = qn @ stored[ids - 1].T
        gold, tie, off = [], [], [0]
        for qi in range(a.queries):
            order = np.lexsort((ids, -scores[qi]))
            gold.append(ids[order[:TOP]])
            t = ids[scores[qi] >= scores[qi][order[TOP - 1]]]
            tie.extend(sorted(t.tolist()))
            off.append(len(tie))
        np.array(gold, dtype="<u8").tofile(d / "test.gold.u64")
        np.array(tie, dtype="<u8").tofile(d / "test.tie.u64")
        np.array(off, dtype="<u8").tofile(d / "test.tie_off.u64")
        digest = hashlib.sha256(np.array(live, dtype="<u4").tobytes()).hexdigest()
        batches.append({"index": b, "live_count": len(live), "live_sha256": digest, "sets": {"test": {
            "queries": "test.queries.f32", "gold": f"batch_{b:02d}/test.gold.u64", "tie": f"batch_{b:02d}/test.tie.u64",
            "tie_offsets": f"batch_{b:02d}/test.tie_off.u64", "n": a.queries}}})
    files = {str(f.relative_to(plan_dir)): hashlib.sha256(f.read_bytes()).hexdigest()
             for f in sorted(plan_dir.rglob("*")) if f.is_file()}
    (plan_dir / "plan.json").write_text(json.dumps({"dim": a.dim, "rows": a.rows, "synthetic": True,
                                                    "batches": batches, "files": files}, indent=1))
    print(json.dumps({"rows": a.rows, "batches": a.batches, "live": [x["live_count"] for x in batches]}))


if __name__ == "__main__":
    main()
