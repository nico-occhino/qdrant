"""A9 stored-vector oracle gate (PREREGISTRATION.md A9.3 and A9.6): `oracle_check.py` for any dimension and metric.

    python3 -I a9_oracle_check.py --plan PLAN_DIR --corpus F16 --run ARM_OUTPUT_DIR [--out FILE]

For each `batch_XX/stored_sample.bin` (records of id: u64 LE, then d × f16 LE), the vectors read back from the
collection's storage are compared bit for bit with the planner's stored-representation model
(`a9_plan.stored`): Qdrant's AVX Cosine preprocessing then f16 for cosine, the Float16 row itself for Euclidean and
inner product. The gate passes iff every sampled vector of every sampled batch is bit-identical.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("a9_plan", HERE / "a9_plan.py")
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)


def read_sample(path, d):
    raw = np.fromfile(path, dtype=np.uint8)
    rec = 8 + 2 * d
    assert raw.size % rec == 0, f"{path}: truncated record"
    r = raw.reshape(-1, rec)
    return r[:, :8].copy().view("<u8").ravel(), r[:, 8:].copy().view("<f2").reshape(-1, d)


def check(corpus, run_dir, metric):
    d = corpus.shape[1]
    out = []
    for f in sorted(Path(run_dir).glob("batch_*/stored_sample.bin")):
        ids, got = read_sample(f, d)
        model, _ = A.stored(corpus[ids.astype(np.int64) - 1], np.ones((1, d), np.float32), metric)
        same = np.all(got.view("<u2") == np.asarray(model, dtype=np.float16).view("<u2"), axis=1)
        out.append({"batch": f.parent.name, "sampled": int(len(ids)), "identical": int(same.sum())})
    return {"metric": metric, "dim": d, "batches": out,
            "pass": bool(out) and all(b["identical"] == b["sampled"] and b["sampled"] > 0 for b in out)}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--plan", type=Path, required=True)
    a.add_argument("--corpus", type=Path, required=True)
    a.add_argument("--run", type=Path, required=True)
    a.add_argument("--out", type=Path)
    args = a.parse_args()
    plan = json.loads((args.plan / "plan.json").read_text())
    corpus = np.memmap(args.corpus, dtype="<f2", mode="r").reshape(-1, plan["dim"])
    result = check(corpus, args.run, plan["metric"])
    text = json.dumps(result, indent=1)
    if args.out:
        args.out.write_text(text)
    print(text)
    sys.exit(0 if result["pass"] else 1)


if __name__ == "__main__":
    main()
