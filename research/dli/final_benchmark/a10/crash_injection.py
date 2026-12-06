"""A15 crash injection (PREREGISTRATION.md A15, written 2026-12-06 before any trial).

    crash_injection.py --bin QDRANT --work DIR --plan PLAN_DIR --corpus F16 --config COLLECTION.json --arm dli|cli
                       --out OUT_DIR [--port 26433]

Runs one research server on local storage, replays the plan through REST as the A10.3 driver does, and SIGKILLs the
server at the protocol's kill points:
  K1  right after an acknowledged write (`wait=true` returned): the first insert chunk of every batch;
  K2  (dli) while a DLI shard reports maintenance running or scheduled > published;
  K3  (cli) a fixed delay after `POST .../research/cli_step` was sent: 0, 50, 100, 200, 400, 800, 1600 ms, every batch.
After each kill the server restarts on the same storage and the criteria are checked:
  1 recovery (ready within 10 min; no maintenance error in telemetry), 2 durability (live set = the acknowledged
  writes), 3 correctness (learned search at the exhaustive budget = exact search for every query),
and at the end of the plan 4 liveness (maintenance completes; criterion 3 again). Every trial goes to trials.jsonl.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import a10_3_driver as D  # noqa: E402

EXHAUSTIVE = 2_000_000
DELAYS_MS = [0, 50, 100, 200, 400, 800, 1600]
COLLECTION = "crash"


class Server:
    def __init__(self, binary, work, port):
        self.binary, self.work, self.port = binary, Path(work), port
        self.url = f"http://127.0.0.1:{port}"
        self.proc = None
        self.starts = 0

    def start(self, limit_s=600):
        env = dict(os.environ,
                   QDRANT__SERVICE__HTTP_PORT=str(self.port), QDRANT__SERVICE__GRPC_PORT=str(self.port + 1),
                   QDRANT__SERVICE__HARDWARE_REPORTING="true", QDRANT__SERVICE__MAX_REQUEST_SIZE_MB="512",
                   QDRANT__TELEMETRY_DISABLED="true", QDRANT__STORAGE__STORAGE_PATH=str(self.work / "storage"),
                   QDRANT__STORAGE__SNAPSHOTS_PATH=str(self.work / "snapshots"),
                   QDRANT_LMI_SAMPLE_BUDGET_BYTES="2000000000", QDRANT_DLI_BUILD_CPUS="4", OMP_NUM_THREADS="4",
                   QDRANT__LOG_LEVEL="WARN")
        self.starts += 1
        log = open(self.work / f"server-{self.starts:03d}.log", "w")
        self.proc = subprocess.Popen([self.binary], cwd=self.work, env=env, stdout=log, stderr=subprocess.STDOUT)
        started = time.monotonic()
        while time.monotonic() - started < limit_s:
            if self.proc.poll() is not None:
                return False, time.monotonic() - started
            try:
                urllib.request.urlopen(f"{self.url}/readyz", timeout=5).read()   # plain text, not JSON
            except Exception:
                time.sleep(0.2)
                continue
            # The collection must be loaded too (after a restart).
            try:
                D.call("GET", f"{self.url}/collections/{COLLECTION}", timeout=5)
                return True, time.monotonic() - started
            except Exception:
                if self.starts == 1:
                    return True, time.monotonic() - started
                time.sleep(0.2)
        return False, time.monotonic() - started

    def kill(self):
        self.proc.send_signal(signal.SIGKILL)
        self.proc.wait()

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.kill()


def maintenance_errors(c, arm):
    blocks = D.find_dli(c.url, COLLECTION) if arm == "dli" else D.find_cli(c.url, COLLECTION)
    return [e for _, b in blocks for e in (b.get("errors") or [])], len(blocks)


# G1 tie tolerance of the final benchmark (PREREGISTRATION.md §2.3): ε = d · 2⁻²⁴ for cosine.
EPS = 768 * 2.0 ** -24


def correctness(c, queries):
    """Criterion 3 (A15): G1 recall of the learned search at the exhaustive budget against Qdrant's exact search is 30
    for every query. The G1 set is every exactly-searched point scoring within EPS of the exact 30th score (ties count
    as correct, as in every benchmark gate). A first version compared plain top-30 sets, stricter than the protocol;
    it reported near-ties as failures (A15 report)."""
    bad = []
    for qi, q in enumerate(queries):
        v = q.tolist()
        learned = D.call("POST", f"{c.base}/points/search", {"vector": v, "limit": D.TOP, "params": {"dli_budget": EXHAUSTIVE}})
        exact = D.call("POST", f"{c.base}/points/search", {"vector": v, "limit": 2 * D.TOP, "params": {"exact": True}})
        ex = exact["result"]
        s30 = ex[min(D.TOP, len(ex)) - 1]["score"]
        tie = {h["id"] for h in ex if h["score"] >= s30 - EPS}
        got = [h["id"] for h in learned["result"]][: D.TOP]
        g1 = min(D.TOP, len(set(got) & tie))
        want = min(D.TOP, len(ex))
        if g1 < want:
            bad.append({"query": qi, "g1": g1, "missing": sorted({h["id"] for h in ex[:D.TOP]} - set(got))[:5]})
    return bad


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--bin", required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--arm", choices=("dli", "cli"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--port", type=int, default=26433)
    a = p.parse_args(argv)
    a.work.mkdir(parents=True, exist_ok=False)
    a.out.mkdir(parents=True, exist_ok=False)
    plan = json.loads((a.plan / "plan.json").read_text())
    dim = int(plan.get("dim", 768))
    corpus = np.memmap(a.corpus, dtype="<f2", mode="r").reshape(-1, dim)
    queries = np.fromfile(a.plan / plan["batches"][0]["sets"]["test"]["queries"], "<f4").reshape(-1, dim)
    config = json.loads(a.config.read_text())
    chunk = json.loads(config["dli_experimental"])["buffer_capacity"] if a.arm == "dli" else 1
    srv = Server(a.bin, a.work, a.port)
    ok, _ = srv.start()
    assert ok, "first start failed"
    c = D.Cluster(srv.url, [srv.url], COLLECTION)
    D.call("PUT", c.base, {**config, "shard_number": 1})
    trials = open(a.out / "trials.jsonl", "w")
    live = set()
    n_trials = 0

    def check(kind, batch, extra):
        """Kill, restart, verify criteria 1-3; record the trial."""
        nonlocal n_trials
        t0 = time.monotonic()
        srv.kill()
        ok, ready_s = srv.start()
        rec = {"trial": n_trials, "kill": kind, "batch": batch, **extra, "ready_s": round(ready_s, 2), "recovery": ok}
        if ok:
            if a.arm == "dli":
                c.settle(1)
            errors, blocks = maintenance_errors(c, a.arm)
            got = D.live_digest(c.live_ids())
            want = D.live_digest(sorted(live))
            rec.update({"maintenance_errors": errors[:5], "telemetry_blocks": blocks,
                        "durability": got == want, "live": got[0], "expected_live": want[0]})
            bad = correctness(c, queries)
            rec.update({"correctness": not bad, "correctness_failures": bad[:5]})
            rec["recovery"] = ok and not errors and blocks == 1
        rec["pass"] = bool(rec["recovery"] and rec.get("durability") and rec.get("correctness"))
        rec["seconds"] = round(time.monotonic() - t0, 2)
        trials.write(json.dumps(rec) + "\n")
        trials.flush()
        print(json.dumps({k: rec[k] for k in ("trial", "kill", "batch", "pass")} | {k: rec[k] for k in ("delay_ms",) if k in rec}),
              flush=True)
        n_trials += 1
        return rec["pass"]

    for meta in plan["batches"]:
        b = meta["index"]
        d = a.plan / f"batch_{b:02d}"
        inserts = np.fromfile(d / "insert.u32", "<u4")
        k2_done = False
        k1_done = False
        for i, c0 in enumerate(range(0, len(inserts), chunk)):
            ids = inserts[c0: c0 + chunk]
            pts = [{"id": int(x), "vector": corpus[int(x) - 1].astype(np.float32).tolist()} for x in ids]
            # K2 watcher (dli): poll the shard's maintenance state every 20 ms from before the write until 30 s after it.
            seen, stop = threading.Event(), threading.Event()
            if a.arm == "dli" and not k2_done:
                def watch():
                    while not stop.is_set() and not seen.is_set():
                        try:
                            if any(x["running"] or x["scheduled"] > x["published"] for _, x in D.find_dli(srv.url, COLLECTION)):
                                seen.set()
                        except Exception:
                            pass
                        time.sleep(0.02)
                w = threading.Thread(target=watch, daemon=True)
                w.start()
            D.call("PUT", f"{c.base}/points?wait=true", {"points": pts})
            live |= {int(x) for x in ids}
            if a.arm == "dli" and not k2_done:
                seen.wait(30)
                stop.set()
                if seen.is_set():
                    check("K2", b, {"after_op": "insert", "ops_in_batch": i + 1})
                    k2_done = True
                    continue
            first = (not k1_done) if a.arm == "dli" else (c0 == 99)
            if first:
                check("K1", b, {"after_op": "insert", "ops_in_batch": i + 1})
                k1_done = True
            if a.arm == "dli":
                c.settle(1)
        if a.arm == "dli" and not k2_done:
            trials.write(json.dumps({"kill": "K2", "batch": b, "observed": False,
                                     "note": "maintenance never observed running in this batch"}) + "\n")
        deletes = np.fromfile(d / "delete.u32", "<u4")
        for c0 in range(0, len(deletes), D.DELETE_CHUNK):
            ids = [int(x) for x in deletes[c0: c0 + D.DELETE_CHUNK]]
            D.call("POST", f"{c.base}/points/delete?wait=true", {"points": ids})
            live -= set(ids)
        if a.arm == "dli":
            c.settle(1)
        else:
            for delay in DELAYS_MS:
                th = threading.Thread(target=lambda: _try_step(c), daemon=True)
                th.start()
                time.sleep(delay / 1000)
                check("K3", b, {"delay_ms": delay})
            _, steps = c.cli_step(1)          # liveness: a step after the last restart must succeed
    # Criterion 4: the plan completed; a final restart-free check of correctness and maintenance.
    if a.arm == "dli":
        c.settle(1)
    errors, blocks = maintenance_errors(c, a.arm)
    bad = correctness(c, queries)
    final = {"final": True, "maintenance_errors": errors[:5], "correctness": not bad,
             "durability": D.live_digest(c.live_ids()) == D.live_digest(sorted(live)),
             "live": len(live), "expected_last_batch_live": plan["batches"][-1]["live_count"]}
    final["pass"] = not errors and not bad and final["durability"] and len(live) == plan["batches"][-1]["live_count"]
    trials.write(json.dumps(final) + "\n")
    trials.close()
    srv.stop()
    rows = [json.loads(x) for x in open(a.out / "trials.jsonl")]
    t = [r for r in rows if "trial" in r]
    summary = {"arm": a.arm, "trials": len(t), "passed": sum(r["pass"] for r in t),
               "by_kill": {k: [sum(r["pass"] for r in t if r["kill"] == k), sum(1 for r in t if r["kill"] == k)]
                           for k in ("K1", "K2", "K3")},
               "k2_not_observed": [r["batch"] for r in rows if r.get("kill") == "K2" and r.get("observed") is False],
               "final": final}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


def _try_step(c):
    try:
        D.call("POST", f"{c.base}/research/cli_step", timeout=600)
    except Exception:
        pass   # the server was killed during the step


if __name__ == "__main__":
    main()
