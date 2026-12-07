#!/usr/bin/env python3
"""A16 (PREREGISTRATION.md): move a DLI or CLI shard between two research-server nodes and check the pass criteria.

    shard_transfer_check.py --bin QDRANT --work DIR --config CONFIG.json --arm dli|cli
                            --method snapshot|stream_records [--writes] [--port 26000]

Starts two cluster nodes on this machine (fresh storage under DIR), creates the collection (one shard, replication
factor 1) from CONFIG (`snapshot_restore.rs::write_rest_configs`), loads 3,000 clustered points in 10 batches with
maintenance, deletes 300, records the answers, moves the shard to the other node (optionally while a writer upserts
batches of 10), and checks criteria 1-5. Writes DIR/result.json. Exit 0 = every criterion holds.
"""
import argparse
import hashlib
import json
import os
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

C = "transfer"
DIM, TOP, EXHAUSTIVE = 32, 10, 1_000_000
BUDGETS = [64, 400, EXHAUSTIVE]
EPS = DIM * 2.0 ** -24


def rows(n, seed):
    rng = np.random.default_rng(seed)
    centres = rng.uniform(-1, 1, (8, DIM))
    return np.stack([centres[i % 8] + 0.3 * rng.uniform(-1, 1, DIM) for i in range(n)]).astype(np.float32)


class Node:
    def __init__(self, binary, work, port):
        self.binary, self.work, self.port = binary, Path(work), port
        self.url = f"http://127.0.0.1:{port}"
        self.work.mkdir(parents=True)

    def start(self, bootstrap=None):
        env = dict(os.environ,
                   QDRANT__CLUSTER__ENABLED="true", QDRANT__CLUSTER__P2P__PORT=str(self.port + 2),
                   QDRANT__SERVICE__HTTP_PORT=str(self.port), QDRANT__SERVICE__GRPC_PORT=str(self.port + 1),
                   QDRANT__SERVICE__HARDWARE_REPORTING="true", QDRANT__TELEMETRY_DISABLED="true",
                   QDRANT__STORAGE__STORAGE_PATH=str(self.work / "storage"),
                   QDRANT__STORAGE__SNAPSHOTS_PATH=str(self.work / "snapshots"),
                   QDRANT_LMI_SAMPLE_BUDGET_BYTES="2000000000", QDRANT_DLI_BUILD_CPUS="2", OMP_NUM_THREADS="2",
                   QDRANT__LOG_LEVEL="INFO")
        args = [self.binary, "--uri", f"http://127.0.0.1:{self.port + 2}"]
        if bootstrap:
            args += ["--bootstrap", bootstrap]
        self.proc = subprocess.Popen(args, cwd=self.work, env=env, stdout=open(self.work / "server.log", "w"),
                                     stderr=subprocess.STDOUT)
        for _ in range(600):
            assert self.proc.poll() is None, f"node on {self.port} exited; see {self.work}/server.log"
            try:
                urllib.request.urlopen(f"{self.url}/readyz", timeout=5).read()
                return
            except Exception:
                time.sleep(0.2)
        raise AssertionError(f"node on {self.port} not ready")

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()

    def peer_id(self):
        return D.call("GET", f"{self.url}/cluster")["result"]["peer_id"]

    def shard_info(self):
        return D.call("GET", f"{self.url}/collections/{C}/cluster")["result"]


def search(base, v, budget):
    params = {"exact": True} if budget is None else {"dli_budget": budget}
    r = D.call("POST", f"{base}/points/search", {"vector": v, "limit": 2 * TOP if budget is None else TOP,
                                                 "params": params})
    hits = [(h["id"], h["score"]) for h in r["result"]]
    work = ((r.get("usage") or {}).get("hardware") or {}).get("dli_scored")
    return hits, work


def answers(base, queries):
    return [[search(base, q.tolist(), b) for b in BUDGETS] for q in queries]


def g1_failures(base, queries):
    bad = []
    for qi, q in enumerate(queries):
        v = q.tolist()
        learned, _ = search(base, v, EXHAUSTIVE)
        exact, _ = search(base, v, None)
        s10 = exact[min(TOP, len(exact)) - 1][1]
        tie = {i for i, s in exact if s >= s10 - EPS}
        g1 = min(TOP, len({i for i, _ in learned[:TOP]} & tie))
        if g1 < min(TOP, len(exact)):
            bad.append({"query": qi, "g1": g1})
    return bad


def live_ids(base):
    ids, offset = [], None
    while True:
        body = {"limit": 10_000, "with_payload": False, "with_vector": False}
        if offset is not None:
            body["offset"] = offset
        r = D.call("POST", f"{base}/points/scroll", body)["result"]
        ids += [p["id"] for p in r["points"]]
        offset = r.get("next_page_offset")
        if offset is None:
            return sorted(ids)


def digest(ids):
    return len(ids), hashlib.sha256(np.asarray(sorted(ids), dtype="<u8").tobytes()).hexdigest()


def upsert(base, first, vectors):
    pts = [{"id": first + i, "vector": v.tolist()} for i, v in enumerate(vectors)]
    D.call("PUT", f"{base}/points?wait=true", {"points": pts})


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--bin", required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--arm", choices=["dli", "cli"], required=True)
    p.add_argument("--method", choices=["snapshot", "stream_records"], required=True)
    p.add_argument("--writes", action="store_true")
    p.add_argument("--port", type=int, default=26000)
    a = p.parse_args(argv)
    a.work.mkdir(parents=True, exist_ok=False)
    nodes = [Node(a.bin, a.work / "node0", a.port), Node(a.bin, a.work / "node1", a.port + 10)]
    out = {"arm": a.arm, "method": a.method, "writes_during_transfer": a.writes, "criteria": {}}
    try:
        nodes[0].start()
        nodes[1].start(bootstrap=f"http://127.0.0.1:{a.port + 2}")
        for _ in range(300):
            if len(D.call("GET", f"{nodes[0].url}/cluster")["result"]["peers"]) == 2:
                break
            time.sleep(0.2)
        config = json.loads(a.config.read_text())
        config = {k: v for k, v in config.items() if v is not None}
        D.call("PUT", f"{nodes[0].url}/collections/{C}", {**config, "shard_number": 1, "replication_factor": 1})
        time.sleep(1)
        holder = [n for n in nodes if any(s["shard_id"] == 0 for s in n.shard_info()["local_shards"])]
        assert len(holder) == 1, "the shard lives on exactly one node"
        src = holder[0]
        dst = nodes[1] if src is nodes[0] else nodes[0]
        cluster = D.Cluster(src.url, [n.url for n in nodes], C)
        base = cluster.base

        def maintain(on=None):
            if a.arm == "dli":
                cluster.settle(1)
            else:
                r = D.call("POST", f"{(on or src).url}/collections/{C}/research/cli_step")["result"]
                assert any(e.get("local") and "error" not in e for e in r), r

        data = rows(3_000, 7)
        for b in range(10):
            upsert(base, 1 + 300 * b, data[300 * b: 300 * (b + 1)])
            if a.arm == "dli":
                maintain()
        if a.arm == "cli":
            maintain()
        D.call("POST", f"{base}/points/delete?wait=true", {"points": list(range(1, 301))})
        maintain()
        expected = set(range(301, 3_001))
        queries = rows(12, 99)
        before = answers(base, queries)

        # The transfer, optionally under writes.
        written, stop = [], threading.Event()

        def writer():
            extra, k = rows(5_000, 31), 0
            while not stop.is_set() and k < len(extra):
                upsert(base, 100_001 + k, extra[k: k + 10])
                written.extend(range(100_001 + k, 100_011 + k))
                k += 10

        thread = threading.Thread(target=writer) if a.writes else None
        if thread:
            thread.start()
            time.sleep(0.5)
        started = time.monotonic()
        D.call("POST", f"{nodes[0].url}/collections/{C}/cluster",
               {"move_shard": {"shard_id": 0, "from_peer_id": src.peer_id(), "to_peer_id": dst.peer_id(),
                               "method": a.method}})
        done = False
        while time.monotonic() - started < 600:
            si, di = src.shard_info(), dst.shard_info()
            if (not si["shard_transfers"] and not di["shard_transfers"] and not si["local_shards"]
                    and [s["state"] for s in di["local_shards"] if s["shard_id"] == 0] == ["Active"]):
                done = True
                break
            time.sleep(0.2)
        transfer_s = time.monotonic() - started
        if thread:
            time.sleep(0.5)
            stop.set()
            thread.join()
        out["transfer_seconds"] = round(transfer_s, 2)
        out["written_during_transfer"] = len(written)
        out["criteria"]["1_transfer"] = done
        assert done, f"transfer did not complete: src={src.shard_info()} dst={dst.shard_info()}"
        base = f"{dst.url}/collections/{C}"
        cluster = D.Cluster(dst.url, [n.url for n in nodes], C)
        expected |= set(written)

        ids = live_ids(base)
        out["live"] = digest(ids)
        out["criteria"]["2_durability"] = digest(ids) == digest(expected)

        after = answers(base, queries)
        bad_now = g1_failures(base, queries)
        out["fidelity_equal"] = after == before
        if a.method == "snapshot" and not a.writes:
            out["criteria"]["5_fidelity"] = after == before
        out["small_budget_work_after_transfer"] = [x[0][1] for x in after]

        # Further writes and maintenance on the target.
        upsert(base, 200_001, rows(300, 23))
        expected |= set(range(200_001, 200_301))

        def maintain_dst():
            if a.arm == "dli":
                cluster.settle(1)
            else:
                r = D.call("POST", f"{dst.url}/collections/{C}/research/cli_step")["result"]
                assert any(e.get("local") and "error" not in e for e in r), r

        maintain_dst()
        bad_later = g1_failures(base, queries)
        out["g1_failures"] = {"after_transfer": bad_now, "after_more_maintenance": bad_later}
        out["criteria"]["3_correctness"] = not bad_now and not bad_later
        live = len(live_ids(base))
        works = [search(base, q.tolist(), 64)[1] for q in queries]
        tele = D.find_dli(dst.url, C) if a.arm == "dli" else D.find_cli(dst.url, C)
        errors = [e for _, t in tele for e in (t.get("errors") or [])]
        out["target_live"], out["small_budget_work_after_maintenance"] = live, works
        out["target_telemetry_errors"] = errors
        out["criteria"]["4_learned_on_target"] = bool(tele) and not errors and all(
            w is not None and w < live for w in works)
        out["pass"] = all(out["criteria"].values())
    except Exception as e:  # a failed run is a finding: record it
        out["error"] = repr(e)
        out["pass"] = False
    finally:
        for n in nodes:
            n.stop()
        (a.work / "result.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("small_budget_work_after_transfer",)}, indent=1))
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
