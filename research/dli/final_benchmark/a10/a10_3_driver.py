"""A10.3 client driver: replay a final-benchmark plan against a running research Qdrant (single node or cluster).

    a10_3_driver.py --url http://HOST:6333 --nodes http://H1:6333,http://H2:6333 --plan PLAN_DIR --corpus F16
                    --config COLLECTION.json --out RUN_DIR [--shards S] [--sets val] [--budgets 1000,...]
                    [--max-batches N] [--collection a10d]

PREREGISTRATION.md A10.3, item 4. It mirrors the in-process harness (`dli_phase3_workload`):
* the collection is created once from COLLECTION.json, the harness's own config dump (`collection_config.json`:
  vectors, optimizers, `dli_experimental`), with `shard_number` = S, so both run the same configuration;
* per batch, inserts go in chunks of the DLI buffer capacity, each chunk as ONE upsert request (the harness applies
  each chunk as one update, and DLI maintenance observes once per update; needs `service.max_request_size_mb`
  above the chunk's JSON size, about 40 MB for 5,000 768-d points), and deletes in chunks of 10,000; after each chunk the
  driver waits for DLI maintenance to settle on every node, exactly as `settle_dli_maintenance`: no shard running,
  scheduled = published, no error; then one no-op update (delete by filter `has_id: [0]`, never a point id) makes
  every shard observe once more, as `local_dli_observe_for_test`, and the state must be unchanged 100 ms later;
* after the writes, the live set (count and sha256 of the sorted u32 ids) must equal the plan's;
* every query of each set is sent at each budget (`params.dli_budget`), limit 30. A row records recall30_g1 against
  the plan's tie set (`recall_g1` of the harness), recall30 against the gold, `scored_total` = the response's
  `usage.hardware.dli_scored` (summed by Qdrant over all shards), and the client latency;
* no query may leave the learned route except with reason `no_learned_member` (the shard has no learned level yet)
  or `no_learned_bucket` (the budget selects only the Plain buffer); that exact search is counted in `dli_scored`.
  From the per-shard
  `fallback_reasons` in telemetry.
Rows go to RUN_DIR/batch_NN/rows.jsonl in the harness's format; RUN_DIR/batches.jsonl logs each batch.

Main runs (A10.3 estimands, added 2026-12-04):
* `--arm hnsw`: the collection config is the harness's HNSW config (`DLI_A10_3_CONFIG_ONLY`); writes run with Qdrant's
  optimizers concurrent and the batch settles as `settle_static_optimizers` (every node's collection green on two
  polls 1 s apart). Knobs are `hnsw_ef`; work is `usage.hardware.vectors_scored` (the HNSW harness's guarded count,
  summed over shards); a last row per query is Qdrant's exact search (policy `server_hnsw_exact`, budget 0), the
  known answer. Each node's segment topology is logged per batch.
* `--queries lo:hi`: only that query range is evaluated (24 h rule); every part replays the full stream.
* `--timed`: after the work pass, one untimed warm pass and one timed pass (RUN_DIR/batch_NN/timed_rows.jsonl), as A11;
  the timed answers must equal the work pass's.

A14.3 (frozen 2026-12-06), `--arm cli`: the collection config is the CLI harness's (`cli_collection_workload` with
DLI_A10_3_CONFIG_ONLY=1: vectors, optimizers, `cli_experimental`). As that harness, inserts go one point per request
in plan order (each shard's CLI then sees the harness's order) and deletes in chunks of 10,000; after the batch's
writes the driver calls `POST /collections/{c}/research/cli_step` on every node (research server, feature
`cli-research`), which runs one maintenance step on each shard the node holds; every shard must be stepped exactly
once, without error, before evaluation. Knobs are `dli_budget` (policy `server_cli`); work is `usage.hardware.dli_scored`.
Each shard's CLI diagnostics (telemetry `local.cli`) are logged per batch.
"""
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

import numpy as np

TOP = 30
DELETE_CHUNK = 10_000


def call(method, url, body=None, timeout=3600):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def recall_g1(returned, ties):
    seen = set()
    return min(TOP, sum(1 for i in returned[:TOP] if i in ties and not (i in seen or seen.add(i))))


def live_digest(ids):
    ids = np.sort(np.asarray(ids, dtype="<u4"))
    return len(ids), hashlib.sha256(ids.tobytes()).hexdigest()


def find_dli(node, collection):
    """Per-shard `dli` telemetry blocks of one collection on one node."""
    t = call("GET", f"{node}/telemetry?details_level=3")["result"]
    out = []
    for c in t["collections"].get("collections", []):
        if c.get("id") != collection:
            continue
        for shard in c.get("shards", []):
            local = shard.get("local") or {}
            if local.get("dli") is not None:
                out.append((shard.get("id"), local["dli"]))
    return out


def find_cli(node, collection):
    """Per-shard `cli` telemetry blocks of one collection on one node (A14.3)."""
    t = call("GET", f"{node}/telemetry?details_level=3")["result"]
    out = []
    for c in t["collections"].get("collections", []):
        if c.get("id") != collection:
            continue
        for shard in c.get("shards", []):
            local = shard.get("local") or {}
            if local.get("cli") is not None:
                out.append((shard.get("id"), local["cli"]))
    return out


def check_cli_steps(results, shards):
    """Every shard stepped exactly once over all nodes, without error; returns {shard: step entry}."""
    done = {}
    for node, entries in results:
        for e in entries:
            if not e.get("local"):
                continue
            assert "error" not in e, f"CLI step failed on {node}: {e}"
            assert e["shard"] not in done, f"shard {e['shard']} stepped twice"
            done[e["shard"]] = {**e, "node": node}
    assert sorted(done) == list(range(shards)), f"CLI steps covered shards {sorted(done)}, expected {shards}"
    return done


class Cluster:
    def __init__(self, url, nodes, collection):
        self.url, self.nodes, self.collection = url, nodes, collection
        self.base = f"{url}/collections/{collection}"

    def dli(self):
        out = []
        for n in self.nodes:
            out += find_dli(n, self.collection)
        return out

    def settle_optimizers(self, limit_s=4 * 3600):
        """`settle_static_optimizers`: every node's view of the collection green on two polls 1 s apart."""
        started, green = time.monotonic(), 0
        while True:
            assert time.monotonic() - started < limit_s, "optimizers did not settle"
            infos = [call("GET", f"{n}/collections/{self.collection}")["result"] for n in self.nodes]
            for i in infos:
                assert not (isinstance(i.get("optimizer_status"), dict) and "error" in i["optimizer_status"]), i
            green = green + 1 if all(i["status"] == "green" for i in infos) else 0
            if green >= 2:
                return time.monotonic() - started
            time.sleep(1)

    def topology(self):
        out = {}
        for n in self.nodes:
            t = call("GET", f"{n}/telemetry?details_level=4")["result"]   # segments appear at level 4
            for c in t["collections"].get("collections", []):
                if c.get("id") == self.collection:
                    out[n] = [{"shard": sh.get("id"), "segments": [
                        {k: (seg.get("info") or {}).get(k) for k in
                         ("segment_type", "num_vectors", "num_points", "num_indexed_vectors", "num_deleted_vectors",
                          "is_appendable")} for seg in (sh.get("local") or {}).get("segments", [])]}
                        for sh in c.get("shards", [])]
        return out

    def settle(self, shards, limit_s=4 * 3600):
        started = time.monotonic()
        while True:
            assert time.monotonic() - started < limit_s, "DLI maintenance did not settle"
            before = self.dli()
            assert len(before) == shards, f"expected DLI telemetry from {shards} shards, got {len(before)}"
            for _, d in before:
                assert not d["errors"], f"DLI maintenance failed: {d}"
            if any(d["running"] or d["scheduled"] > d["published"] for _, d in before):
                time.sleep(0.05)
                continue
            call("POST", f"{self.base}/points/delete?wait=true",
                 {"filter": {"must": [{"has_id": [0]}]}})
            time.sleep(0.1)
            after = self.dli()
            key = lambda xs: sorted((i, d["scheduled"], d["published"], d["running"]) for i, d in xs)
            if key(after) == key(before):
                return

    def cli(self):
        out = []
        for n in self.nodes:
            out += find_cli(n, self.collection)
        return sorted(out, key=lambda x: x[0])

    def cli_step(self, shards):
        """A14.3: one maintenance step on every shard, all nodes in parallel; returns (seconds, {shard: entry})."""
        started = time.monotonic()
        with ThreadPoolExecutor(len(self.nodes)) as ex:
            res = list(ex.map(lambda n: (n, call("POST", f"{n}/collections/{self.collection}/research/cli_step")["result"]),
                              self.nodes))
        return time.monotonic() - started, check_cli_steps(res, shards)

    def fallbacks(self):
        total = {}
        for _, d in self.dli():
            for k, v in d["fallback_reasons"].items():
                total[k] = total.get(k, 0) + v
        return total

    def live_ids(self):
        ids, offset = [], None
        while True:
            body = {"limit": 10_000, "with_payload": False, "with_vector": False}
            if offset is not None:
                body["offset"] = offset
            r = call("POST", f"{self.base}/points/scroll", body)["result"]
            ids += [p["id"] for p in r["points"]]
            offset = r.get("next_page_offset")
            if offset is None:
                return ids


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True)
    p.add_argument("--nodes", required=True)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--sets", default="val")
    p.add_argument("--budgets", default="1000,2000,3500,5000,7000,10000,14000,20000,28000,40000,50000,56000,"
                                        "80000,113000,160000,226000,320000,2000000")
    p.add_argument("--max-batches", type=int, default=10 ** 9)
    p.add_argument("--collection", default="a10d")
    p.add_argument("--arm", choices=("dli", "hnsw", "cli"), default="dli")
    p.add_argument("--queries", default=None, help="lo:hi, the query range evaluated (default all)")
    p.add_argument("--timed", action="store_true")
    p.add_argument("--eval-from", type=int, default=0,
                   help="evaluate batches >= N only; earlier batches are replayed (writes, maintenance, live-set check) "
                        "and logged with evaluated=false (resuming a run cut short at batch N, 2026-12-08)")
    a = p.parse_args(argv)
    dli = a.arm == "dli"
    cli = a.arm == "cli"
    lo, hi = (int(x) for x in a.queries.split(":")) if a.queries else (0, 10 ** 9)
    a.out.mkdir(parents=True, exist_ok=False)
    plan = json.loads((a.plan / "plan.json").read_text())
    dim = int(plan.get("dim", 768))
    corpus = np.memmap(a.corpus, dtype="<f2", mode="r").reshape(-1, dim)
    config = json.loads(a.config.read_text())
    if dli:
        buffer_capacity = json.loads(config["dli_experimental"])["buffer_capacity"]
    elif cli:
        assert config.get("cli_experimental") and config.get("dli_experimental") is None, "the CLI arm's config"
        buffer_capacity = 1  # one point per request, as the CLI harness (Stage C order)
    else:
        assert config.get("dli_experimental") is None, "the HNSW arm's config must not enable the DLI"
        config = {k: v for k, v in config.items() if k != "dli_experimental"}
        buffer_capacity = 5_000  # the harness's insert chunk for the static/HNSW systems
    budgets = [int(b) for b in a.budgets.split(",")]
    sets = a.sets.split(",")
    c = Cluster(a.url, a.nodes.split(","), a.collection)

    body = dict(config)
    body["shard_number"] = a.shards
    call("PUT", c.base, body)
    log = open(a.out / "batches.jsonl", "w")
    for meta in plan["batches"][: a.max_batches]:
        b = meta["index"]
        d = a.plan / f"batch_{b:02d}"
        started = time.monotonic()
        inserts = np.fromfile(d / "insert.u32", "<u4")
        for c0 in range(0, len(inserts), buffer_capacity):
            chunk = inserts[c0: c0 + buffer_capacity]
            points = [{"id": int(x), "vector": corpus[int(x) - 1].astype(np.float32).tolist()} for x in chunk]
            call("PUT", f"{c.base}/points?wait=true", {"points": points})
            if dli:
                c.settle(a.shards)
        deletes = np.fromfile(d / "delete.u32", "<u4")
        for c0 in range(0, len(deletes), DELETE_CHUNK):
            call("POST", f"{c.base}/points/delete?wait=true", {"points": [int(x) for x in deletes[c0: c0 + DELETE_CHUNK]]})
            if dli:
                c.settle(a.shards)
        writes_s = time.monotonic() - started
        steps = {}
        if cli:
            settle_s, steps = c.cli_step(a.shards)
        else:
            settle_s = 0.0 if dli else c.settle_optimizers()
        live = live_digest(c.live_ids())
        assert live == (meta["live_count"], meta["live_sha256"]), f"batch {b} live set {live}"
        if b < a.eval_from:   # replay only: the batch's state is reached and checked, nothing is evaluated
            log.write(json.dumps({"batch": b, "live": live[0], "live_sha256": live[1], "writes_seconds": writes_s,
                                  "settle_seconds": settle_s, "evaluated": False, "cli_steps": steps,
                                  "cli": c.cli() if cli else []}) + "\n")
            log.flush()
            print(json.dumps({"batch": b, "writes_s": round(writes_s, 1), "evaluated": False}), flush=True)
            continue
        fallbacks_before = c.fallbacks() if dli else {}
        out = a.out / f"batch_{b:02d}"
        out.mkdir()
        rows = open(out / "rows.jsonl", "w")
        eval_started = time.monotonic()
        if cli:
            grid = [("server_cli", k, {"dli_budget": k}) for k in budgets]
        else:
            grid = [(("server" if dli else "server_hnsw"), k, {"dli_budget": k} if dli else {"hnsw_ef": k}) for k in budgets]
        if not dli and not cli:
            grid.append(("server_hnsw_exact", 0, {"exact": True}))
        work_key = "dli_scored" if (dli or cli) else "vectors_scored"
        recalls = {}
        loaded = []
        for s in sets:
            e = meta["sets"][s]
            q = np.fromfile(a.plan / e["queries"], "<f4").reshape(-1, dim)
            gold = np.fromfile(a.plan / e["gold"], "<u8").reshape(-1, TOP)
            tie = np.fromfile(a.plan / e["tie"], "<u8")
            off = np.fromfile(a.plan / e["tie_offsets"], "<u8").astype(np.int64)
            loaded.append((s, q, gold, tie, off))

        def search(vec, params):
            t0 = time.perf_counter_ns()
            r = call("POST", f"{c.base}/points/search", {"vector": vec, "limit": TOP, "params": params})
            return r, time.perf_counter_ns() - t0

        for s, q, gold, tie, off in loaded:
            for qi in range(max(lo, 0), min(hi, len(q))):
                ties = set(tie[off[qi]: off[qi + 1]].tolist())
                for policy, knob, params in grid:
                    r, elapsed = search(q[qi].tolist(), params)
                    ids = [h["id"] for h in r["result"]]
                    hw = (r.get("usage") or {}).get("hardware") or {}
                    assert work_key in hw, f"{work_key} missing: hardware reporting must be enabled (research build)"
                    g1 = recall_g1(ids, ties)
                    recalls[(s, qi, policy, knob)] = g1
                    rows.write(json.dumps({
                        "set": s, "query": qi, "policy": policy, "budget": knob, "k_eff": TOP,
                        "recall30": len(set(ids) & set(gold[qi].tolist())), "recall30_g1": g1,
                        "scored_total": hw[work_key], "elapsed_ns": elapsed}) + "\n")
        if a.timed:
            for s, q, gold, tie, off in loaded:          # warm pass, untimed
                for qi in range(max(lo, 0), min(hi, len(q))):
                    for policy, knob, params in grid:
                        search(q[qi].tolist(), params)
            with open(out / "timed_rows.jsonl", "w") as timed:
                for s, q, gold, tie, off in loaded:
                    for qi in range(max(lo, 0), min(hi, len(q))):
                        ties = set(tie[off[qi]: off[qi + 1]].tolist())
                        for policy, knob, params in grid:
                            r, elapsed = search(q[qi].tolist(), params)
                            g1 = recall_g1([h["id"] for h in r["result"]], ties)
                            assert g1 == recalls[(s, qi, policy, knob)], ("timed answer differs from the work pass",
                                                                         b, s, qi, policy, knob)
                            timed.write(json.dumps({"set": s, "query": qi, "policy": policy, "budget": knob,
                                                    "elapsed_ns": elapsed, "recall30_g1": g1}) + "\n")
        rows.close()
        fallbacks = {}
        if dli:
            after = c.fallbacks()
            fallbacks = {k: v - fallbacks_before.get(k, 0) for k, v in after.items() if v > fallbacks_before.get(k, 0)}
            assert set(fallbacks) <= {"no_learned_member", "no_learned_bucket"}, f"batch {b}: queries left the learned route: {fallbacks}"
        log.write(json.dumps({"batch": b, "live": live[0], "live_sha256": live[1], "writes_seconds": writes_s,
                              "settle_seconds": settle_s, "eval_seconds": time.monotonic() - eval_started,
                              "fallbacks": fallbacks, "shards": c.dli() if dli else [],
                              "cli_steps": steps, "cli": c.cli() if cli else [],
                              "topology": None if (dli or cli) else c.topology()}) + "\n")
        log.flush()
        print(json.dumps({"batch": b, "writes_s": round(writes_s, 1)}), flush=True)


if __name__ == "__main__":
    main()
