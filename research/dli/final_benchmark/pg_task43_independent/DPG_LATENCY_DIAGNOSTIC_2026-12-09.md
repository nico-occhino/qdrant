# D-PG latency diagnostic — 9 December 2026 (after the agreed check; changes no decision or rule)

Written by the Qdrant side after the D-PG independent check agreed (README, "D-PG comparison"). For the author and the
PostgreSQL side to decide on; nothing here amends the protocol.

## Observation
In four of the six D-PG latency comparisons the point estimate R lies outside its own 95% bootstrap interval
(DLI-best S=2/S=1 3.677 [3.692, 4.010]; HNSW S=2/S=1 26.675 [9.674, 20.789]; DLI-best/HNSW at S=2 1.388
[1.882, 4.031]; at S=4 0.886 [1.041, 1.574]). Both analyzers compute this. Qdrant's A14.3 (same estimator) does not
show it: all 16 point estimates lie inside narrow intervals.

## Cause: an allocation-dependent ~40 ms stall on some coordinator–shard connections
Diagnosed on the frontend from the admitted D-PG rows (`client_elapsed_ns`, `shard_server_ns`, `shard_client_ns`;
medians over every fifth row per part). The shard's own server time is unaffected; the gap between the coordinator's
round trip to a shard and that shard's server time is about 1–2 ms on some connections and about 37–40 ms on others:

| Part | Hosts | Shard server (ms) | Round-trip gap (ms) |
|---|---|---|---|
| HNSW S=2 q0–500 | hildor1, hildor2 | 2.0, 2.0 | 1.0, 1.3 |
| HNSW S=2 q500–1000 | haldan11, halmir24 | 2.2, 2.5 | 1.2, **37.2** |
| HNSW S=4 q500–1000 | zenon54, farin4, haldan1, haldan14 | 4.5, 3.4, 1.4, 3.4 | 3.9, **66.8**, 5.8, 6.1 |
| DLI-best S=2 q0–125 | halmir24, grogu6 | 49.2, 40.6 | 2.6, **37.9** |
| DLI-best S=2 q250–375 | haldan14, haldan3 | 17.5, 19.7 | 1.1, 1.5 |
| DLI-best S=4 q125–250 | adan42, haldan11, haldan2, haldan3 | 37.1, 33.8, 34.0, 34.3 | 1.6, **39.5, 40.1, 39.6** |
| DLI-best S=4 q875–1000 | haldan10, haldan3, haldan6, haldan7 | 14.5, 14.3, 17.2, 17.1 | 1.6, 1.9, 1.8, 1.6 |

(The first shard, apparently co-located with the coordinator, always shows a gap of 1–4 ms.) Within one batch the
query panel is split across parts that ran on different node sets, so one batch mixes queries with and without the
stall. HNSW S=2: about half of each batch near 2.7 ms and half near 38 ms; the batch median sits on the jump
(p45 2.9 ms, p50 37–38 ms), each resample's median falls in one mode or the other, and the interval cannot contain the
point estimate.

A stall near 40 ms is the signature of Nagle's algorithm meeting TCP delayed acknowledgement (Linux minimum delayed
ACK 40 ms) on a small-write/small-write/read exchange; that it appears on some host pairs and not others is consistent
with but does not prove this. Not verified here: the coordinator's socket options, and whether the stall follows
cluster boundaries.

## What it affects
- **Work (6 decided cells):** unaffected (summed shard `scored_total`).
- **Latency (6 decided cells):** confounded by node allocation; the measured latency of a distributed arm is dominated
  by whether its parts drew a stalling connection, not by the index. The latency decisions stand as computed under the
  frozen rules; they need at least a stated limitation.

## Options for the author (none taken)
1. Report the latency cells with this limitation and the per-part table.
2. A dated engineering note on the coordinator (e.g. TCP_NODELAY on its shard connections) and a latency-only rerun,
   declared as a rerun, before the freeze.
3. A descriptive per-part latency table (server time vs round trip) beside the family.

## Author decision, 9 December 2026
**Rerun with a fallback.** The PostgreSQL side reruns the 25 D-PG main parts with every node of a part (coordinator
and shards) in one cluster, declared as a rerun in a dated note before any new data; the original runs stay recorded.
Single-cluster placement is chosen because every single-cluster part in the original data showed a 1–2 ms round-trip
gap (all-haldan, all-adan, hildor+hildor), and it changes no code. Work counts are deterministic, so the rerun's work
values must equal the agreed originals (a check, not a new estimate); the latency cells are taken from the rerun.
If the rerun is not complete and cross-checked by **2 January 2027**, option 1 applies: the work cells as agreed,
the latency cells as computed here with this note as their stated limitation.

## Outcome and author decision, 11 December 2026
The single-cluster rerun (26424103–26424127) removed the stall: median shard round-trip gap 0.65–2.81 ms on every
shard of every part (PostgreSQL `rerun_check.json` `879efedb…ed02`). Its exact work check failed: work and recall
equal in 6 of 20 DLI-best parts, different in 14 DLI-best and all 5 HNSW parts. **The check was mis-specified by the
Qdrant side:** the decision of 9 December stated "work counts are deterministic", which does not hold for pgvector
HNSW (levels from an unseeded generator: every build is a different graph, documented in the PostgreSQL rehearsal of
7 December) nor, across nodes, for DLI-best retraining (the effect disclosed by the F-PG training-realisation note).
**Author's decision (11 Dec):** apply the preregistered fallback now. The six confirmatory latency cells are reported
from the original runs with the stall as a stated limitation (this note and its per-part table); the rerun's latency
is reported beside them as a **descriptive sensitivity analysis** (same estimator on the rerun's own data, no
decisions). No check or threshold is changed after the data. The work cells stay as agreed (5fb10dd28).
