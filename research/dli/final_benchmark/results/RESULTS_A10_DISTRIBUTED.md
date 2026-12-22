# A10.3 distributed scale, results (Qdrant multi-node cluster)

> **DLI-best latency is being rerun (2026-12-22). Do not cite it from this page.** The runs behind it had a configuration error
> (`materialize_topk: false`: the search built a full hit for every scored vector, not only the 30 results), which made DLI-best
> slower than it is; a local test showed about 4-5x. [PREREGISTRATION.md](../PREREGISTRATION.md) A17,
> [dated note](../protocol/DLI_TOPK_RERUN_2026-12-22.md).
> **Affected:** every DLI-best latency (§2), the four Family D latency rows with DLI-best (§1) with their decisions, and the latency readings in §3.
> **Not affected:** all work rows and decisions; HNSW's latency.

**Status: COMPLETE (2026-12-06).** Analysis agreed by two independent analyzers (A9.6d, A10.4): the PostgreSQL side's
analyzer (job 26326767) admitted the same 19 runs with its own gate and recomputed all 18 Family D rows: 552 numeric
checks, maximum relative difference 3.15e-14, no decision mismatch. Its output hashes were committed before it
opened ours; its first comparison flagged 24 differences in two optional fields that only one side writes, and the
schema-only correction is disclosed (PostgreSQL repo `docs/research/A10_3_INDEPENDENT_READINESS_2026-12-06.md`).
- **Protocol.** [PREREGISTRATION.md](../PREREGISTRATION.md) §A10.3, A10.3a (nodes shared, per-job ports), A10.3b (96 GB
  and 8 CPUs per node), A10.4. Estimator `../analyze_final.py` unchanged, with the C1 exact 0.90 rule.
- **Design.** A real Qdrant cluster (Raft, peer-to-peer gRPC) on S PBS nodes, S ∈ {1, 2, 4}; one shard per node,
  points placed by Qdrant's hash; queries sent to node 1, which fans out and merges. Arms DLI-best and HNSW (m = 16).
  The primary W1 plan (insert-only, 100K + 20 × 45K, seed 20261201), test panel (1,000 queries), batches 1–20.
- **Measures.** Work = vectors scored, summed over shards by Qdrant (`dli_scored` for DLI-best, `vectors_scored` for
  HNSW). Latency = median client latency over REST at the W@0.90 grid point. R(X, Y) = mean_t X / mean_t Y,
  paired batch-stratified query bootstrap (10,000 resamples, seed 20261204, restarted per comparison), §5.2 rule
  with the A2 upper-bound rule.
- **S = 8** was optional (added only with time to spare after the gate) and was not scheduled; its 6 cells are
  reported as not run.

## 0. Jobs, gates and analysis
- **Feasibility gate (A10.3):** passed on 4 Dec (26276908; 26270001 failed in its start script, fixed): 24,192 of
  24,192 rows equal to the in-process 2-shard reference.
- **19 run jobs** (manifest `../a10/PBS_MANIFEST.json`): DLI-best S = 1 in eight 125-query parts, S = 2 and S = 4 in four
  250-query parts each; HNSW S = 1, 2, 4 on the whole panel. Every part replays the full stream and times only its
  query range; parts are merged per batch before the knob is chosen.
  - **Every node of every run was an AMD EPYC 7543**, so S = 1, 2 and 4 are compared on one CPU model.
  - **Failures and reruns, all recorded:** 26295510/11 failed at cluster start (a sister node handed the head node's
    scratch path; fixed `fe1c14a24`, resubmitted); the four S = 1 DLI-best 250-query parts were cancelled after 3
    batches on a walltime projection and split into 125-query parts; three queued S = 4 runs were resubmitted with
    the persist fix.
  - **Cleanup fault:** 16 runs exited 1 in the final persist step, after their gates (the servers were stopped after
    hashing; fixed `42999be7a`, and the three runs on the fix wrote `COMPLETE.json`). Their data and gates are
    complete; admission excludes only the server logs from their checksums.
- **Analysis:** job 26326666 (`../a10/pbs/a10_3_analyze.pbs`, inputs `../a10/a10_3_inputs.json` at `54b937946`). Admission
  re-checked all 19 runs (checksums, and `a10_3_run_gates.py` on the published plan: ledger, completeness, known answer
  at the exhaustive knob, work recorded, DLI route): **19 of 19 pass**. Output `A10_3.json` (sha256 `5bb7f74d…ab63`):
  12 comparisons run, each attaining all 20 batches with no resample failing to reach 0.90.

## 1. Family D (18; R [95% CI], decision)
| Comparison | Work | Latency |
|---|---|---|
| DLI-best S = 2 / S = 1 | 2.19 [2.16, 2.23] **worse** | 1.091 [1.086, 1.095] **worse** |
| DLI-best S = 4 / S = 1 | 2.56 [2.53, 2.60] **worse** | 0.647 [0.644, 0.650] **better** |
| HNSW S = 2 / S = 1 | 1.958 [1.956, 1.959] not decidable (upper bound) | 1.089 [1.083, 1.093] not decidable (upper bound) |
| HNSW S = 4 / S = 1 | 3.219 [3.216, 3.221] not decidable (upper bound) | 1.094 [1.088, 1.099] not decidable (upper bound) |
| DLI-best / HNSW at S = 2 | 2.25 [2.22, 2.29] **worse** | 10.04 [10.01, 10.08] **worse** |
| DLI-best / HNSW at S = 4 | 1.60 [1.58, 1.62] **worse** | 5.93 [5.91, 5.95] **worse** |
| every S = 8 cell (6) | not run | not run |

Decisions: 7 worse, 1 better, 4 not decidable (upper bound), 6 not run. Bonferroni intervals are in `A10_3.json`.

## 2. Per arm (descriptive)
Mean over batches 1–20 of the per-batch value at the W@0.90 grid point.

| Arm | S | Work (vectors scored, all shards) | Latency (ms, client, median per batch) |
|---|---:|---:|---:|
| DLI-best | 1 | 16,830 | 33.2 |
| DLI-best | 2 | 36,870 | 36.2 |
| DLI-best | 4 | 43,130 | 21.5 |
| HNSW | 1 | 8,354 † | 3.31 |
| HNSW | 2 | 16,350 † | 3.61 |
| HNSW | 4 | 26,890 † | 3.62 |

† HNSW reaches 0.90 at its smallest ef (30) in most batches (`upper_bound`, A2): its true W is lower.

- **The server path reproduces the in-process benchmark.** DLI-best's work at S = 1 (16,830) matches the primary's W1
  value (16,829, in-process harness); the feasibility gate had already shown row-for-row equality on the smoke plan.

## 3. What the results show
- **Sharding multiplies DLI-best's work.** At W@0.90 the cluster scores 2.2× (S = 2) and 2.6× (S = 4) the vectors of a
  single node: each shard holds a fraction of the data in its own hierarchy, and reaching the same recall after the
  merge costs more scoring in total than one hierarchy over all the data. The growth is about S at S = 2 and well
  below S at S = 4. A10.3 does not separate the causes (per-shard routing, budget per shard, merge).
- **Latency follows the work per shard, not the total.** Shards search in parallel on their own nodes. From the means
  in §2 (ratios of means, not a separate estimate): at S = 4 each shard scores about 10,800 vectors, fewer than the
  single node's 16,830, and the request is 35% faster (R 0.65, the only "better" cell); at S = 2 each shard scores
  about 18,400, more than one node, and the request is 9% slower (R 1.09).
- **HNSW's growth with S is its unindexed tail, multiplied.** In every HNSW run each shard keeps a plain, unindexed
  segment of recent points (S = 1: 5,000–10,000 points at batches 1, 10 and 20; S = 4: 2,300–9,100 on the shard inspected, from the per-batch
  topology the driver records), which every query scans in full. One tail at S = 1 and four at S = 4 are consistent
  with work rising about as fast as S (1.96×, 3.22×), while its graph search stays small. This is the
  lifecycle cost seen in the primary (`RESULTS_PRIMARY.md` §3a); the in-process W1 runs scored no plain segment (A12), consistent
  with HNSW's W1 work there being about 619, not 8,354. Since HNSW is `upper_bound`, its S comparisons are not decidable.
- **HNSW stays far faster, but the gap narrows with S.** DLI-best needs 2.0× (S = 1, descriptive), 2.25× (S = 2) and
  1.60× (S = 4) HNSW's work, and its latency is 10.0×, 10.0× and 5.9× HNSW's. HNSW's latency is flat at about
  3.3–3.6 ms, consistent with its requests costing mostly fixed overhead (REST, fan-out and merge), while DLI-best's
  per-shard search shrinks with S.

## 4. Limits (what it may claim)
- **One corpus at 1M, one workload (insert-only W1), one seed;** S ≤ 4. Whether the per-shard latency gain continues
  beyond S = 4, or at larger data, is not tested.
- **Latency is client-side over REST** on nodes that may be shared with other jobs (A10.3a): it includes HTTP, JSON and
  network fan-out, and co-located load. Ratios within this study are comparable (one CPU model, the same path);
  absolute values are not comparable with A11's in-process latencies.
- **HNSW's work is an upper bound** at most batches (A2) and includes Qdrant's per-shard unindexed tails at the
  server's indexing threshold; a different threshold would change its absolute work.
- **No shard transfer, replication or recovery** is exercised (A10.3 lifecycle): each shard is created on its node and
  stays there.
- **PostgreSQL:** the PostgreSQL mirror (D-PG) is a separate study with its own gate (2026-12-20); this document is the
  Qdrant answer only.
