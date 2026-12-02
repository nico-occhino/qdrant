# A10 draft: filter selectivity, memory budget and distributed scale (supervisor Task 4.3)

**Status: DRAFT (2026-12-02), not frozen.** No A10 code is written and no A10 data exist. Once the author freezes
it, it is copied into `PREREGISTRATION.md` as A10, as A9 was.

## A10.0 Why, and what it may claim
- **The source.** The supervisor's Task 4.3 asks for a benchmark that varies:
  - update and delete rate (done: primary W1–W5);
  - drift (done: W3 and A9's OOD dataset);
  - **filter selectivity, memory budget and distributed scale** (not done).
- **Uniform questions.** The same three questions are asked of the PostgreSQL implementation by its own agent,
  under its own preregistration.
- **What it may claim.** One corpus and one seed. The claims are about the conditions run, not about filtering,
  memory or distribution in general.
- **The corpus: the primary's SISAP23 LAION 1M.** It is the corpus the primary's arms, plans and gold were
  validated on, so A10's numbers sit directly beside the primary's. A9 datasets are not rerun.
- **Arms:** E1, DLI-best, HNSW (m = 16) and S-LMI/4, frozen as in A9.4. CLI and C-CLI are not run in A10.

## A10.1 Filter selectivity (F)
- **The filter.** Each point carries an integer payload r = hash(point id) mod 10,000, independent of its vector.
  This is the `ind` family of the 2026-11-19 filter study (`research/lmi/filtering/`).
  - A query with selectivity s filters on r < 10,000·s;
  - s ∈ {1, 0.3, 0.1, 0.03, 0.01, 0.003};
  - s = 1 is the unfiltered control and should reproduce the primary.
  - **Every arm** gets a Qdrant payload index on r. HNSW uses Qdrant's filterable HNSW, which includes its
    payload-based plan switch.
- **Gold.** Filtered G1: the stored-representation top 30 with the tie set, over the live points that match.
  - Recall uses k_eff = min(30, m), where m is the number of live matches; for s = 0.003 at 100K live points,
    m ≈ 300.
  - It is built by the planner, so new plan directories are needed: one per (workload, s).
- **Workloads:** W1 (insert-only) and W2 (constant size, 100% deletes), each 1 + 20 batches. The plan stream is
  the primary's (seed 20261201).
- **The metric.** W@0.90 under filtered G1 and latency at that point, exactly as §4/§5.
  - **Work** counts every vector scored, including the exact plan's scoring of the matches.
  - **Also recorded:** the share of queries taking each physical plan (exact or routed) and the routed plan's
    widenings.
- **Estimands, per (workload, s):**
  - **Family F-A:** R(DLI-best, E1), with the §5.1 rule;
  - **Family F-B:** R(DLI-best, HNSW) and R(DLI-best, S-LMI/4) on work and latency, with the §5.2 rule.
  - **Family sizes are fixed now:** F-A 12, F-B 48.
- **Engineering, the blocking item first:**
  1. **The budget under a filter.** The learned segment's filtered search ignores the request's budget: the routed
     plan always starts at the configured `nprobe` and doubles it until top-k is filled. To trace a W@0.90
     curve, the routed plan must take its starting probe width from the request, as the unfiltered path does.
     - **The widening safeguard stays.** It is what makes the last step exact.
     - **The exact plan** has a single cost point, so it needs no change.
     - **The research entry points already exist** (`filtered_plan_at`, `filtered_search_research`; static-LMI
       study 2026-11-19); A10 wires the same into the request path behind the research feature.
  2. **Payload:** harness inserts carry r; each collection creates the payload index on r before batch 0.
  3. **Filtered gold** in `fb_plan.py`, with known-answer tests at small n.
  4. **Gates as §6,** plus: at the exhaustive budget, filtered G1 recall = 1.0 for every arm and every s.
- **Jobs:** 4 arms × 2 workloads = 8. Each job sweeps all 6 selectivities in its evaluation phase, so the index is
  built once per arm.
  - **Cost:** about 6× the primary's evaluation time per batch. Job lengths are estimated from the primary's job
    logs before submission. Any job projected above 24 h is split into batch windows (24 h rule).

## A10.2 Memory budget (M)
- **The question.** When the memory available is smaller than vectors plus index, what Recall@30 and latency does
  each arm deliver, at the budget that reaches 0.90 with unlimited memory?
- **The setup.**
  - **Storage:** vectors on disk (memory-mapped, `on_disk: true`), HNSW graph on disk, learned-index files as Qdrant
    stores them.
  - **The cap:** the PBS job's memory limit. The cgroup counts page cache, so it caps the vector cache.
- **The snapshot:** the end of W1 (1M live points).
  - **Build job,** one per arm, with full memory: it builds the collection and saves its storage.
  - **Evaluation jobs,** one per (arm, budget): they reopen the saved storage read-only (the harness already
    supports `DLI_REOPEN_COLLECTION_ROOT`) and measure.
- **The budgets,** relative to each arm's footprint F (vectors plus index on disk) plus the measured process base
  B (harness, plan, gold; from a full-memory run): B + {1.0, 0.5, 0.25} · F.
- **Measured:**
  - Recall@30 and latency (p50, p95) at each arm's frozen unlimited-memory W@0.90 grid point;
  - latency cold (first pass) and warm (third pass);
  - major page faults (`/proc/self/stat`).
- **Arms:** DLI-best, HNSW and S-LMI/4. E1 adds nothing here: it has DLI-best's layout.
- **Estimands:** descriptive only, with no decision family. The question is a curve, and the budget levels are
  chosen by the design rather than by a hypothesis.
- **Rule exception.** The evaluation jobs must request less than 96 GB, because the budget is the job's memory
  limit. This needs the author's explicit exception to the 96 GB rule. Build jobs keep 96 GB.
- **Jobs:** 3 build jobs, plus 3 arms × 3 budgets = 9 evaluation jobs, all short.
- **The risk.** If the harness's own memory (plans and gold) is a large part of the budget, the cap squeezes the
  harness, not just the index. B is therefore measured first, and the budgets are set from it before any A10
  evaluation data.

## A10.3 Distributed scale (D): a real multi-node cluster, behind a feasibility gate
- **The question.** How do work, latency and maintenance change when the same data are split over S shards on S
  nodes, each shard with its own index, with queries fanned out over the network and merged?
- **The design (author's choice, 2026-12-02): a real Qdrant cluster.**
  - Qdrant runs in distributed mode (Raft, peer-to-peer gRPC) on S PBS nodes of one multi-node job.
  - The collection has S shards, one per node, with points placed by Qdrant's hash. Each shard runs its own
    E1/DLI-best hierarchy (or HNSW).
  - S ∈ {1, 2, 4}. S = 8 is added only if the gate below passes by 14 December with time to spare.
  - Queries are sent to one node, which fans out to the others.
- **What this needs, none of which exists today.** The DLI is reachable only from the in-process test harness:
  1. **The server build:** the `qdrant` binary built with the research features (`dli-research`, `lmi-training`).
  2. **Enabling DLI in a running server:** the coordinator is activated only by test code today
     (`FINAL_IMPLEMENTATION_STATUS.md`). A10 adds a research-only collection setting that enables it at
     collection creation.
  3. **The budget through the API:** a research field in `SearchParams` carrying the DLI budget and policy,
     passed through REST and through the internal gRPC that forwards a search to remote shards.
  4. **The client driver:** a Python driver that replays the plan's batches over REST, queries at each budget and
     writes the same `rows.jsonl` / `timed_rows.jsonl` as the harness. Work is the sum of the per-shard counters
     returned in a research response field.
  5. **Lifecycle:** no shard transfer or replication. Each shard is created on its node and stays there, so the
     unproven close/reopen recovery is not on the path.
- **The feasibility gate, frozen now.** By **14 December 2026**:
  - a 2-node PBS job runs the research server;
  - it creates a 2-shard DLI collection;
  - it ingests the 100K smoke plan;
  - at the exhaustive budget, its recall equals the in-process harness's on the same plan (G1 known answer 1.0);
  - its summed work counter matches the in-process 2-shard total on the same queries.
- **If the gate fails, or is not met by 14 December:** A10.3 falls back to the frozen local-shard design (below),
  and the failure and its cause are reported. No further multi-node attempt is made before the freeze.
- **Fallback, local shards on one node.** The in-process harness with `shard_number` S ∈ {1, 2, 4, 8} in one
  process. Network cost is excluded, and this is stated as a limit.
- **Workload, either way:** W1, 1 + 20 batches, primary plan stream.
- **The metric.** W@0.90 under G1, with work summed over shards. Also: end-to-end latency at the client (multi-node)
  or the fan-out latency (local), and maintenance seconds per batch, per shard and in total.
- **Estimands,** per S > 1 against S = 1 for the same arm, in Family D with the §5.2 rule on work and latency:
  - R(arm at S, arm at 1) for DLI-best and HNSW;
  - also R(DLI-best, HNSW) at each S.
  - **Family size, fixed now:** 3 values of S > 1 × (2 + 1) × 2 metrics = 18, whichever design runs. S = 8 cells
    that are not run are reported as not run.
  - **S = 1 runs under the same design** (the same server and driver, or the same harness build), never borrowed
    from the primary.
- **Jobs:** multi-node, (DLI-best, HNSW) × S ∈ {1, 2, 4} = 6 jobs of 1–4 nodes; local fallback, 2 × 4 = 8 jobs.
  - **Node requests:** multi-node jobs request whole nodes of the same type (`cpu_vendor` fixed), so node speed does
    not differ within a job.

## A10.4 Gates, analysis and agreement
- **Gates** as §6 per job, plus the A10.1 filtered known answer.
- **Analysis.** `analyze_final.py` unchanged, with the new families added as A9 did.
- **Agreement.** The two-analyzer agreement (A9.6d) applies again before any A10 result is reported.

## A10.5 Timeline (author's decision, 2026-12-02: the results freeze moves to about 10 January 2027)

| Step | Estimate | Target |
|---|---|---|
| Engineering: filtered budget path, payload, filtered gold, reopen evaluation | 5–7 days | 9 Dec |
| Multi-node engineering and its feasibility gate (A10.3, in parallel) | 7–10 days | gate by 14 Dec |
| Smoke runs (100K): F, M and D | 1–2 days | 11–15 Dec |
| Jobs: F 8 (some split), M 12, D 6–8 | 3–5 days of wall time | by 22 Dec |
| Analysis and agreement | 2–3 days | by 31 Dec |
| Slack: a failed gate, a second smoke run, the holidays | about 10 days | **freeze about 10 Jan** |

- **What still holds the old date:** the A9 descriptive items and Codex's review of the A9 document. They are
  independent of A10 and finish before 20 December.

## A10.6 Decisions taken by the author (2026-12-02)
1. **Freeze:** moved to about 10 January 2027.
2. **The 96 GB exception:** granted for the memory-budget evaluation jobs only (A10.2); build jobs and all other
   jobs keep 96 GB.
3. **Distribution:** a real multi-node cluster, behind the A10.3 feasibility gate with its local-shard fallback.
4. **Correlated filters:** added as an exploratory family (below), with no decisions.
5. **The corpus:** the primary's LAION 1M (recommended; the author raised no objection).

### Correlated filter family (exploratory)
- **The definition.** r_c = the point's k-means cluster (k = 100, spherical, seed 20261211, fitted on batch 0) mapped
  to a rank in a fixed random order of the clusters. Selectivity s keeps the clusters of lowest rank whose sizes
  sum to about s of the corpus.
- **Why exploratory.** The filtered set is then aligned with the routing, which is the realistic case for
  category filters. It was not part of any frozen hypothesis, and the 2026-11-19 study also kept its correlated
  family exploratory.
- **Scope:** s ∈ {0.1, 0.01}, W1 only, every A10.1 arm, inside the same jobs (one more evaluation pass).
- **Reporting:** descriptive only, R with 95% CIs, never a decision.

## Still open before the freeze of A10
- **The exact s grid and k_eff rule** for s = 0.003 under W2 (about 300 matches at 100K live points): kept, or cut
  if a smoke run shows fewer than 30 matches in any batch.
- **The B measurement** for A10.2, which sets the budgets before any evaluation job.
