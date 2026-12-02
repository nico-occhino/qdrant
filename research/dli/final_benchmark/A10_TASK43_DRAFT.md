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

## A10.3 Distributed scale (D)
- **The question.** How do work, latency and maintenance change when the same data are split over S shards, each
  with its own index, with queries fanned out and merged?
- **The setup.** One Qdrant collection with `shard_number` S ∈ {1, 2, 4, 8} local shards in one process on one
  node.
  - Points are placed by Qdrant's own hash.
  - Each shard runs its own E1/DLI-best hierarchy (or HNSW, or S-LMI/4).
  - **What is excluded:** network cost and replication. A real multi-node cluster is out of reach before the freeze
    (Qdrant cluster mode needs Raft and peer networking between PBS nodes), and this is stated as a limit.
- **Workload:** W1, 1 + 20 batches.
- **The metric.** W@0.90 under G1, where work is the sum over shards. Also: latency of the fanned-out query,
  maintenance seconds per batch (as §4) and per-shard maintenance.
- **Estimands,** per S ∈ {2, 4, 8} against S = 1 for the same arm (Family D, §5.2 rule, work and latency):
  - R(arm at S, arm at 1) for DLI-best and HNSW;
  - also R(DLI-best, HNSW) at each S.
  - **Family size, fixed now:** 3 S × (2 + 1) × 2 metrics = 18.
- **Engineering:**
  - `shard_number` as a harness parameter;
  - check that the per-task work counter sums across shard tasks, and that per-shard DLI maintenance publishes
    independently (`FINAL_IMPLEMENTATION_STATUS.md` lists a passing shard-optimizer suite);
  - a 2-shard smoke run on 100K points.
- **Jobs:** 2 arms × 3 S = 6, plus S-LMI/4 at S = 4 as a descriptive point: 7. S = 1 is the primary W1 run, which
  is reused rather than rerun, because the code, plan and seed are the same.
  - **The cross-node caveat:** if A10 code changes the binary, S = 1 is rerun too (2 jobs), so that every S runs
    the same binary.

## A10.4 Gates, analysis and agreement
- **Gates** as §6 per job, plus the A10.1 filtered known answer.
- **Analysis.** `analyze_final.py` unchanged, with the new families added as A9 did.
- **Agreement.** The two-analyzer agreement (A9.6d) applies again before any A10 result is reported.

## A10.5 Timeline and the freeze (decision needed)

| Step | Estimate |
|---|---|
| Engineering: filtered budget path (A10.1, item 1), payload, filtered gold, sharding parameter, reopen evaluation | 5–7 days |
| Smoke runs (100K): F, M and D | 1–2 days |
| Jobs: F 8 (some split), M 12, D 7–9 | 3–4 days of wall time |
| Analysis and agreement | 2 days |
| **Total** | **11–15 days**, so 13–17 December at the earliest |

- **The problem.** This ends at the 20 December freeze with no slack for a failed gate or a second smoke run.
- **Options:**
  - **(a)** Move the results freeze to about 10 January 2027. The thesis is due 10 March; that leaves 8 weeks to
    write.
  - **(b)** Keep 20 December and run A10 in priority order F, D, M; whatever is not complete is reported as
    not run.
  - **(c)** Keep 20 December and cut scope now: F on W1 only, D without S = 8, M at one budget.

## A10.6 Decisions for the author before the freeze
1. **The freeze date:** (a), (b) or (c) above.
2. **The corpus:** the primary's LAION 1M (recommended), or also an A9 dataset.
3. **The 96 GB exception** for the memory-budget evaluation jobs only.
4. **Distribution:** local shards on one node (recommended, with the stated limit), or an attempt at a real
   multi-node cluster (adds an estimated 1 week and is not certain to work on PBS).
5. **A correlated filter family** (filters aligned with the vector clusters, like the 2026-11-19 `slab` family):
   exploratory addition, or not run.
