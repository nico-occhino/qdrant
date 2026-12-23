# Evidence index: what the thesis may claim, and where the evidence is

**As of 2026-12-07.** One line per claim: the claim in short, the document that reports it, the protocol it was run
under, and how it was verified. Numbers are copied from the cited documents, which govern. This file is a
map for writing and for the supervisor meetings; it adds no result.

**Verification levels**
- **2A:** preregistered, analysis agreed by two independent analyzers (A9.6d: 1e-9 relative, identical decisions).
- **P:** preregistered, single analysis (earlier studies, before the two-analyzer rule).
- **D:** descriptive (reported, no preregistered estimand), with its verification stated in the document.
- **E:** engineering pass/fail test with a written protocol.
- **H:** historical exploration (kept for the narrative; not a confirmatory result).

Paths are relative to `research/`; `FB` = `dli/final_benchmark/`; `PR` = `FB/PREREGISTRATION.md`.

## 1. Integration (supervisor Tasks 4.1 and 4.2)

| Claim | Evidence | Protocol | Level |
|---|---|---|---|
| Static LMI is a native Qdrant index on v1.20.2: built by the optimizer, persisted, reopened without retraining, snapshot-restored, searched on the normal path, including filtered search | `INTEGRATION_STATUS.md` §2; `v120-validation/README.md` (9,980/9,980 identical rankings after the port) | test suites listed in §2 | E |
| The DLI (E1, DLI-best) and the collection-level CLI (CLI, C-CLI) run inside Qdrant's storage, write path, optimizer, persistence, search and cluster layers | `INTEGRATION_STATUS.md` §2 | test suites listed there | E |
| They survive an abrupt process kill (after acknowledged writes, during DLI publication, during a CLI step) | `INTEGRATION_STATUS.md` §6; `FB/a15/` | PR A15 | E (DLI-best 8/8, CLI 32/32, C-CLI 32/32) |
| They survive snapshot, restore and shard transfer between nodes, with their trained state (snapshot method) and every acknowledged write | `FB/results/RESULTS_A16_SNAPSHOTS_TRANSFER.md`; `INTEGRATION_STATUS.md` §7 | PR A16 | E (8/8, after two defects found and fixed) |
| A multi-node Qdrant cluster answers exactly as the in-process reference | `FB/results/RESULTS_A10_DISTRIBUTED.md` (DLI-best gate 24,192/24,192 rows); A14.3 gates for CLI and C-CLI (24,192/24,192) | PR A10.3, A14 | E |
| The PostgreSQL integration: native access methods (`lmi`, `dli`, CLI), WAL-logged, MVCC-visible, with transactional publication (the temporal planner cost estimator is on an unmerged branch only, §3 there) | `INTEGRATION_STATUS.md` §3 and the PostgreSQL repository's `native/*/README.md`, `docs/research/` | that repository's tests | E |
| Cross-engine agreement: with shared routers and topology, Qdrant and PostgreSQL agree to ≤ 0.1 pp (Q4) | `FB/results/COMPARISON_WITH_PRIOR_THESES.md` §3; PostgreSQL repository | Q4 | D |
| **Not claimable:** production readiness, sustained concurrent service, replication factor > 1, resharding, power loss | `INTEGRATION_STATUS.md` §4–§5 | — | — |

## 2. Static learned index science (September – November)

| Claim | Evidence | Protocol | Level |
|---|---|---|---|
| At 10.12M (SISAP23), LMI reaches recall 0.95 but is about 27× slower than HNSW | `DEVELOPMENT_JOURNAL.md` Part VI (accepted 3 Nov) | campaign design, Part VI | H/P |
| The 10M recall shortfall is router-limited (Phase G) | `DEVELOPMENT_JOURNAL.md` Part V; `lmi/STATIC_LMI_INDEPENDENT_AUDIT.md` | Phase G | H |
| On the same partition, the learned router never beats centroid routing (IVF), Tiers 1–3B, 1M to 10M | `lmi/LMI_VS_IVF_ROUTING_ABLATION.md` | `lmi/ivf_ablation/*PREREGISTRATION*.md` | P |
| Neighbour-supervised routers do not change that (gate failed) | `lmi/supervised_routing/FINAL_SCIENTIFIC_REPORT.md` | `lmi/supervised_routing/PREREGISTRATION.md` | P (negative) |
| Adaptive filtered search: the baseline stays; calibration fixes the recall cliff | `lmi/filtering/FILTER_PROBING_REPORT.md` | `lmi/filtering/PREREGISTRATION_FILTER_PROBING.md` | P |

## 3. The dynamic learned index: reproduction and improvement

| Claim | Evidence | Protocol | Level |
|---|---|---|---|
| E1 reproduces Sommerová's DLI inside Qdrant, at 1M and 10M | `dli/emma_path/RESULTS_PILOT.md`, `dli/emma_path/RESULTS_10M.md` | `dli/emma_path/PREREGISTRATION.md`, `PHASE3_PREREGISTRATION.md` | P |
| The DLI-best policy choices (vacuum, consolidation, proportional allocation) | `dli/policy_replay/RESULTS_POLICY_REPLAY.md`; `dli/allocation_tiebreak/RESULTS_TIEBREAK.md`; `dli/dli_best/RESULTS_INTEGRATION_PILOT.md` | their PREREGISTRATION files | P |
| **DLI-best needs 7–35% less work than E1 at matched recall** (11 of 12 decisions supported; replicated on W2 and W3; W3 mq split by seed) | `FB/results/RESULTS_PRIMARY.md` §2 | PR §1–§13, A1–A7 | 2A via the C1 census (`FB/results/C1_CENSUS_CHECK.md`: independent recount, ≤ 2.1e-15) |
| …but on other datasets only in 6 of 14 cells | `FB/results/RESULTS_A9_CROSS_DATASET.md` | PR A9 | 2A |
| In PostgreSQL, DLI-best needs at least 10% less work than E1 in 5 of 10 cells on other datasets; Qdrant decides the same in 9 of the 10 | PostgreSQL `task43/A9_PG_RESULTS.md`; compendium §5 | its freeze of 13 Dec | 2A (released 16 Dec, 120 of 120 decisions) |
| In PostgreSQL, DLI-best needs less work than E1 under shift in all six W3 cells, but the 10% claim replicates on `ids` only; 5 of 6 W3 decisions match Qdrant | PostgreSQL `task43/W3_W5_PG_RESULTS.md`; compendium §5 | its freeze of 13 Dec | 2A (released 17 Dec, 56 of 56 decisions) |
| The CLI arms beat both DLI variants everywhere; centroid-routed C-CLI beats MLP-routed CLI in every cell | `FB/results/RESULTS_A8_CLI.md` | PR A8 | 2A via the C1 census (`FB/results/C1_CENSUS_CHECK.md`: independent recount, ≤ 4.4e-15) |

## 4. Learned versus classical indexes at matched recall

| Claim | Evidence | Protocol | Level |
|---|---|---|---|
| DLI-best needs 4–17× the work of a static LMI rebuilt per batch, 9–35× IVF's and about 27× HNSW's graph on insert-only data | `FB/results/RESULTS_PRIMARY.md` §2 | PR | 2A |
| What it buys: maintenance 55–200× cheaper than rebuilding (55–470× with W4's rebuilds), and an index of 5–8 B per point against HNSW's about 140 B | `FB/results/RESULTS_PRIMARY.md` §4 (descriptive); `FB/results/RESULTS_A12_SECONDARIES.md` | PR §4; A12 | D (A12 agreed) |
| In PostgreSQL under shift, DLI-best needs 36–83× HNSW's work, and less work and latency than a static LMI built once (except work on `ood`); against IVFFlat the result depends on panel and seed | PostgreSQL `task43/W3_W5_PG_RESULTS.md`; compendium §5 | its freeze of 13 Dec | 2A (released 17 Dec) |
| Under deletes, Qdrant HNSW's system-level work rises only through an unindexed tail; the graph's work stays flat | `FB/results/RESULTS_PRIMARY.md` §3a | PR (decomposition descriptive) | D |
| The same tail explains Qdrant HNSW's extra work on ArXiv, COCO and AG News; without it, HNSW's work is close to pgvector's | `FB/results/RESULTS_A9_CROSS_DATASET.md` §5a | post hoc | D |
| AG News (Euclidean) and Llama (inner product) in PostgreSQL: the 10% claim over E1 holds on AG News (0.829, 0.698; Qdrant decides the same) and fails on Llama (1.002, 1.000), where HNSW never reaches 0.90 | PostgreSQL `task43/METRICS_PG_RESULTS.md`; compendium §5 | its protocol of 16 Dec, frozen after the A9 results | 2A (released 19 Dec, 20 of 20 decisions); follow-up |
| **[DLI-best latency being rerun since 22 Dec, A17: do not cite it]** On the production search path HNSW is 12–46× faster than every learned arm; less work does not mean less time (CLI scores fewer vectors than DLI-best but is slower) | `FB/results/RESULTS_A11_LATENCY.md` | PR A11 | D, 2A |
| Amortized cost: DLI-best is cheaper per query than per-batch rebuilds only below about 2–34 queries per inserted point, and than Qdrant's HNSW only below 0.03–0.10 (never on W3–W5) | `FB/results/RESULTS_A12_SECONDARIES.md` | PR A12 (A12.2–A12.3 post hoc) | 2A (post hoc parts labelled) |
| How these results relate to Sommerová's and Plhák's | `FB/results/COMPARISON_WITH_PRIOR_THESES.md` (numbers re-checked 2026-12-07) | — | D |

## 5. Task 4.3: filters, memory, distribution

| Claim | Evidence | Protocol | Level |
|---|---|---|---|
| Filtering: DLI-best keeps its edge over E1 down to 10% selectivity; HNSW leads wherever decidable | `FB/results/RESULTS_A10_FILTERING.md` | PR A10.1 | 2A |
| Memory: under a cap DLI-best collapses (125–191× its in-memory latency) while HNSW degrades 12–14× | `FB/results/RESULTS_A10_MEMORY.md` | PR A10.2 | D, cross-checked |
| **[DLI-best latency being rerun since 22 Dec, A17: do not cite it]** Distribution (real cluster, 1–4 nodes): sharding multiplies DLI-best's work (2.2–2.6×) but latency follows the work per shard (4 nodes 35% faster than 1); HNSW stays 6–10× faster | `FB/results/RESULTS_A10_DISTRIBUTED.md` | PR A10.3 | 2A |
| CLI arms under filters (Family F-CLI, exploratory): C-CLI needs 0.24–0.51× DLI-best's work at s ≥ 0.1; CLI's edge is smaller and gone by s = 0.03 | `FB/results/RESULTS_A14_4_FILTERING_CLI.md` | PR A14.4 | 2A |
| CLI arms under a memory cap: C-CLI degrades like DLI-best (17× and 34× at f = 0.5 and 0.25); the MLP-routed CLI does not fit B + F even at f = 1.0 | `FB/results/RESULTS_A14_2_MEMORY_CLI.md` | PR A14.2, A14.5 | D, 2A |
| **[DLI-best latency being rerun since 22 Dec, A17: do not cite it]** A12 for the CLI arms: C-CLI is the cheapest learned arm per query on the production path but the slowest to maintain; CLI is never cheaper than DLI-best; HNSW is cheaper than every learned arm at every QF on W1 | `FB/results/RESULTS_A14_1_A12_CLI.md` | PR A14.1 | D, 2A |
| CLI arms on the multi-node cluster: sharding multiplies work (CLI 1.41× / 2.01×, C-CLI 1.52× / 2.47× at S = 2 / 4) but both get faster with every node (CLI 0.77× / 0.58×, C-CLI 0.82× / 0.80×); HNSW stays 3.6–7.2× faster | `FB/results/RESULTS_A14_3_DISTRIBUTED_CLI.md` | PR A14.3, A14.6 | 2A |
| PostgreSQL M-PG (memory): answers unchanged under every cap; DLI-best 1.85× slower at f = ¼, CLI 16.7×, C-CLI 7.6× | PostgreSQL `task43/mpg/MPG_RESULTS.md` | its preregistration | 2A (released 9 Dec) |
| …with page reuse on, the same f gives a smaller cap and a steeper slowdown: DLI-best 4.3× and E1 5.9× at f = ¼ against f = 1 (1.8× and 2.4× as released) | PostgreSQL `task43/PAGE_REUSE_RESULTS.md` (memory caps); the released ratios counted unread pages in F | its protocol of 16 Dec | D, 2A (ratios derived from agreed p50 values) |
| PostgreSQL page reuse: index 11–36% smaller with identical answers and work, latency within 0.95–1.05 in four of four cells; no released study needs a rerun | PostgreSQL `task43/PAGE_REUSE_RESULTS.md` | its protocol of 16 Dec | 2A (released 17 Dec, 1,138 numbers) |
| PostgreSQL A14.3 (distributed CLI): sharding multiplies work as in Qdrant (CLI 1.37× / 2.02×, C-CLI 1.57× / 2.53×) and lowers latency (CLI 0.58× / 0.60×, C-CLI 0.64× / 0.55×); worse than HNSW in all eight rows | PostgreSQL `task43/A14_3_PG_RESULTS.md`; compendium §5 | its freeze of 13 Dec | 2A (released 17 Dec, 16 of 16 decisions, after one correction in the second analyzer) |
| PostgreSQL D-PG (distribution), work: DLI-best 2.18× (S = 2) and 2.56× (S = 4), as Qdrant A10.3; DLI-best worse than HNSW | PostgreSQL `task43/dpg/DPG_RESULTS.md` | its preregistration | 2A (work released 9 Dec; latency under the fallback with a placement limitation, 11 Dec; single-cluster rerun descriptive, agreed 11 Dec) |
| PostgreSQL F-PG (filtering): DLI-best cheaper than E1 in 11 of 11 cells; C-CLI cheaper than DLI-best in 11 of 11 | PostgreSQL `task43/fpg/FPG_RESULTS.md` | its preregistration | 2A (released 11 Dec, 91 of 91 comparisons) |
| PostgreSQL physical replication and restore (A16-PG, 1M): every learned access method's changes are WAL-logged and replay to identical pages; replicas and point-in-time recovery answer as the primary; logical dumps lose learned state | PostgreSQL `engineering/A16_PG_RESULTS.md` | its frozen A16-PG protocol | D (pass/fail engineering, one analysis; complete 12 Dec) |
| Across engines (Task 4.3): learned routing beats E1 under moderate filters in both; sharding multiplies DLI-best's work by the same factor in both; narrow-filter and memory-pressure behaviour differ by system design | `FB/results/CROSS_ENGINE_TASK43.md`; compendium §5 | each engine's own | D (synthesis of released results) |
| At 100M, insert-only, DLI-best is **not** cheaper than E1 (work R 1.081 [1.037, 1.131], A-100M not supported) | `FB/results/RESULTS_A13_SCALE_100M.md` §1 | PR A13 | A, two analyzers |
| At 100M, DLI-best against HNSW: worse in work (4.68) and latency (2.76); against IVF/5: worse in work (2.30), better in latency (0.910, chunk sizes differ) | `FB/results/RESULTS_A13_SCALE_100M.md` §2 | PR A13 | B, two analyzers |

## 5b. Related evidence outside the benchmark

| Claim | Evidence | Protocol | Level |
|---|---|---|---|
| Incremental statistics (PCA + bucket means and covariance) can replace CLI's retrained MLP at much lower maintenance cost, without a robust advantage over full-dimensional IVF; a PCA-projected router fails on cross-modal queries | Bellitto's sandbox, `Workspace/Sandbox/cli-stat-router/results/FINAL_RESEARCH_REPORT.md` (outside the repositories) | its own frozen stage protocols (E, F) | D (one-thread Python sandbox, 300K; recall at a nominal budget, compared with the thesis only in direction) |
| Across six studies and both engines, a centroid-style or statistical router matched or beat a trained MLP router | `research/compendium/RESULTS_COMPENDIUM.html` §4 | each study's own | D (synthesis of released results) |

## 6. Not yet claimable (running or held)

| Study | State (8 Dec) | Where it will be |
|---|---|---|
| A14.3 (distributed CLI) | **released 9 Dec** (see §5) | `FB/results/RESULTS_A14_3_DISTRIBUTED_CLI.md` (skeleton) after analysis and agreement |
| CLI and C-CLI at 100M (A13, Family CLI-100M) | **Invalid** (23 Dec): the index covered 1.4% of the points at 100M; no result, do not cite (A13.17, A13 E-25) | needs a fix and a new author decision |
| PostgreSQL A15-PG (crash injection at 1M) | E1, DLI-best 80/80 passed; CLI, C-CLI, HNSW running (12 Dec) | PostgreSQL `engineering/A15_PG_RESULTS.md` |

## 7. Stated limits (claims the thesis must not make)
- One corpus family carries the primary (SISAP23 LAION CLIP-768); A9 covers seven more datasets with mixed results.
- 1M primary scale; 10M in the earlier studies; 100M for DLI-best, E1, HNSW and IVF/5 only (A13: one seed, insert-only, other bucket sizes than at 1M). Nothing on CLI at 100M.
- Sustained concurrent service not run (A12.1e); CLI maintenance holds the segment write lock.
- S-LMI not run at 100M (A13.10); the private 2024 queries are not used.
- Distributed lifecycle beyond shard transfer (replication, resharding) not exercised.
