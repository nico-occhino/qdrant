# Task 4.3 across engines: PostgreSQL (F-PG, M-PG, D-PG) beside Qdrant (A10.1/A14.4, A10.2/A14.2, A10.3/A14.3)

**11 December 2026. Analysis of released and agreed results only; no new measurement.** Every value below is copied
from a results document that two independent analyzers agreed on (1e-9 relative, identical decisions), named in each
table. Values marked *derived* are arithmetic on the cited values. **Not a cross-engine speed comparison:** the
engines differ in storage (Qdrant memory-maps segments; PostgreSQL reads pages into shared buffers), process model,
client, filter strategy and, in places, definitions (column "Differs"). What can be compared is the **direction and
shape** of the same within-engine question on the same plans (SISAP23 LAION 1M, W1 insert-only and W2 constant-size,
seed 20261201, test panel of 1,000 queries, batches 1–20, W@0.90 under C1, R = paired batch-stratified ratio).

Sources. PostgreSQL repository `docs/research/task43/`: `fpg/FPG_RESULTS.md` (released 11 Dec: 91 of 91 comparisons agreed,
Qdrant records `c87a79bbf`, `9413356f4`), `mpg/MPG_RESULTS.md` (released 9 Dec),
`dpg/DPG_RESULTS.md` (work released 9 Dec; latency released 11 Dec under the preregistered fallback), and
`docs/research/CROSS_ENGINE_TABLE.md`. Qdrant: `RESULTS_A10_FILTERING.md`, `RESULTS_A14_4_FILTERING_CLI.md`,
`RESULTS_A10_MEMORY.md`, `RESULTS_A14_2_MEMORY_CLI.md`, `RESULTS_A10_DISTRIBUTED.md`,
`RESULTS_A14_3_DISTRIBUTED_CLI.md`. Independent-analyzer records: `../pg_task43_independent/README.md`.

## Summary
| Question | Qdrant | PostgreSQL | Same direction? |
|---|---|---|---|
| DLI-best cheaper than E1 under a filter (F-A / F-PG-A) | supported 6 of 11 (all s ≥ 0.1); s ≤ 0.03 not supported or not decidable | supported **11 of 11** | yes at s ≥ 0.1 (6 of 6 cells); **no at s ≤ 0.03** (5 cells): filter strategy differs |
| C-CLI cheaper than DLI-best under a filter (F-CLI / F-PG-CLI) | better 7 of 11 (s ≥ 0.1, and W1 0.03) | better **11 of 11** | yes in all 7 Qdrant-decided "better" cells; Qdrant undecided or equivalent below |
| CLI cheaper than DLI-best under a filter | better 5 of 11 (s ≥ 0.3, W1 0.1) | better 6 of 11 (s ≥ 0.1) | yes in all 5 Qdrant "better" cells |
| DLI-best against HNSW under a filter, work | worse wherever decidable (7 cells) | worse wherever decidable (5 cells, all W1) | yes; W2 differs in what is decidable |
| Memory cap: answers unchanged | yes (every cap) | yes (every cap) | yes |
| Memory cap: DLI-best's warm p50 at f = ½ | 125× its f = 1 value (*derived*) | 1.00× (*derived*) | **no**: storage model |
| Distribution: DLI-best total work S = 2 / S = 1 | 2.19 [2.16, 2.23] worse | 2.183 [2.152, 2.217] worse | **yes, nearly equal** |
| Distribution: DLI-best total work S = 4 / S = 1 | 2.56 [2.53, 2.60] worse | 2.555 [2.518, 2.592] worse | **yes, nearly equal** |
| Distribution: DLI-best / HNSW work | 2.25 (S = 2), 1.60 (S = 4), worse | 27.2, 16.5, worse | same verdict; magnitude differs (Qdrant HNSW's unindexed tails) |

## 1. Filtering: F-PG beside A10.1 (F-A, F-B) and A14.4 (F-CLI)
Same filter in both engines: r = splitmix64(id) mod 10,000, a query with selectivity s keeps r < 10,000·s; filtered
G1 gold; W2 without s = 0.003 (A10.7a). **Differs:** Qdrant searches with its payload index and, per segment, a
break-even rule that switches to an exact filtered plan when few points match (A10.1 route; A14.4 for CLI).
PostgreSQL uses the **declared fixed candidate-budget policy**: at most L = min(N, max(1000, ⌈4·30/s⌉)) raw candidates
from the named index scan, then the payload predicate, then an exact rerank; no plan switch and no adaptive filtering
(PostgreSQL protocol, "Filtering — F-PG"). Qdrant's F-B baseline is HNSW and S-LMI/4; PostgreSQL's is HNSW and IVFFlat
(F-PG-IVF has no Qdrant twin).

### 1.1 DLI-best / E1, total work (F-A rule: supported if R ≤ 0.90 and CI upper < 1)
| Cell | Qdrant R [95% CI] | Qdrant | PostgreSQL R [95% CI] | PostgreSQL |
|---|---|---|---|---|
| W1, s = 1 | 0.775 [0.767, 0.784] | supported | 0.803 [0.795, 0.813] | supported |
| W1, 0.3 | 0.596 [0.590, 0.604] | supported | 0.757 [0.750, 0.766] | supported |
| W1, 0.1 | 0.785 [0.761, 0.810] | supported | 0.735 [0.727, 0.742] | supported |
| W1, 0.03 | 0.990 [0.979, 1.000] | not supported | 0.754 [0.748, 0.760] | supported |
| W1, 0.01 | 1.002 [1.000, 1.004] | not decidable (upper bound) | 0.792 [0.786, 0.798] | supported |
| W1, 0.003 | 1.011 [1.009, 1.012] | not decidable (upper bound) | 0.872 [0.867, 0.878] | supported |
| W2, s = 1 | 0.638 [0.631, 0.647] | supported | 0.686 [0.680, 0.695] | supported |
| W2, 0.3 | 0.475 [0.470, 0.481] | supported | 0.637 [0.632, 0.644] | supported |
| W2, 0.1 | 0.822 [0.813, 0.831] | supported | 0.635 [0.632, 0.640] | supported |
| W2, 0.03 | 0.989 [0.987, 0.990] | not supported | 0.729 [0.724, 0.734] | supported |
| W2, 0.01 | 1.058 [1.056, 1.059] | not decidable (upper bound) | 0.860 [0.857, 0.862] | supported |

**Reading.** At s ≥ 0.1 both engines support the claim in all 6 cells, with R between 0.48 and 0.82: learned
routing reduces work under a filter as it does without one. Below, the engines part ways, and the filter strategy
explains why. Qdrant answers most narrow-filter queries with the exact filtered plan, whose cost does not depend on
the routing model, so E1 and DLI-best converge (R 0.99–1.06; A10.1 §1). PostgreSQL never switches plans: both arms
keep routing through the learned index and filtering the candidates, so the router's quality still sets the work,
and DLI-best stays 13–27% cheaper down to s = 0.003. This is a statement about the two filter policies as designed,
not about the indexes alone. PostgreSQL's E1/DLI-best cells pool several training realisations (its dated note of
10 December); the ratios are consistent across cells, but that limitation stands beside them.

### 1.2 CLI arms / DLI-best, total work (§5.2 rule with A2)
| Cell | Qdrant C-CLI | PostgreSQL C-CLI | Qdrant CLI | PostgreSQL CLI |
|---|---|---|---|---|
| W1, s = 1 | 0.290 better | 0.310 better | 0.723 better | 0.696 better |
| W1, 0.3 | 0.323 better | 0.322 better | 0.792 better | 0.763 better |
| W1, 0.1 | 0.237 better | 0.386 better | 0.563 better | 0.837 better |
| W1, 0.03 | 0.430 better | 0.465 better | 1.047 inconclusive | 0.982 equivalent |
| W1, 0.01 | 0.982 not decidable | 0.531 better | 1.020 not decidable | 1.087 worse |
| W1, 0.003 | 1.098 not decidable | 0.578 better | 1.098 not decidable | 1.092 worse |
| W2, s = 1 | 0.468 better | 0.509 better | 0.781 better | 0.789 better |
| W2, 0.3 | 0.508 better | 0.496 better | 0.799 better | 0.829 better |
| W2, 0.1 | 0.372 better | 0.568 better | 0.970 equivalent | 0.855 better |
| W2, 0.03 | 0.968 equivalent | 0.637 better | 0.997 equivalent | 0.972 equivalent |
| W2, 0.01 | 1.035 not decidable | 0.701 better | 1.035 not decidable | 0.960 equivalent |

**Reading.** The unfiltered and lightly filtered cells (s = 1 and 0.3) are close across engines: C-CLI needs 0.29–0.51
of DLI-best's work in both, and CLI 0.70–0.83. That agreement is notable because the CLI arms were implemented twice,
independently. Below s = 0.1 the same filter-policy difference as in §1.1 appears: Qdrant's exact plan makes the arms
converge (not decidable or equivalent), while PostgreSQL's fixed cap keeps C-CLI's routing advantage (0.53–0.70).
CLI (MLP routing) loses its edge in both engines as s narrows and is worse than DLI-best at W1 s ≤ 0.01 in
PostgreSQL. The centroid-routed C-CLI needs less work than the MLP-routed CLI in 20 of the 22 cells (all 11 in PostgreSQL);
in the other two (Qdrant W1 s = 0.003 and W2 s = 0.01) both arms take the exact filtered plan and tie (1.098 and
1.035). This is consistent with the MLP-against-centroid synthesis of the compendium (§4).

### 1.3 DLI-best / HNSW, work (latency is not compared across engines)
| Cell | Qdrant | PostgreSQL |
|---|---|---|
| W1, s = 1 / 0.3 / 0.1 / 0.03 | 4.07 / 5.44 / 5.51 / 8.52, worse | 1.705 / 2.285 / 2.687 / 1.497, worse |
| W1, 0.01 / 0.003 | 1.87 / 0.914, not decidable | 1.032 not decidable / 1.433 worse |
| W2, s = 1 / 0.3 / 0.1 | 1.39 / 1.47 / 4.94, worse | 0.199 / 0.250 / 0.297, not decidable |
| W2, 0.03 / 0.01 | 0.829 / 0.967, not decidable | 0.265 / 0.369, not decidable |

**Reading.** Wherever a decision exists, DLI-best does more work than HNSW in both engines. The magnitudes differ for
known reasons: Qdrant's HNSW work includes an unindexed plain-segment tail in many W1 and W2 batches (A10.1 §3), and
pgvector's HNSW has no such tail. On W2, PostgreSQL's HNSW W@0.90 is an upper bound in every cell (its smallest
ef already reaches 0.90), so the small PostgreSQL ratios there must not be read as DLI-best winning (A2).

## 2. Memory budget: M-PG beside A10.2 and A14.2
**Differs (both engines' documents say so): B and the storage model.** PostgreSQL B = peak anonymous + peak shared
memory at 1M (423,067,648 bytes), cgroup v1 with memory = memory + swap and page cache charged, index pages read with
`read()` into shared buffers. Qdrant B = a process base measured at 100K and frozen, Qdrant memory-maps its segments.
F = each engine's own index footprint. **Neither study is a cross-engine comparison;** only within-engine shapes are.

| Arm | Qdrant warm p50 (ms), f = 1 / ½ / ¼ | ¼ ÷ 1 (*derived*) | PostgreSQL warm p50 (ms), f = 1 / ½ / ¼ | ¼ ÷ 1 |
|---|---|---:|---|---:|
| DLI-best | 5.85 / 731.1 / 1,120.1 | 191 | 27.465 / 27.512 / 50.715 | 1.85 |
| HNSW | 0.68 / 7.97 / 9.56 | 14.1 | 2.623 / 13.026 / 37.171 | 14.2 |
| C-CLI | 15.96 / 269.98 / 542.86 | 34.0 | 64.336 / 331.866 / 490.198 | 7.62 |
| CLI | 424.11 / 698.71 / 1,284.58 (does not fit B + F at f = 1) | 3.03 | 77.256 / 828.421 / 1,287.817 | 16.7 |

**Reading.** Both engines keep every answer unchanged under every cap: recall at the knob is identical in every pass.
The shapes differ in a way the storage models predict. Under Qdrant's memory mapping, DLI-best degrades as soon as
its footprint no longer fits (f = ½), because every query that touches an evicted bucket waits on page faults. Under
PostgreSQL's buffer manager, DLI-best stays at its in-memory latency at f = ½ and loses less than 2× at f = ¼. The
CLI arms degrade strongly in both engines: in PostgreSQL every query re-reads posting chains (CLI 166 GB read per
1,000-query pass at f = ¼). HNSW's ¼ ÷ 1 factor is about 14 in both, the one shape that matches. Qdrant's CLI factor
is understated: CLI does not fit B + F even at f = 1 (A14.2).

## 3. Distribution: D-PG beside A10.3 and A14.3
**Differs:** Qdrant runs a real cluster (Raft, gRPC, Qdrant's hash sharding, queries to node 1); PostgreSQL runs one
server per node with a research coordinator, shards by splitmix64(id) mod S. Both: 1M W1 test panel, batches 1–20,
S = 1, 2, 4, work = summed shard scores per request. Latency is client end-to-end in each engine and not compared;
PostgreSQL's latency cells are the original cross-cluster runs under the preregistered fallback, with the stall as a
stated limitation (`../pg_task43_independent/DPG_LATENCY_DIAGNOSTIC_2026-12-09.md`).

| Work ratio | Qdrant A10.3 | PostgreSQL D-PG |
|---|---|---|
| DLI-best S = 2 / S = 1 | 2.19 [2.16, 2.23] worse | 2.183 [2.152, 2.217] worse |
| DLI-best S = 4 / S = 1 | 2.56 [2.53, 2.60] worse | 2.555 [2.518, 2.592] worse |
| HNSW S = 2 / S = 1 | 1.958 [1.956, 1.959] not decidable (upper bound) | 1.954 [1.947, 1.959] not decidable (upper bound) |
| HNSW S = 4 / S = 1 | 3.219 [3.216, 3.221] not decidable (upper bound) | 3.761 [3.746, 3.770] not decidable (upper bound) |
| DLI-best / HNSW, S = 2 | 2.25 [2.22, 2.29] worse | 27.211 [26.832, 27.624] worse |
| DLI-best / HNSW, S = 4 | 1.60 [1.58, 1.62] worse | 16.547 [16.355, 16.747] worse |

**Reading.** This is the strongest cross-engine agreement in Task 4.3. Splitting the collection over S shards
multiplies DLI-best's total work by 2.18–2.19 at S = 2 and 2.56 at S = 4 in **both** engines, and the confidence
intervals overlap. Each shard's learned index must reach the recall target on its own share, so the total work grows
roughly with the number of shards, independently of the engine around it. HNSW's S = 2 factor (1.96) also matches.
The DLI-best/HNSW ratio differs by an order of magnitude for a documented reason: in Qdrant every HNSW shard keeps an
unindexed plain segment that every query scans in full (A10.3 §2), which inflates HNSW's work, while pgvector's HNSW
has no tail. The PostgreSQL ratios (27.2, 16.5) are close to Qdrant's graph-only primary value at 1M (27.2, primary
W1), which supports that reading. Distributed CLI (Qdrant A14.3) has no PostgreSQL counterpart: D-PG's arms are
DLI-best and HNSW.

**Latency, within each engine (update 12 Dec).** PostgreSQL's confirmatory latency cells are the original runs, which
a cross-cluster stall confounded (preregistered fallback). Its single-cluster rerun, agreed by both analyzers as a
descriptive sensitivity analysis, shows DLI-best's latency growing only 1.166 [1.161, 1.171] at S = 2 and
1.207 [1.203, 1.211] at S = 4, and DLI-best 5.6 and 4.6 times slower than HNSW. Qdrant A10.3 found 1.091 and 0.647
for DLI-best's own scaling and 10.04 and 5.93 against HNSW (**being rerun since 22 December, do not cite:** `PREREGISTRATION.md` A17). These are within-engine readings: the two systems'
clients, coordinators and networks differ, so no latency ratio is formed across engines.

**Added 17 December 2026 (supersedes "no PostgreSQL counterpart" above).** A14.3-PG is released (PostgreSQL `task43/A14_3_PG_RESULTS.md`). Work at
S = 2 and 4 over S = 1: CLI 1.374 and 2.022 (Qdrant 1.405 and 2.015), C-CLI 1.565 and 2.525 (Qdrant 1.523 and 2.466). All eight scaling
decisions, work and latency, are the same in both engines. Against HNSW, PostgreSQL decides "worse" in all eight rows; Qdrant's four work
rows are not decidable.

**Memory, same date.** With page reuse on, PostgreSQL's E1 and DLI-best slow down more at the same cap fraction: warm p50 at f = 1/4 against f = 1 is
5.9 and 4.3 times, against 2.4 and 1.8 in the released M-PG, whose F counted unread pages (PostgreSQL `task43/PAGE_REUSE_RESULTS.md`).

## 4. What the thesis can say
- **Two claims replicate across independent implementations:** (1) learned routing (DLI-best) reduces work against
  the static-geometry E1 under moderate filters (s ≥ 0.1) in both engines; (2) sharding multiplies DLI-best's total
  work by about 2.2 at S = 2 and 2.6 at S = 4 in both engines, with overlapping intervals. The centroid-routed C-CLI's
  work advantage over DLI-best is also close at s = 1 and 0.3 (0.29–0.51 in both).
- **Two differences are explained by system design, not by the learned index:** narrow-filter behaviour (exact-plan
  switch in Qdrant against a fixed post-filter cap in PostgreSQL), and memory-pressure behaviour (memory mapping
  against a buffer manager).
- **HNSW comparisons depend on each engine's HNSW:** Qdrant's per-segment tails inflate its work at 1M; pgvector's
  HNSW is cheaper per request. DLI-best does more work than HNSW wherever decidable, in both.
- **Limits:** one corpus, one seed, 1M; the engines differ in client, storage and hardware; no latency is compared
  across engines. F-PG is released (11 Dec); D-PG latency is confirmatory only with its placement limitation, the
  single-cluster rerun being descriptive.
