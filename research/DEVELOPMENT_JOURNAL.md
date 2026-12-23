# Development journal: learned indexes inside Qdrant (September – December 2026)

*Thesis: Integration and Evaluation of Learned Indexes in Vector Database Systems (MUNI research traineeship).*

This is the project-wide history: what was tried, why, what came out of it, and especially what went wrong
and what was learned. The work was not linear. It ran on several tracks at once (static LMI, a large HPC
campaign, a dynamic index, controlled ablations). Some of it was dead ends, and two Qdrant versions were involved.
Each part below introduces the theory it needs when that theory first appears, then gives the engineering,
mathematical and statistical content, then the outcome and its lessons.

It is written from an audit of every surviving document (§16 lists them), and was audited again on 8 December
2026 (§16): figures checked against their source documents, sections put back in date order, a full part on the
PostgreSQL integration (Part XXI). Numbers come from those documents.
Where a document is the only source of a claim, it is named. Two narrower journals remain the detailed records for
their tracks:
- `Progress_Ladder/STATIC_LMI_RESEARCH_REPORT.md` (Windows side), for static LMI up to 12 November;
- `research/dli/history/DEVELOPMENT_JOURNAL.md`, for the dynamic index, continuation by continuation;
- the PostgreSQL repository's `docs/research/STATUS.md`, for the PostgreSQL track.

**How to read it.** §0 gives the answer and the timeline; §1 the background theory. Parts I–XXIV are the history in
date order (Part XXI, the PostgreSQL integration, spans November–December). §14–§15 collect the lessons and the
negative results; §17 says where every piece of evidence is. The results themselves are released in
`research/dli/final_benchmark/results/`; this journal explains how they came about.

**Evidence labels.**
- **Accepted:** passed an explicit final validator on immutable artifacts.
- **Measured:** observed in a logged run.
- **Verified:** read in source, manifests or tests.
- **Exploratory:** a bounded diagnostic, a small sample, or post hoc.

---

## Contents

0. [The project in one page](#0-the-project-in-one-page)
1. [Background: nearest-neighbour search, IVF, HNSW and the Learned Metric Index](#1-background)

**Static LMI (September – November)**
- [Part I: exploration and alignment (2–24 September)](#part-i-exploration-and-alignment-224-september)
- [Part II: making LMI a real Qdrant index (23 September – 7 October)](#part-ii-making-lmi-a-real-qdrant-index-23-september--7-october)
- [Part III: does the learned router work? Phases F–F.4 at 100K](#part-iii-does-the-learned-router-work-phases-ff4-at-100k)
- [Part IV: scaling engineering, Phase S (1–6 October)](#part-iv-scaling-engineering-phase-s-16-october)
- [Part V: Phase G, the 10M failure analysis (5–11 October)](#part-v-phase-g-the-10m-failure-analysis-511-october)
- [Part VI: the SISAP23 matched campaign on MetaCentrum (13 October – 3 November)](#part-vi-the-sisap23-matched-campaign-on-metacentrum-13-october--3-november)
- [Part VIb: the statistical-routing proposal (Bellitto, 20–22 October)](#part-vib-the-statistical-routing-proposal-bellitto-2022-october)
- [Part VII: forward-port to Qdrant v1.20 (10–12 November)](#part-vii-forward-port-to-qdrant-v120-1012-november)

**The dynamic index (November)**
- [Part VIII: the Dynamic Learned Index (12–18 November)](#part-viii-the-dynamic-learned-index-1218-november)
- [Part IX: static LMI versus IVF, the controlled ablation (18–19 November)](#part-ix-static-lmi-versus-ivf-the-controlled-ablation-1819-november)
- [Part X: filtered search (19 November)](#part-x-filtered-search-19-november)
- [Part XI: nearest-neighbour-supervised routing (19–20 November)](#part-xi-nearest-neighbour-supervised-routing-1920-november)
- [Part XII: repository consolidation and upstream sync (20 November)](#part-xii-repository-consolidation-and-upstream-sync-20-november)
- [Part XIII: the Emma path, Sommerová-faithful DLI (20–22 November)](#part-xiii-the-emma-path-sommerová-faithful-dli-in-native-qdrant-2022-november)
- [Part XIV: Phase 3 results (23–25 November)](#part-xiv-phase-3-results-the-dli-under-deletes-drift-and-consolidation-2325-november)
- [Part XV: from Phase 3 to DLI-best (23–26 November)](#part-xv-from-phase-3-to-dli-best-2326-november)

**The final benchmark (26 November – January)**
- [Part XVI: the final benchmark (26 November – 1 December)](#part-xvi-the-final-benchmark-26-november--1-december)
- [Part XVII: the CLI arms (A8)](#part-xvii-the-cli-arms-a8-30-november--1-december)
- [Part XVIII: the cross-dataset study (A9)](#part-xviii-the-cross-dataset-study-a9-29-november--2-december)
- [Part XIX: comparison with the prior FI MU theses](#part-xix-comparison-with-the-prior-fi-mu-theses-29-november--1-december)
- [Part XX: Task 4.3, filtering, memory and distribution (A10)](#part-xx-task-43-filtering-memory-and-distribution-a10-23-december)
- [Part XXI: the PostgreSQL integration (2 November – 8 December)](#part-xxi-the-postgresql-integration-2-november--8-december)
- [Part XXII: A10.1 results, and the A11 and A10.3 jobs (3–4 December)](#part-xxii-a101-results-and-the-a11-and-a103-jobs-34-december)
- [Part XXIII: A11 results, A10.3, A12, A13, C1 and A14 (4–6 December)](#part-xxiii-a11-results-a103-a12-a13-c1-and-a14-46-december)
- [Part XXIV: A14 runs, A13 at 100M, A16, recovery and the audit (7–9 December)](#part-xxiv-a14-runs-a13-at-100m-a16-recovery-and-the-audit-79-december)

**Synthesis**
- [14. Cross-cutting lessons](#14-cross-cutting-lessons)
- [15. Register of negative results and dead ends](#15-register-of-negative-results-and-dead-ends)
- [16. Documentation audit: sources, gaps, inconsistencies and the 8 December audit](#16-documentation-audit)
- [17. Where the evidence lives](#17-where-the-evidence-lives)

---

## 0. The project in one page

**Question.** Can a *learned* index, where a neural network decides where to look, become a legitimate physical
index inside a production vector database? The database must keep ownership of storage, identities, deletions, filters,
persistence and exact scoring. If it can, under which workloads does it pay off?

**Short answer, as of 20 November 2026.**
- **Engineering: yes.** LMI is a native Qdrant index on v1.20.2. It is built by the optimizer, persisted, reopened
  without retraining, snapshot-restored and served through the normal search path, including adaptive filtered search.
- **Science: as a static index, no, on this workload.**
  - The learned router never beat plain centroid routing (IVF) on the same partition.
  - IVF needs about half the candidates at matched recall at 10M.
  - HNSW is 10–27× faster at matched recall.
  - Neighbour-supervised training and better calibration did not change this.
  - LMI's real advantages are index size (about 10× smaller than HNSW) and build simplicity.
- **Dynamic index (DLI): it works end to end, but costs more.** A Dynamic Learned Index runs inside Qdrant with
  native optimizer publication, recovery and concurrent reads. At 10M it needs about 45% more candidate work than a
  single static LMI over the same data. The extra work is caused by the unpartitioned insertion buffer and the
  allocation policy, not by the independent level models.

**Update, as of 6 December 2026** (Parts XIV–XXIII; the 20 November answer above is kept as written).
- **DLI-best,** Sommerová's DLI plus vacuum, consolidation and proportional allocation, needs 7–35% less work than her
  E1 in the preregistered primary (11 of 12 decisions supported, replicated on W2 and W3), but on other datasets only
  in 6 of 14 cells (A9).
- **At matched recall a dynamic learned index is not competitive:** DLI-best needs 4–17× the work of a static LMI
  rebuilt per batch, 9–35× IVF's and about 27× HNSW's graph on insert-only data. What it buys is maintenance 55–200×
  cheaper than rebuilding (55–470× with W4's rebuilds, A12) and an index of 5–8 B per point (HNSW about 140 B).
- **The CLI arms** beat both DLI variants everywhere and still need more work than the rebuilt static baselines; a
  centroid-routed CLI beats the MLP-routed one in every cell.
- **On Qdrant's production search path (A11)** HNSW is 12–46× faster than every learned arm (about 0.65 ms per
  query) for CLI and C-CLI. Less work does not mean less time: both score fewer vectors than DLI-best and are slower.
  DLI-best is the fastest learned arm (corrected 23 December, A17: the first release timed it 3-5× too slow).
- **Task 4.3 (A10) is answered on Qdrant**, every part cross-checked by the second analyzer:
  - filtering (A10.1): DLI-best keeps its edge over E1 down to 10% selectivity; HNSW leads wherever decidable;
  - memory (A10.2): under a cap DLI-best collapses (125–191× its in-memory latency) while HNSW degrades 12–14×;
  - distributed (A10.3, real cluster, 1–4 nodes): sharding multiplies DLI-best's work (2.2–2.6×) but latency follows
    the work per shard (4 nodes 35% faster than 1); HNSW stays 6–10× faster.
- **A12 (amortized cost):** DLI-best is cheaper per query than per-batch rebuilds only below about 2–34 queries per
  inserted point, and than Qdrant's HNSW only below 0.03–0.10 (never on W3–W5).
- **Still running (6 Dec):** A14 (CLI and C-CLI added to A12 and to all three Task 4.3 questions); A13 (scale, 100M or
  the frozen 10M fallback, decided on 13 Dec); PostgreSQL's own Task 4.3 (F-PG, M-PG, D-PG).
- **Status, 7 Dec** (added; the bullets above are kept as written):
  - **Integration:** abrupt kills (A15) and snapshots, restore and shard transfer between nodes (A16) now pass for
    DLI and CLI; A16 found and fixed two defects (`INTEGRATION_STATUS.md`).
  - **A13 runs at 100M:** the CODA group's copy was opened to this account and its md5 verified, so the 100M branch
    is recorded (A13.9); CLI and C-CLI join A13 and IVF/5 may use 60 h jobs (A13.10, frozen); S-LMI is not run.
  - **A14:** A14.1, A14.2 and A14.4 released after the independent check agreed (A14.2 after the author fixed the
    latency percentile convention, A14.5); A14.3 main runs on the cluster. Under filters C-CLI keeps its edge to
    s = 0.03; under a memory cap the MLP-routed CLI does not fit B + F even at f = 1.0; on the production path C-CLI is
    the slowest arm to maintain, and never cheaper than DLI-best (corrected 23 December, A17).
- **Status, 9 Dec** (added): A14.3's analysis is complete and waits for the independent check. A13 runs at the
  prior theses' 100M bucket sizes (A13.11); the CLI write path was made 5–20× faster with bit-identical results; every
  gate has passed; the pilots are running (Part XXIV).
- **Status, 8 Dec** (added):
  - **A14.3:** every run is measured and admissible except one resumed part (26394660, queued). Six runs that hung
    after measuring and one cut by its walltime were recovered under A14.6, written before the analysis; two runs
    killed by a DNS outage were rerun.
  - **A13:** plan and gold at 100M built, parity gates passed for all six arms, six pilots queued; the analysis code
    exists before any row.
  - **PostgreSQL:** the cross-engine replication (R3) agrees with Qdrant on the algorithmic questions (multi-level
    penalty 2.35 against 2.40; retraining under drift +10.3 against +11.4 pp); its Task 4.3 runs are in progress
    (F-PG re-planned to finish 13–18 Dec; all 18 M-PG capped runs completed and passed; D-PG gate passed 7 Dec). Part XXI tells the whole track.
- **Status, 16 Dec** (added): the cross-dataset study now exists in both engines (A9-PG). DLI-best needs at least 10% less
  work than E1 in 5 of 10 PostgreSQL cells, and Qdrant decides the same in 9 of those 10. HNSW needs less work than
  DLI-best, CLI and C-CLI in all nine decided PostgreSQL cells (Part XXIV, 16 December).
- **Status, 17 Dec** (added): the shift and heavy-delete streams now exist in both engines (W3–W5-PG). Five of six W3 decisions
  on DLI-best against E1 match. In PostgreSQL the 10% claim replicates on `ids` only; in Qdrant on `ids` and `ood`.
- **Status, 19 Dec** (added): PostgreSQL now also has AG News and Llama, as a follow-up. The 10% claim holds on AG News in both
  engines. On Llama it fails in PostgreSQL and cannot be decided in Qdrant.

**Timeline.**

| Dates (2026) | Track | What happened | Outcome |
|---|---|---|---|
| 2–22 Sep | Exploration | Reading, Qdrant inspection, Phases A–D: a dummy LMI, then candidate routing and scoring | Integration seam found |
| 24 Sep | Alignment | Supervisor-aligned priorities: a first-class index, with Qdrant owning everything authoritative | Direction fixed |
| 23–26 Sep | Native integration | Phase E/E2: database-owned training, persistence, lifecycle, snapshots | **Implemented and tested** |
| 26–30 Sep | Router science | Phase F (100K): MLP needs 42% more candidates than centroid; F.2–F.4: undertraining diagnosed, oracle headroom found | Negative baseline, then explained |
| 1–6 Oct | Scaling | Phase S/S.3: compact postings, streaming build, batch/tch routing, spherical k-means, 10M builds | 10M build feasible |
| 5–11 Oct | Diagnosis | Phase G: 10.12M recall 0.815 at nprobe 4, router-limited; independent audit | Router is the bottleneck |
| 13 Oct – 3 Nov | HPC campaign | SISAP23 matched Plain/LMI/HNSW at 10.12M; a chain of infrastructure incidents | **Accepted 3 Nov:** LMI 27× slower than HNSW at recall 0.95 |
| 20–22 Oct | Bellitto's proposal | Sandbox: PCA + incremental statistics instead of CLI's MLP, stages A–F on 300K and VIBE | Cheaper than CLI, no robust gain over IVF (Part VIb) |
| 10–12 Nov | Port | v1.20 port, 9,980/9,980 identical rankings | Compatible |
| 12–18 Nov | DLI | 45 continuations: functional DLI, 300K and 10M runs, audit, H-10M | DLI costs more than static |
| 18–19 Nov | Ablation | Static LMI versus IVF, Tiers 1–3B (1M offline to 10M native) | IVF wins everywhere |
| 19 Nov | Filtering | Adaptive filtered search plus a preregistered probing study | B0 stays; calibration fixes the recall cliff |
| 19–20 Nov | Supervised routing | Neighbour-supervised routers over IVF-8192 | **Negative** (gate failed) |
| 20 Nov | Repository | 18 worktrees and 23 branches consolidated into `main` plus tags; synced to v1.20.2 | Clean baseline |
| 20–22 Nov | Emma path | Sommerová-faithful DLI (E1) at 1M and 10M; Phase 3 preregistered | E1 2.4× matched static work |
| 23–25 Nov | Phase 3 | Deletes, shift, consolidation, calibrated allocation at 1M | Vacuum fixes deletes; reuse fails under drift; consolidation −16% |
| 23–26 Nov | DLI-best | Policy replay, allocation tie-break, integration pilot, static-vs-DLI pilots | DLI-best fixed; G1 gold |
| 26 Nov – 1 Dec | Final benchmark | Preregistered primary, 5 workloads, 2 seeds, 5 arms + CLI (A8) | DLI-best beats E1; loses to static, IVF, HNSW at matched recall |
| 29 Nov – 2 Dec | A9 | Seven more datasets, two-analyzer agreement | DLI-best > E1 in 6 of 14 cells |
| 2–6 Dec | A10 (Task 4.3) | Filtered search (14 jobs), memory budget (9 capped jobs), multi-node gate and 19 cluster runs | A10.1, A10.2, A10.3 released, each cross-checked |
| 3–5 Dec | A11 | Every arm timed through `Collection::search` (22 jobs), two-analyzer agreement | HNSW 12–46× faster than CLI and C-CLI; DLI-best corrected on 23 Dec (A17) |
| 4–5 Dec | A12, A13, C1 | Secondaries and amortized cost; 100M study frozen (data missing); exact 0.90 rule | A12 released; C1: one boundary cell, no decision changed |
| 6 Dec | A13.8, A14 | 10M fallback frozen; CLI and C-CLI added to A12, memory, distributed and filtering (new filtered CLI route, server step endpoint) | A14.1 computed; A14.2–A14.4 jobs running |
| 6–7 Dec | A15, A16 | Crash injection; snapshots, restore and shard transfer (two defects fixed) | Every trial and run passes |
| 7 Dec | A13 | 100M data available and verified; branch recorded; CLI arms and 60 h IVF jobs added (A13.10); prepare and parity jobs submitted | 100M study under way |
| 7–8 Dec | A14.3 | DNS outage, six runs hung after measuring, one walltime cut; recovered under A14.6; one resumed part | Analysis waits for the resumed part |
| 8 Dec | A13 | Prepare and parity complete; six pilots queued; analyzer written before data | Pilots queued |
| 8–9 Dec | A13.11 | 100M bucket sizes from the prior theses (b 10K, b_max 10,240); CLI placement batched, bit-identical, 5–20× faster | All gates passed; pilots under way |
| 9 Dec | A14.3 | Resumed part complete; input list frozen; analysis 26412201 (41/41 admitted) | Held for the independent check |
| 2 Nov – 8 Dec | PostgreSQL | Native `lmi`, `dli` (temporal) and CLI access methods; R3 replication of Phase 3; second analyzer for Qdrant; Task 4.3 (F-PG, M-PG, D-PG) | Algorithmic findings reproduce; Task 4.3 running (Part XXI) |
| 16 Dec | A9-PG | Cross-dataset study on PostgreSQL, five cosine datasets, two-analyzer agreement | DLI-best > E1 in 5 of 10 cells; same decision as Qdrant in 9 of 10 |
| 17 Dec | W3–W5-PG | Shift (two seeds) and heavy deletes on PostgreSQL, two-analyzer agreement | 10% claim over E1 replicates on W3 `ids` only; 5 of 6 W3 decisions match Qdrant |
| 17 Dec | A13.16 | Real full search on the saved 100M states of E1 and DLI-best | Both pass at batch 20; both arms accepted, batches 0–15 as a recorded deviation |
| 17 Dec | A14.3-PG | CLI and C-CLI on 1, 2 and 4 PostgreSQL servers, two-analyzer agreement after one correction | Work grows as in Qdrant, latency falls; all eight scaling decisions match |
| 17 Dec | Page reuse (PostgreSQL) | Paired runs with page reuse off and on, and rebuilt M-PG snapshots | Index 11–36% smaller, same answers and work, latency within tolerance; no rerun needed |
| 19 Dec | AG News and Llama (PostgreSQL) | All arms with Euclidean and inner-product distance, follow-up to A9-PG, two-analyzer agreement | 10% claim over E1 holds on AG News, fails on Llama, where HNSW never reaches 0.90 |

---

## 1. Background

### 1.1 Exact and approximate nearest-neighbour search

A vector database stores embeddings $x_i \in \mathbb{R}^d$. In this project they are CLIP image/text embeddings,
$d = 768$. A query $q$ asks for the $k$ stored vectors most similar to it. With **cosine similarity** on
unit-normalised vectors, similarity is the dot product $q \cdot x$.

**Exact search** (Qdrant's *Plain* index) scores every vector: $O(Nd)$ work per query. It is authoritative and gives
the ground truth, but at $N = 10^7$ that is $7.7 \times 10^9$ multiply-adds per query.

**Approximate (ANN) search** scores only a *candidate set* $C(q)$ and returns the best $k$ among them. Quality is
measured as **Recall@k**: the fraction of the true top-$k$ that is returned,
$$\text{R@}k(q) = \frac{|\text{returned}(q) \cap \text{true}_k(q)|}{k}.$$
Throughout the project, the main cost proxy is the **number of candidates scored**, $|C(q)|$. On this workload,
exact scoring of candidates dominates query time: about 91% of LMI's latency at 10M (§V, §VI). Index-structure
overhead (routing a query, traversing a graph) is second order.

> **Why candidates are the right currency, and their limits.** At matched recall, fewer candidates means less memory
> traffic and less arithmetic. That makes candidates hardware-independent and cheap to compute offline.
> Candidates miss three things: (a) routing cost; (b) *where* candidates live, since random reads from cold storage cost
> far more than cached sequential ones (the NFS incident in §VI, the DLI cold member in §VIII); and (c) per-candidate
> overheads such as filter checks. The project therefore always pairs candidate counts with native latency before
> drawing a final conclusion.

### 1.2 Partition-based indexes: IVF

**IVF (inverted file)** partitions the corpus into $B$ buckets with k-means and stores one *posting list* of IDs per
bucket. At query time it ranks buckets by the similarity of $q$ to each bucket's centroid $c_b$, then scores every
vector in the top **nprobe** buckets.

- **Pros:** simple; small index (centroids plus IDs); cheap to build; work is predictable from nprobe.
- **Cons:** the recall/work trade-off is coarse; an uneven bucket size makes work vary per query; high recall needs
  many probes, because a true neighbour can sit across a Voronoi boundary.

A key fact used repeatedly: **nearest-centroid assignment is an affine rule.**
$$\arg\min_b \lVert x - c_b \rVert^2 = \arg\max_b \left(2\,c_b \cdot x - \lVert c_b \rVert^2\right).$$
So the k-means partition is exactly representable by a linear layer, and a neural router is only useful if it learns
something *better* than the partition that taught it. This is why the project always ran the **centroid and affine
controls** next to the MLP (Phase F onwards).

**Spherical k-means** (Phase S.3C) is the cosine version. It assigns by maximum dot product and re-normalises the
centroids to unit length. Plain Euclidean k-means on unit vectors produces non-unit centroids, whose norms bias the
assignment. That is the reason for the switch.

### 1.3 Graph indexes: HNSW

**HNSW** builds a multi-layer proximity graph and answers a query by greedy best-first traversal; `ef` sets the
size of the search frontier. It visits a few thousand vectors where IVF/LMI score tens of thousands, because it
navigates *towards* the neighbours instead of scanning whole regions.

- **Pros:** very low latency at high recall; Qdrant's default index and heavily optimised.
- **Cons:** large index (graph edges: 516–702 MB at 10M, against LMI's 49 MB); expensive build; filtered search needs
  special handling; incremental updates are cheap. Deletions are often said to degrade the graph; in Qdrant the
  cost seen under deletes turned out to be its unindexed tail of recent points, not the graph (Part XVI).

### 1.4 The Learned Metric Index (LMI)

LMI (Coda Research Group, MUNI: SISAP challenge papers and theses) replaces IVF's centroid ranking with a neural
**router**:
1. **Teacher:** k-means on a training sample gives $B$ clusters, and every sample point gets a bucket *label*.
2. **Router:** an MLP (768 → hidden → $B$, ReLU) is trained with cross-entropy to predict a point's label.
3. **Postings:** the *trained router* classifies every corpus vector. A vector goes to the bucket the MLP predicts,
   which is not necessarily the k-means bucket.
4. **Query:** the MLP scores all $B$ buckets for $q$; the top nprobe buckets' postings are scored exactly.

The hope is that a non-linear router ranks buckets better than distance to a centroid, so it needs fewer probes at the
same recall. **The cost** is training (a LibTorch dependency), a per-query forward pass ($768 \cdot H + H \cdot B$
multiply-adds) and a partition that depends on the model's errors.

**The oracle bound** used throughout: for a fixed partition, an *oracle* router probes the buckets that actually
contain the most true neighbours. Its recall at nprobe is an upper bound for *any* router on that partition. The gap
(oracle minus router) measures routing quality; the gap (1 minus oracle) measures partition quality.

---

## Part I: exploration and alignment (2–24 September)

**Sources:** `Records/` (starter, plan of work, meeting transcripts) and `Progress_Ladder/` PDFs: Preliminary LMI
characterisation (16 Sep), Qdrant v1.19 static inspection (17 Sep), Phases A–D (17–22 Sep).

The work started from the MUNI LMI line (Python prototypes, SISAP 2023/2024 challenge code, a Rust LMI) and a plan of
work. The first two weeks were reading and inspection:
- **Preliminary characterisation:** what LMI is, its configuration knobs, how its teacher/router/postings fit together.
- **Phase A, Qdrant inspection:** collections → shards → segments → vector index; where a new index type could be inserted.
- **Phase B, dummy LMI:** a placeholder index wired into Qdrant, to learn ownership: who holds vectors, IDs, deletions.
- **Phase C, candidate routing with Qdrant scoring:** the central design choice. LMI produces *candidate offsets*
  only, and Qdrant's own scorer computes the exact scores.
- **Phase D, static learned routing integration:** a trained router serving queries inside a segment.

**The supervisor-aligned decision (24 Sep, `Supervisor_Aligned_LMI_Priorities.md`).** LMI must be a *first-class
physical index*: creatable through Qdrant's normal lifecycle, with no external Python training or manual model import.
Qdrant stays the owner of vectors, identifiers, visibility/deletion, storage and final scoring. LMI owns only auxiliary
routing state and postings of **segment-local offsets** (`PointOffsetType`), never external IDs. Query-plan selection
(choosing Plain/HNSW/LMI per query) was deferred.

> **Why the ownership rule matters.** In a database, an index is an *access path*, not a second copy of the data.
> If LMI stored its own vectors or IDs, every delete, update, snapshot and crash recovery would have to be done twice
> and kept consistent. Postings of segment-local offsets inherit Qdrant's visibility for free: a deleted point is
> masked by the ID tracker and never scored. The price is that postings are only valid for one physical segment.
> A merge or rebuild must regenerate them. This price comes back in the DLI work (§VIII).

**Ideas raised but not pursued then.**
- Giovanni Bellitto (Catania) suggested replacing the MLP with *prototype key–value routing* inspired by continual
  learning's Learning-to-Prompt (`Records/aligns.txt`, 30 Sep).
- A statistical router research note followed (14 Oct).

These were not implemented in Qdrant. The statistical router was tested in a separate sandbox on 20–22 October
(Part VIb). The later ablation (§IX) and the analysis in §XI show why a geometry-plus-statistics router is the natural
control any learned router must beat.

---

## Part II: making LMI a real Qdrant index (23 September – 7 October)

**Sources:** `docs/lmi-phase-e.md`, `docs/lmi-phase-e2.md`, `docs/lmi-phase-e2-final.md` (in tag
`archive/thesis/lmi-integration`). Commits `4f3bd3798` (23 Sep) to `a1987b504` (26 Sep).

### What was built
- **Configuration:** `vectors.lmi_config` per named vector, through REST/gRPC → collection → shard optimizer.
- **Construction:** the optimizer's `SegmentBuilder → build_vector_index` calls the LMI builder, which reads Qdrant's own
  vector storage, samples, trains (CPU, LibTorch behind the `lmi-training` feature), exports a native model, and
  classifies the corpus into postings.
- **Persistence:** `lmi_state.json` plus router and postings files, saved with the segment.
- **Native open:** reopening loads and validates state *without training*. A binary without `lmi-training` can serve
  but not build.
- **Lifecycle (E2):** deferred points, update/rebuild after corpus change, mixed named vectors (LMI and HNSW on
  different fields), snapshot restore, rejection of corrupt or mismatched state (version, dimension, count, model shape).

### Engineering problems met
1. **Stable Rust compatibility.** The `kmeans 1.1.0` crate needed nightly features, so clustering was reimplemented.
2. **Persistence could not be postponed.** `SegmentBuilder` drops built indexes, publishes the directory and *reloads*
   the segment. An in-memory model disappears during a normal build, so the persisted format had to exist first.
3. **Native inference does not mean a LibTorch-free server.** Query routing used a native Rust MLP, but a
   training-enabled server still links LibTorch.
4. **Structural validation is not authentication.** A same-shaped state from another corpus would pass. This was
   recorded as a limitation (no corpus fingerprint).

**Outcome (Measured):** 35–36 LMI integration tests passing (candidate scoring, dummy, Phases C/D/E/E2), plus snapshot
and corruption controls. Filtered, quantized and non-default-parameter queries *fell back to Plain*. Filtered
learned search only arrived in November (§X).

---

## Part III: does the learned router work? Phases F–F.4 at 100K

**Sources:** `docs/lmi-phase-f*.md`, `Progress_Ladder/Phase_F*_Report.md`, the supervisor briefing. 99,780 LAION CLIP-768
vectors, cosine, $k = 10$, 64 buckets.

### Phase F (26 Sep): the honest baseline
At Recall@10 ≈ 0.90 (nprobe 4), centroid routing needed **10,197** candidates and the MLP **14,504** (+42%). Median
latency was 3.53 ms (centroid) and 4.91 ms (MLP) against 0.16 ms for HNSW at ef 16 (corrected 9 Dec against
`docs/lmi-phase-f.md`; this line previously read "0.16 ms against 3.5 ms", which was the centroid's time). The MLP had
**24 of 64 buckets empty**: no corpus point was ever predicted there.

### Phase F.2 (27 Sep): diagnosis, not tuning
- **Finding:** the 30-epoch baseline was **underfit**. All 24 empty classes had training examples (1–29 each), but
  training accuracy was only 71.7%.
  - With more epochs and samples, empty buckets fell to 10, then to 1–2.
  - Selected 4,096-sample / 60-epoch models used **9,372–9,566** candidates against centroid's **10,231** near 0.90.
- **Key conceptual lesson:** *teacher agreement and ANN recall measure different things.* A router can disagree with
  k-means on the top-1 label and still retrieve well, because retrieval probes several buckets. Conversely, perfect
  agreement guarantees nothing about the second-ranked bucket.

### Phase F.3 (30 Sep): frozen models, validation-locked comparison
This was the first use of the statistical protocol that became standard:
1. Choose the operating point on **validation** queries (300): the smallest nprobe whose mean recall reaches the target.
2. Freeze the choices, then evaluate once on **test** queries (1,000).
3. Report **paired query bootstrap** intervals (2,000 resamples).

> **Why paired bootstrap.** Two methods answer the same queries, so their per-query differences are paired.
> Resampling *queries* (not methods independently) gives an interval for the mean difference that accounts for
> query difficulty, which varies far more than the methods differ. A **non-inferiority margin** (here 0.01 recall)
> asks "is B at most 0.01 worse than A?", which is the right question when B is cheaper.

**Result.** At 0.90 the frozen MLPs saved 9.6–10.0% of candidates, but only one of three seeds met the recall margin.
At 0.95 they saved 4.3–4.5% and all met it. This was a real but small local result.

### Phase F.4 (30 Sep): oracle headroom and the first retrieval-target router
- At 4 probes the oracle reaches Recall@10 **0.980** and the MLP **0.882**: 0.098 of headroom is lost to routing.
- A **retrieval-target MLP**, trained on which buckets hold each query's true neighbours instead of on k-means labels,
  reached 0.907, but with more candidates.
- **This is the idea that returned on 19 November as "supervised routing" (§XI)**, seven weeks and many experiments later.

### Two failed first attempts (kept as evidence)
- **F.3 attempt 1: a boundary tie (29 Sep).** The native run stopped before any timing. Its assertion "membership
  recall must agree with native scorer" failed with 9 against 10, because two valid top-10 results differed by one
  ID at an *equal-score* boundary. Eleven queries had equal scores in their last two positions. The fix was in the
  harness, not in search:
  - both exact and candidate paths request $k+1$ and expand while the rank-10 score equals the last retrieved score;
  - results are sorted by score, then by offset;
  - full-probe results must match exact IDs *and* scores.

  The same split, frozen models and selection rule were kept, with no tuning after the failure.
  Evidence: `~/work/lmi-phase-f3-attempt1-tie-failure/` (now archived), and `docs/lmi-phase-f3.md` §"Boundary-tie
  correction".
  This was the first appearance of the **tie problem**, which returned in Phase S.3B2a and in the SISAP23 Plain
  validation (§VI).
- **F.4 attempt 1: "selection bug" (30 Sep).** The first attempt trained the three retrieval-target MLPs and wrote
  its ground truth and router observations. It never wrote its operating-point selection
  (`selection.json`, `selected_operating_points.*`). Its protocol is byte-for-byte the same as the final run's. Its only
  saved log is an unrelated Rust compile error (an iterator pattern mismatch) that was fixed before the run. *No
  surviving document states the bug itself.* What the folder shows is a failure at the validation-based
  operating-point selection step, followed by a rerun with an unchanged protocol. Evidence:
  `~/work/lmi-phase-f4-attempt1-selection-bug/` (now archived).

**Lesson.** Preserving failed attempts under explicit names was the right habit: it lets a reviewer check that no
tuning happened between attempts. Missing in F.4 was a written cause, which the later campaign reports always included.

**Pros and cons of the Phase F protocol.** It established controls (centroid/affine), held-out queries and paired
intervals early. Its weakness was scale: 100K vectors, 64 buckets and 100–1,000 queries are far from the 10M regime,
where bucket counts in the thousands change the picture (§IX).

---

## Part IV: scaling engineering, Phase S (1–6 October)

**Sources:** `docs/lmi-phase-s*.md`. Commits `6f7085b9c` (1 Oct) to `e360295aa` (6 Oct). This was the most purely
engineering phase. Each change was validated by byte-identical outputs or exact parity checks.

| Step | Problem | Solution | Theory and trade-off |
|---|---|---|---|
| S.1 compact postings | One vector of IDs per bucket wastes memory and allocations | One `u32` offset array plus a $B+1$ boundary array (CSR layout); v2 three-file format; v1 reader kept | CSR is the standard sparse-row layout: $O(N + B)$ memory, contiguous scans. Offsets are segment-local, which is fine under the ownership rule |
| S.2 streaming build | Holding every label and offset at 10M is too much RAM | Two passes: *count* bucket sizes, prefix-sum boundaries, then *fill* | Trades a second routing pass for $O(B)$ extra memory |
| S.3A top-1 routing and a memory planner | The build-time classifier used full top-k machinery | Dedicated top-1 path; explicit resource planner (policy C) | Planning memory up front avoids out-of-memory failures in the optimizer |
| S.3B1 native batch routing | Row-at-a-time routing is slow | Bounded native batches | Little gain: scalar Rust without BLAS is compute-bound |
| S.3B2 tch batch routing | Same | Route corpus batches through LibTorch: **6–21× faster** | Bigger batches reach BLAS kernels; logits memory is bounded by $K \times B$ |
| S.3B2a tie-safe routing | Torch and native disagreed on 2 of 1M SIFT1M rows | When the top-2 logits differ by at most $4\varepsilon(1+\max\lvert s\rvert)$, fall back to native | **Floating-point addition is not associative.** Different reduction orders give different last bits, so near-ties flip. The rule is relative, symmetric and nonzero near 0. The multiplier 4 was the smallest *tested* value covering all 137 generated near-boundary cases |
| S.3C spherical k-means | Euclidean Lloyd on cosine data biases toward large-norm centroids | Spherical k-means with an f64 scalar oracle | Correct metric; the f32 SIMD production path may still differ at exact ties |
| S.3D 10M Lance build | First end-to-end 10M | Bounded ingestion, one trained build, persisted and reopened | Showed the routing passes dominate: count 1,374 s plus fill 1,376 s |
| S.3E cached labels | The corpus was routed twice | Cache `u16` labels after pass 1 (2 bytes × $N$ = 20 MB at 10M) | Halves routing; works only while $B \le 65{,}536$ |

**A negative result inside Phase S (S.3B2a).** On a synthetic $B = 10{,}000$ fixture the tie-safe fallback fired on
*every* row: the generated weights repeated every 3,811 buckets and so produced exact ties. Throughput collapsed to
the native speed. The acceleration was therefore never made a default. It stayed an environment-gated option.

---

## Part V: Phase G, the 10M failure analysis (5–11 October)

**Sources:** `docs/lmi-sisap2023.md`, `docs/lmi-phase-g.md`, `Progress_Ladder/lmi-comprehensive-audit.md`
(11 Oct).

**Accepted 5 Oct:** the SISAP 2023 subset (**10,120,191** × 768 Float16, not exactly 10M, because the official gold
references IDs above 10,000,000) was built with $B = 3162$, hidden 512, a 250K sample, 30 epochs and nprobe 4.
Mean Recall@10 was **0.815** at 17,667 candidates per query (0.17% of the corpus). HTTP p50 was 13.3 ms, but p95 was 171 ms.

**Phase G question:** why only 0.815? The **TT/TM/MT/MM decomposition** crosses teacher or model *placement*
(which bucket holds a point) with teacher or model *routing* (which buckets the query probes):

| | Model routing | Teacher routing |
|---|---|---|
| Model placement | MM: what is deployed | MT |
| Teacher placement | TM | TT: k-means with centroid routing |

Comparing the cells separates partition loss from routing loss.

**Coverage at the same postings:**

| nprobe | Oracle coverage | Router coverage |
|---:|---:|---:|
| 1 | 0.664 | 0.559 |
| 4 | 0.949 | 0.819 |
| 8 | 0.999 | 0.892 |
| 16 | 1.000 | 0.940 |

**Decision G1: ROUTER-LIMITED.** The oracle–router gap (0.13) is larger than the partition ceiling (0.05).

**G3/G4, planner and multi-index:** a negative result. In Qdrant's segment format one vector field has exactly one
index, so a three-way Plain/HNSW/LMI planner is not a local change. LMI and HNSW are mutually exclusive per field.

**The 11 Oct independent audit** found the deepest *measurement* caution of the whole project. The official ground
truth ranks normalised source vectors in high precision. Qdrant ranks its **stored Float16** vectors with
half-precision arithmetic. So even an exhaustive scan does not have official recall exactly 1.0. Recall against
official gold and exactness against the stored representation are **two different contracts**. That later broke a
validator (§VI, "Plain row 333").

---

## Part VI: the SISAP23 matched campaign on MetaCentrum (13 October – 3 November)

**Sources:** `tools/lmi/sisap23_matched/*.md` (tag `archive/rescue/sisap23-small-lifecycle-wip`),
`Progress_Ladder/SISAP23_LMI_INCIDENT_REPORT_2026-10-26.md`, `STATIC_LMI_RESEARCH_REPORT.md` §6 and §8.

### Design
A **matched benchmark** in the same Qdrant (1.19.2): Plain, LMI and two HNSW configurations (A: m 16/ef_c 100;
B: m 32/ef_c 200).
- **Shared data:** identical prepared corpus bytes, one shard, one segment, Float16 cold vector storage.
- **Queries:** a 1,000-query panel × 3 repetitions, plus the full 9,980 official queries.
- **Sweeps:** LMI nprobe 1–256 and HNSW ef 16–1024.
- **Infrastructure:** PBS jobs on MetaCentrum with immutable generations, hash manifests and a final independent validator.

### The incident chain
This campaign took three weeks instead of days. Each incident taught something general:

| Date | Incident | Root cause | Fix and lesson |
|---|---|---|---|
| 13 Oct | Plain 10M build: **1,679 points missing** after reopen | `WaitUntil::Visible` waits for search visibility, not a durable segment flush; the job stopped before the flush | WAL inspection and replay on scratch copies restored all 1,679 vectors. **Visibility ≠ durability**; count checks must read *persisted* state |
| 14–15 Oct | Diagnosing safely | The original collection was evidence | Rule adopted: never open the original; copy it, verify byte-for-byte, then experiment |
| 16 Oct | LMI build rejected for memory (exit 101); the fixture then waited up to 48 h while the optimizer retried | The admission guard computed cgroup limit minus usage, and **kernel usage includes reclaimable page cache**; `OptimizersStatus::Error` was ignored | Cache-aware admission; fail on optimizer error. **Never trust a wait loop that cannot fail** |
| 19–20 Oct | Publishing a generation failed: `renameat2(RENAME_NOREPLACE)` returned errno 22 | The NFS filesystem does not support that flag | Publication by immutable generation descriptors instead of directory rename; tested on tiny fixtures first |
| 22 Oct | Build "complete" but with **two live segments** | `wait_for_index` accepted the *aggregate* indexed count, not one segment; Green is a snapshot, not durable | Require exact point count, Green, and a persisted topology check |
| 23–26 Oct | Full LMI build: **search timeout** in validation | Exact scoring of 18,543 routed candidates from **cold NFS** took more than 60 s (page faults); the router took 7.5 ms. Warm: 78 ms | It was I/O, not routing or fallback. **Low CPU does not mean stalled.** Stage data to local SSD and separate integrity checks from functional checks |
| 26 Oct | Diagnostic job died in 10 s | `set -Eeuo pipefail` plus a variable read before assignment in `common-env.sh` | Assign before use; validate the environment before the expensive stage |
| (later) | A validator demanded that Plain have official Recall@10 = 1.0 | The Float16 contract (§V) | Measure official recall separately; prove exhaustive-scan validity by other means |
| (later) | Plain "v7" tie: a different top-k order from history | Exact equal scores; history is not a unique oracle for ties | Accept equal-score permutations after rescoring; no near-tie tolerance |

### Accepted result (3 November)
The final five jobs (Plain 25206053, LMI 25228294, HNSW-A 25228296, HNSW-B 25228298, validator 25228301) all
exited 0 and passed the final validator.

| Method at recall ≥ 0.95 | Median latency | Recall@10 (panel) |
|---|---:|---:|
| LMI nprobe 30 | 36.9 ms | 0.960 |
| HNSW-A ef 256 | 1.38 ms | 0.958 |
| HNSW-B ef 128 | 1.34 ms | 0.957 |
| Plain (exhaustive) | 564 ms | 0.997 |

- **LMI is about 27× slower than HNSW at matched recall.**
- **Decomposition:** 117,212 candidates (1.16% of the corpus), 33.4 ms of scoring and 3.1 ms of routing. Scoring is
  91% of the time.
- **Index-only bytes:** LMI 48.6 MB against HNSW 516–702 MB, about 10–14× smaller.
- **Build time:** LMI 1,989 s against HNSW-A 6,911 s.

**Interpretation.** The gap is the *volume* of vectors that bucket partitioning must score to reach high recall, not
neural inference. That diagnosis drove everything after it: the IVF ablation (§IX) and supervised routing (§XI) both
attack routing quality, because routing quality sets the candidate volume.

---

## Part VIb: the statistical-routing proposal (Bellitto, 20–22 October)

*Added 9 December 2026. Source: the sandbox campaign `$WINHOME\Workspace\Sandbox\cli-stat-router` (Windows,
outside the repositories): `results/FINAL_RESEARCH_REPORT.md`, `results/FINAL_ARTIFACT_INDEX.md`, the stage findings
under `results/stage_*`, and `results/communication/` (briefs for Bellitto and David). Numbers below are copied from
the final report.*

**The proposal.** Giovanni Bellitto suggested (Part I) that CLI's continually retrained MLP could be replaced by a fixed
PCA representation plus incremental bucket statistics: current bucket means and a regularized (total or diagonal)
covariance, updated in closed form as points arrive, with no gradient training. Candidate distances stay in the original
space. A one-thread Python sandbox tested it on the SISAP23 LAION 300K files and, for query shift, on VIBE's CLIP-512
text-to-image set. It measures Recall@30 at a nominal candidate budget (whole buckets visited), not W@0.90, and runs
outside Qdrant.

| Stage | Question | Result |
|---|---|---|
| A (seed 42, 200 held-out queries) | one fixed partition (512 buckets), Recall@30 at nominal 5K | empirical IVF-768 .8430, statistical head .8345, PCA nearest mean .8200; S − IVF −0.0085 [−0.0182, +0.0008] |
| A.1 (5 partition seeds, 1,000 queries) | the same, more seeds | IVF .8493, S full .8407 / diagonal .8401, PCA .8357; the population prior costs about .0056 |
| B.0 | incremental statistics on shared postings | all 72 checks pass (mean error 2.53e-7) |
| B.1 / B.2 | original CLI against the statistical system, 300K streams | 5/3 epochs: CLI .449 vs .762 (insertion); 30/20 epochs raises CLI to .686 vs .774 |
| C (3 seeds, 36 arms) | full systems, nominal 2K | insertion: CLI .646, statistical .828, IVF .772, PCA .735; update 416 s vs 21 s (CLI training 96% of its time); balanced: IVF best (.897) |
| D (3 seeds) | router versus post-split redistribution | redistribution +.053, statistical head +.025; on identical postings S − P only +.0106 |
| E (3 seeds, 54 arms) | matched dynamic IVF-768 | insertion: S-R .8063, I-R .7988, P-R .7737; reverses at 5,000 candidates (−.0063); IVF wins balanced streams and same-postings ranking |
| F.1 | arrival-order shift | ordered: I-R .7898, P-R .7584, S-R .7995; transient losses for all |
| F.2 | text queries against image vectors | I-R .6462, P-R .1102, S-R .5023 (image controls about .84 for all) |

- **Verdict of the campaign:** incremental statistics are a viable, conditional alternative to neural retraining:
  much cheaper to maintain than the adapted CLI, and better in growing streams than that CLI. They are **not** a robust
  advantage over full-dimensional IVF, and a PCA-projected router fails badly on cross-modal queries.
- **What it means for the thesis.** It is the first of six studies (with Phase F, the static ablation, A8, A11 and
  PostgreSQL's CLI replication) in which a centroid-style or statistical router matches or beats a trained MLP router;
  none found a robust MLP advantage (`research/compendium/RESULTS_COMPENDIUM.html` §4). Its numbers are compared with
  the thesis's only in direction.
- **Engineering lessons recorded there:** a host's application control blocked a SciPy DLL (it ran on the system
  Python's libraries with a documented adapter); a seed-42 partition turned out to be built with Euclidean
  MiniBatchKMeans, corrected in A.1; 33 queries had ambiguous exact top-30 ties and got a tie-safe sensitivity run.

---

## Part VII: forward-port to Qdrant v1.20 (10–12 November)

**Sources:** `research/v120-validation/README.md`, `experiments/2026-11-11-v120-parity`.

The integration was ported to official **v1.20.0** in a few commits (`925c3c55d` and following), with static and
scoring regressions and the mixed-segment lifecycle re-validated.

**Parity (Verified):** a freshly built shared v3 state gave **9,980/9,980 identical rankings** between the historical
v1.19 code and v1.20.

**Catch:** the historical 300K collection had `lmi_state.json` version 2, while both current lines require version 3.
Old artifacts cannot simply be reopened; parity had to be shown on a fresh shared state.

**Profiling (12 Nov):** opt-in native profiling showed that *observing* changes performance. Debug builds and
per-query logging distort timings, so they are diagnostics only. Release-mode linking exceeded a 30-minute cap, which
taught the habit of reporting build failures instead of inferring release results from debug.

**CI hygiene:** two PRs against the v1.19 line (#2 lifecycle tests, #3 CI hygiene) separated new defects from
pre-existing nightly-format and lint debt. They were superseded by the v1.20 line and archived in November.

---

## Part VIII: the Dynamic Learned Index (12–18 November)

**Sources:** `research/dli/` (about 50 documents), especially `DEVELOPMENT_JOURNAL.md`,
`FINAL_IMPLEMENTATION_STATUS.md`, `SISAP23_300K_FIRST_RUN.md`, `sisap23_10m/*`, `search_optimization/*`,
`unified_architecture/*`, `selection_frontier/*`. These are 45 "continuations" (numbered work sessions).

### Theory: why a dynamic learned index
A static learned index must be **rebuilt** when data changes. The router reflects the build-time sample, and new
points cannot be placed without retraining. The MUNI **Dynamic Learned Index** (Sommerová, Plhák and Jakubík theses;
`LITERATURE_AND_REFERENCE.md`) applies the classic **Bentley–Saxe logarithmic method**:
- New points go into an unindexed **buffer** of capacity $b$.
- When the buffer fills, it is merged with lower levels into level $i$, of capacity $b \cdot a^i$ (arity $a$).
  Each level is an independently trained LMI.
- A point is rewritten $O(\log_a N)$ times over its life, which amortises rebuild cost.
- At query time every level's router scores its buckets. A **global allocation policy** chooses which buckets, across
  all levels plus the buffer, to scan within a candidate budget.

- **Pros:** amortised updates; bounded rebuild cost; old levels are immutable.
- **Cons:** a query must consult several models whose scores are *not calibrated against each other*; the buffer is
  scanned exhaustively; total write amplification is about $\log_a N$.

### Architecture decision: levels across Qdrant segments (ADR 001)
Placing levels *across segments* (option B) keeps Qdrant's ownership of WAL, IDs and appendable segments. Three hard
facts from the source audit (`QDRANT_ARCHITECTURE_AUDIT.md`, `DLI_RECOVERY_MATRIX.md`) shaped the work:
1. **Holder IDs are transient:** `swap_new` assigns new IDs, so a registry cannot key on them.
2. **The segment manifest is superset-biased:** it may list incomplete or obsolete segments, so it cannot be the
   authoritative level membership.
3. **COW and flush ordering:** deleting an old copy before its replacement is durable can lose data on WAL replay.

### Milestones
- **Continuations 01–21 (12–16 Nov):** test-only registry, pinned views, the native optimizer driving private LMI
  builds, insert-triggered publication, stale-plan rejection, worker panic safety.
- **Continuation 22: FUNCTIONAL EXPERIMENTAL DLI.** A configured LocalShard activates maintenance and search; ordinary
  inserts trigger native publications; graceful reopen restores routing; corrupt metadata falls back safely. Not
  exposed through REST/gRPC.
- **First 300K run (16 Nov):**
  - DLI Recall@10 **0.7625** against static **0.7962** (−3.4 pp);
  - p50 **6.9 ms** against **4.4 ms** (+58%);
  - not recall-matched; a single run.
- **Continuation 23, a masked result.**
  - After deletions, the original code rejected *every* query with nonzero deletions and fell back to exact search,
    so its post-update "recall .997" was the exact fallback.
  - Allowing learned routing after deletion gave the true learned recall: **0.784**.
  - **Lesson:** always count how a result was produced (learned against fallback), not just its recall.
- **Continuation 24, maintenance policies:** geometric DLI rewrote fewer points than static rebuilds but more than a
  size-tiered alternative.
- **Continuation 25, first 10M tracks:**
  - Geometric: Recall@10 **0.402** at budget 2,000, p50 **3.1 s**.
  - The size-tiered run exposed a **storage-mode inheritance bug**: destination segments copied
    `sources.first().config()`, so placement (Cached against Cold) depended on source order. Every latency outlier hit
    the Cold member.
  - Fixed in continuation 26.
- **Continuations 26–28, search optimisation:**
  - **Top-k materialisation** (score all selected vectors, but keep only $k$ per member) is proven safe and is a real
    Pareto improvement.
  - Allocation policies (reserved per level, population density, temperature $T = 2$) are evaluated at *matched actual
    work*. Comparisons at nominal budget had misled: population density looked bad at the same nominal budget but was
    good at matched actual work.
- **Continuations 30–40, quantization:** a scalar-quantized shortlist (128) plus exact rerank gave **1.8× faster**
  warm scoring with identical recall on a 65K collection. It stayed default-off pending recovery and cold-I/O evidence.
- **Continuation 41, independent code audit (Claude Code, 17 Nov).** Twelve findings F1–F12, mostly
  *measurement-validity* defects:
  - an outcome label written before the underfill check;
  - diagnostic I/O inside timed, lock-held sections;
  - a feature flag that switched *static* LMI to a profiled path;
  - ordinary optimizers acting on DLI segments.

  All were fixed or bounded.
- **Continuation 43, concurrency:** 1, 4 and 8 readers, **0 violations**. New finding **F12**: after a graceful stop,
  retired optimizer sources were reloaded beside their replacements (7 segments instead of 2). Fixed by a final sync
  flush for DLI shards (`072be2e0c`).
- **Continuation 42, selection frontier (65K):**
  - At equal scored work, a **single static LMI beats every DLI policy** (+0.011 to +0.239 R@30).
  - The router's ranking costs about 3.5× over a gold-bucket oracle.
- **H-10M (job 25677858, 17–18 Nov), preregistered, the main DLI result:**
  - Static LMI reaches R@30 = 0.90 at **166K** scored vectors per query.
  - DLI-slot needs **305K**, so static needs **45% less** work (95% CI 32–51%).
  - Proportional allocation needs 285K (static 42% less).
  - The curves never cross.
  - **Revised diagnosis:** the gap comes from the exhaustively scored Plain buffer (120,191 points at the time) and
    slot's fixed buffer priority. It does *not* come from independent level models: proportional allocation is
    roughly equal to static at equal *learned* work.

**Status at the end of the track.** DLI is a functional research system inside Qdrant with recovery, concurrency
and safety controls. Scientifically it costs more work than a static index over the same data, for a reason now
understood. The open comparison is a replication against Emma Sommerová's reported results.

---

## Part IX: static LMI versus IVF, the controlled ablation (18–19 November)

**Sources:** `research/lmi/LMI_VS_IVF_ROUTING_ABLATION.md`, preregistrations, `STATIC_LMI_RESEARCH_OPPORTUNITIES.md`,
`STATIC_LMI_INDEPENDENT_AUDIT.md`.

**Question.** Is the MLP router better than the centroid router it was distilled from? Everything earlier mixed
partition and router effects. This ablation separates them: IVF and LMI use **identical infrastructure**. A
research-only exact spherical-centroid router (`44e361b27`) turns the native LMI into native IVF-Flat.

**Design.**
- **Tier 1:** 1M offline lab, $B \in \{64, \dots, 4096\}$, native against converged teacher. Preregistered; Amendment
  01 moved selection to validation queries.
- **Tier 2:** 10M offline confirmation on MetaCentrum.
- **Tier 3A/3B:** 10M **native** Qdrant latency (jobs 25738234 and 25743351).

**Findings.**
1. **The MLP never beats centroid routing on a fixed partition** (centroid/MLP work ratio 0.555–0.995). IVF needs
   3–37% less work than native LMI, and the gap grows with $B$.
2. **The MLP memorises its training sample** (train accuracy 0.997–1.000) instead of learning the partition. The
   router's ranking cost relative to the oracle grows to 11.8× against IVF's 6.7× at $B = 4096$.
3. **Native 10M (Tier 3A):**
   - At the locked R@10 ≈ 0.95, IVF scores **0.551×** the candidates of LMI, with **0.588×** the p50.
   - HNSW is about **16× faster** at p50 (1.30 against 20.5 ms) and **20×** in throughput at 16 threads.
4. **Tier 3B, a finer IVF:**
   - IVF-8192 at nprobe 20 reaches R@10 0.946 in **12.4 ms**: 0.49× the candidates and 0.44× the p50 of IVF-3162.
   - HNSW ef 160 reaches 0.952 in 0.95 ms.
   - The best learned-partition index is therefore still about 13× slower than HNSW.

> **Why the MLP cannot beat its teacher with hard labels (math).** Cross-entropy on one-hot k-means labels is
> minimised by predicting the label distribution $P(b \mid x)$, which for a hard partition is the indicator of $x$'s
> Voronoi cell. The loss is therefore indifferent to how the *other* buckets are ranked. Yet multi-probe retrieval
> (nprobe > 1) depends entirely on ranks 2…nprobe. Centroid scores provide a geometrically meaningful ranking for
> free; an MLP trained on labels has no signal to learn one. This is why the next experiment changed the *target*,
> not the model size (§XI).

**Engineering side-gains:**
- the per-query router overhead was removed (shape check, SIMD dot product, partial top-k: `aaca97f24`);
- spherical k-means assignment was parallelised over the build CPU permit (`3e49dabcd`);
- an underfilled-probe defect was fixed: widen until top-$k$ fills (`15727cc2e`).

---

## Part X: filtered search (19 November)

**Sources:** `research/lmi/filtering/`: baseline, preregistration with Amendment 1, report.

**Problem.** Until now, *any* filter sent LMI to a full Plain scan: correct, but a full scan per query (audit L1).

**Theory: the plan choice.** For a filter matching $m$ points out of $N$:
- **Exact plan:** iterate the matching points through the payload index and score all of them. Cost is about $m$ and
  recall is 1.0.
- **Routed plan:** probe nprobe buckets and score only the candidates that pass the filter. Cost is about the *probe
  volume* $V = \text{nprobe} \cdot N / B$.

Break-even: choose exact when $m \lesssim V$. The planner uses Qdrant's cardinality estimate:
- exact if the estimated maximum is at most $V$;
- routed if the estimated minimum exceeds $V$;
- otherwise a seeded sampling check decides.

The routed plan **widens** nprobe (doubling) until $\min(k, \text{matches})$ results are found.

> **Why filtering hurts routed recall.** With a filter independent of the vectors, keeping fraction $s$ of points,
> the filtered top-$k$ is roughly the unfiltered top-$(k/s)$ thinned out. Recall then depends on routing quality at
> depth $k/s$, which is much deeper than $k$. Recall therefore falls as $s$ falls unless more buckets are probed.

**Results (SISAP23 300K, IVF and MLP).**
- **Baseline (B0, nprobe 16):** routed is 12–38× faster than exact. IVF R@10 falls 0.953 → 0.874 from $s = 1$ to 3%.
- **Probing study:** preregistered; validation/test split; 720,000 policy records; 0 native/simulation mismatches.
  - Recall-calibrated policies (R1/R2) keep mean R@10 ≥ 0.94 at every selectivity. B0's recall cliff (0.876 IVF,
    0.835 MLP at 3%) disappears, at 1.8–6× B0's latency.
  - Choosing on cost alone is unsafe. The cost model routed $s = 0.01$ at nprobe 8 and got recall 0.66, where exact
    gives 1.0 in 0.33 ms.
  - A **mean-recall target is not a per-query guarantee**: 20–28% of queries fall below target and the 5th percentile
    is 0.8.
  - **Correlated (slab) filters break calibration transfer** (exploratory). This is the one case where filter-aware
    routing could matter.
  - The preregistered adoption criterion was **not met**, so B0 stays the default.

**Statistical lessons from this study.**
- *Bins keyed by nominal selectivity* sent a 3% filter to the 0.1% bin; they were rekeyed by *estimated* selectivity.
- An unweighted linear cost fit mispredicted by up to 10×. Relative-error fits and empirical log-log tables were
  documented as Amendment 1, *before* evaluation.
- An adoption rule with a strict "≤" fails on timing noise when two policies run the *identical* plan. Future rules
  need a tolerance band for identical plans.

---

## Part XI: nearest-neighbour-supervised routing (19–20 November)

**Sources:** `research/lmi/supervised_routing/`: preregistration, design, training report, results, final report.

**Idea (the theory from §IX applied).** Train the router on the right target. Let $v_b(q)$ be the number of $q$'s true
$k$ neighbours in bucket $b$. Listwise cross-entropy against $t_b(q) = v_b(q)/k$ is a proper scoring rule, so its
population minimiser is
$$p^*(b \mid q) = \mathbb{E}[\,t_b(q) \mid q\,],$$
the **expected neighbour mass**. Ranking by it maximises expected coverage at fixed nprobe. Two consequences follow:
- **Cost-aware ranking:** maximising coverage under a candidate budget is a knapsack problem whose greedy order is
  $\mathbb{E}[v_b]/n_b$, which is the logits minus $\log n_b$.
- **A linear correction to centroid scores** ($W = C + \Delta$) has *zero* extra routing cost.

**Design.** Arms ranging from centroid IVF to full linear corrections, all over a fixed native IVF-8192 partition at 1M.
Router selection used validation only. Promotion to 10M required at least 10% fewer candidates at native matched recall.

**Result: negative.** The best router (A4occ) gave **−1.1%** candidates at native matched 0.95. A *post hoc* continuous
analysis suggested −10.3%, at the edge of the threshold, but post hoc. The stopping rule held, and no 10M job ran.

**Why the training-data budget mattered.** The full correction has $B \cdot d \approx 6.3$M parameters at
$B = 8192$, but only about 5,700 training queries were available, which is enough to fit biases, not full matrices.
The signal is real but small. Learned routing over a fixed partition on CLIP embeddings has little room to beat
geometry.

---

## Part XII: repository consolidation and upstream sync (20 November)

**State before:** 18 worktrees, 23 local and 18 GitHub branches, 3 open PRs on the v1.19 line, three pieces of work
that existed only as uncommitted files, and about 200 GB of build directories.

**What was done, in reversible order:**
1. **Rescue:** the uncommitted work was committed on `rescue/*` branches; large evidence (259 MB) was copied to
   `research-admin/archive/`.
2. **Tags:** 25 `archive/<branch>` tags and 5 `exp/<date>-<name>` tags were created and pushed. Every commit on every
   branch was verified reachable from a tag before anything was retired.
3. **`main`:** the merge of the static ablation, filtering and supervised routing (no conflicts) became GitHub's
   default branch.
4. **Upstream sync to v1.20.2**, by **merge** (not rebase), because experiment provenance files (`source-head.txt`, PBS manifests, reports) cite exact SHAs.
   Upstream had split `segments_searcher.rs` into a module and added `VectorIndexRead::filter_checks`; the port
   needed a semantic adaptation for LMI. The full `segment`, `collection` and `shard` suites passed
   (1,971 + 386 + 196 tests).

**Lessons.**
- **Use each Git mechanism for one purpose:** branches for active work, tags for frozen revisions, experiment folders
  for evidence, documents for methodology.
- **A tool environment in a temporary directory is a liability.** The PyTorch venv that every build used lived in a
  session scratch directory and vanished. It is now documented in `research/BUILD_ENVIRONMENT.md`.

---

## Part XIII: the Emma path, Sommerová-faithful DLI in native Qdrant (20–22 November)

**Why.** H-10M (Part VIII) left one diagnosis: the DLI lost to static LMI because of the indivisible Plain buffer
(120,191 points, priority 1.0). Emma Sommerová's design avoids that by construction. Her code and her
`bs_10_5k.yml` configuration give level *i* exactly aⁱ buckets and capacity b·aⁱ, so a bucket holds about b points
and scoring the whole buffer costs about one bucket. Our DLI had broken that invariant: 548 buckets on every level,
b = 250K, a = 2. Reading her source (`Emma_DLI.zip`) showed three facts the thesis text does not state:
1. A compaction into a non-empty level **never retrains**; the level's existing router routes the new points.
2. Her MDN normalisation multiplies by `arity**level_idx` with a 0-based index (P·aⁱ⁻¹, not P·aⁱ).
3. Her model is 128 hidden, 10 epochs, a sample of min(n, max(100K, 40·k)), and Faiss's default 25 k-means
   iterations.

**Theory: Bentley–Saxe amortisation.**
- A static structure is made dynamic by keeping geometrically growing static pieces.
- An insert triggers a rebuild of size 2ʲ only every 2ʲ inserts, so with arity a each point is rewritten
  O(log_a N) times (amortised).
- Reuse changes what a rewrite costs (no training), not how often it happens. Our 10M run measured exactly that:
  write amplification 14.4 with reuse, against a planner prediction of 14.4.

**Engineering (Phase 1, commits `7614f34f8`, `2cf5abbd5`):**
- `LmiConfig.reuse_router`: a router fingerprint (FNV-1a over layer shapes and f32 bits). A build that names a
  fingerprint takes that router from its source segments, skips sampling, k-means and MLP training, and
  **fails closed** if the router is absent.
- `LevelModelPolicy` with aⁱ buckets and a 40·B sample floor.
- Target-router reuse in DLI maintenance.
- `mdn` / `mdn_code` routing.
- Harness arms G0 (old design), E1 (her design) and E1R (her design without reuse).
- Every default reproduces the old behaviour, and serialised configs stay byte-identical.
- Tests: router reuse keeps assignments byte-for-byte and survives reopen; a configured collection with b = 40,
  a = 4 keeps the router 15/15 times with reuse and retrains 15/15 times without; full-budget search equals exact.

**Statistics.** Everything was preregistered before any job (`research/dli/emma_path/PREREGISTRATION.md`):
- H1, the primary: E1 needs ≥ 30% less work than G0 at test R@30 = 0.90;
- H2: Plain is ≤ 10% of E1's work;
- H3: E1 trains less than G0;
- H4: E1 against a matched static index, descriptive.

The CIs come from a paired query bootstrap, 10,000 resamples. Amendment 1 corrected "log-linear" to the linear
interpolation H-10M actually used, before any data existed.

**Stages.**
- **Preflight** (100K): the first attempt failed fast because G0 has no learned level below its 250K buffer; the
  second passed. The gold tool reproduced the official SISAP23 top-30 for every validation and test row.
- **Pilot** (300K, job 25813227): gate passed.
  - E1 needed 61% less work than G0, mostly because of G0's 50K buffer at that scale.
  - Router reuse cut training 16× (11 s vs 173 s) and ingestion 4.9×, at about 13% more work than retraining.
  - G0 showed 10/100 exact fallbacks. Not a defect: under `slot` routing with one learned level, the 50K buffer
    outranks weak buckets and alone exceeds the budget, so the plan holds no learned bucket.

**The 10M incident chain** (each failure produced no estimand data, and each fix was documented as an amendment
before any result existed):

| Job | Failure | Root cause | Fix and lesson |
|---|---|---|---|
| 25814270 | G0's first post-ingestion query hit the 60 s search timeout | Cold on-disk segments on a slow node (EPYC 7351, 16M major page faults), as in October | Explicit 1,800 s timeout; the new arm runs first. **Order expensive work so a failure costs least** |
| 25820728 | E1 publication 1100 exceeded the harness's 30 min publication wait | The first fresh level 4 (10,000 buckets). The pilot projection itself predicted 45 min for it; only the total had been checked | Configurable wait (4 h); the gate now compares the wait with the **longest** projected step. **Check the max, not only the sum** |
| 25823237 | The same build ran for 2 h and was killed | Native DLI builds had a hard-coded 1-CPU permit (`ResourceBudget::new(1, 1)`); single-threaded k-means at 10,000 centroids (31 MB, out of cache). The per-FLOP rate fitted on 100-bucket levels did not transfer | `QDRANT_DLI_BUILD_CPUS` (16). Results unchanged, proved by the existing bit-identical parallel k-means test. **A cost model fitted on small cases extrapolates badly when the working set leaves cache** |
| 25827532 | completed (4:24, 167 GB peak; 128 GB would have run out of memory) | — | — |

**Result (10M, job 25827532, `research/dli/emma_path/RESULTS_10M.md`):**
- G0 reproduced H-10M **exactly** at all 7 shared budgets, recall and work.
- **H1 supported:** 72.4% less work [67.5, 77.8] (82K vs 296K).
- **H2 supported:** Plain is 0.2%.
- **H3 not supported:** 1,543 s vs 1,522 s. One fresh 10,000-bucket build accounts for 1,337 s; the other 2,023
  builds took about 200 s in total.
- **H4:** E1 needs **2.4×** the work of a static LMI with the same 11,100 buckets.

**Diagnosis of the remaining penalty (exploratory, `MULTILEVEL_DIAGNOSIS.md`).** The oracle cost, the smallest
whole-bucket work that contains the true top-30, separates structure from selection.
- **E1's penalty is structural:** its oracle is 2.44× the static oracle, while its selection is as efficient as
  static's.
- **G0's penalty had been selection** (the buffer): its oracle was equal to static's.
- The structural cost comes from a nearly full co-resident level, L3: 4.4M points in 1,000 buckets of about 4,444
  points, against 912 in the static index. Sommerová's invariant makes a full level's buckets about b = 5K.
- An arithmetic simulation predicts that merging such a level into the deepest one (ρ = 0.25) reaches static
  granularity **with no extra write amplification** at 10M.
- The gain depends on the snapshot (none at 3M or 20M). So the fair estimand averages over the ingestion cycle.

**Phase 3 preregistration (draft, `PHASE3_PREREGISTRATION.md`):**
- **Part A** follows her scenarios:
  - distribution shift (10 k-means clusters inserted in nearest-chain order; IDS, OOD and drifting MQ queries);
  - deletes (three insert:delete ratios × random or oldest-first), with her Greedy underutilisation rebuild
    against No Rebuild.
- **The Qdrant-specific question:** soft-deleted postings stay in buckets and still **consume routing budget**,
  whereas her code hard-deletes.
- **Part B** tests the two answers to the multi-level penalty, on queries the diagnosis never touched:
  consolidation (E1C) and calibrated level-aware allocation (E1L).
- **Thresholds come from a power analysis on pilot data.**
  - The per-query SD of recall differences is 13–24 pp, so 256 queries resolve about ±3 pp.
  - Hence: 1,000 test queries; H5 at 2 pp; H6 at 1 pp; H7 as a TOST equivalence test at ±1 pp (±0.5 pp would need
    about 4,000 queries).
  - Each result has an explicit *inconclusive* outcome.
  - 1 pp of recall was translated into about 8% of work so the thresholds have a practical meaning.

**Lessons.**
- **Read the reference code, not only the thesis.** Two of the three facts that mattered (no retraining on non-empty
  levels, 0-based normalisation) are only in her source.
- **Oracle decomposition before intervention.** Without it, the remaining penalty would have been attributed to the
  routers, and the fix would have been a better router. The data say partitions.
- **A cost-model projection is only as good as its validity range.** Fitted on 100-bucket levels, it under-predicted
  a 10,000-bucket build several times over.
- **Snapshot dependence is a methodological trap for any hierarchical index.** One N can favour or punish a design.

### Phase 3: tooling, two preflights and a frozen preregistration (21–22 November)

**Tooling** (M1–M12, commits `7d6b6bea9` … `4c05d2360`, then `c42fde1ee`), each with a test:
- the Greedy underutilisation planner (`plan_rebuild`, her three target rules) and its native execution;
- the consolidating maintenance policy (E1C). Its 10.12M replay test reproduces the simulation's final levels exactly;
- dead-posting counters in routing results, request events and replay rows;
- a Python workload planner (`phase3_plan.py`) that fixes every insert and delete per batch and records the live-set
  SHA-256 and tie-exact gold. Its gold equals `prefix_gold.py` byte for byte;
- the `dli_phase3_workload` driver, which checks the collection's live set against that ledger after **every** batch;
- per-batch frontier replay, now a callable `run_frontier`;
- calibrated level-aware allocation (E1L): isotonic regression per level plus a fractional-knapsack selection, on the
  same scoring path as every policy;
- `analyze_phase3.py` with a known-answer test.

The collection DLI suite went from 46 to 51 tests.

**Preflight 1** (job 25842074, 100K, 3 batches). The pipeline worked, and it exposed two design flaws:
1. **B\* = 0.5% of N was degenerate.** The buffer alone exhausted it, so the per-query SD was 0 in every contrast,
   although the Shift arms differed at larger budgets. Sommerová's 50K at 10M was 10·b. The 0.5% rule only matched
   that ratio at her scale.
2. **Her Greedy rebuild is nearly inert in Qdrant.** It triggers on *live* occupancy. Qdrant deletes are soft, so a
   level can keep a healthy live count while about 75% of its selected postings are dead. A 1M simulation gave 1
   Greedy rebuild in Constant-R and 0 in Constant-O.

**Author decisions** (§9b of the preregistration):
- B\* = 10·b = 50K;
- a new vacuum arm E1V, which rewrites a level in place when its dead fraction exceeds 0.2 (Qdrant's own vacuum
  default);
- H6 = E1V vs E1 in Constant-R, H6b = Greedy in Medium-R, H7 = TOST in Medium-O;
- a precision preflight at 1M with a seed never used for primary data.

**Preflight 2** (job 25857840, 1M, seed 20261199). The 95% half-widths per snapshot with 1,000 queries were
1.58 / 0.23 / 0.24 / 0.06 pp for H5 / H6 / H6b / H7, all below their thresholds, so the query count stays at 1,000.
- Vacuum cut the dead-posting share at B\* from 0.31–0.37 to about 0.10.
- Greedy fired 1 time in Medium-O and 4 times in Medium-R, as simulated.

**The preregistration was frozen** at `6538a4483`. The primary jobs (8 scenarios) await submission.

**Statistics, as taught in this phase.**
- **Thresholds as smallest effects of interest.** On the pilot's E1 curve, 1 pp of R@30 ≈ 8% of work.
- **Power from pilot noise.** The per-query SD of paired differences was 13–24 pp at 300K, so 256 queries resolve only
  about ±3 pp. Hence 1,000 queries.
- **Equivalence by TOST** with a 90% CI. A margin of ±0.5 pp would have needed about 4,000 queries.
- An explicit **"inconclusive"** outcome.
- No family-wise correction for four distinct questions, with a Bonferroni sensitivity check.
- Unseen query rows (8000–8999) for the Part B hypotheses that the diagnosis suggested.

**Other tracks in this period.**
- **PostgreSQL** (separate repository `nico-occhino/postgresql-learned-indexes`, branch `feature/native-dli`; the
  whole track is told in Part XXI):
  - **What exists.** A native `lmi` access method and a temporal `dli` access method (relation format v6,
    extension 0.7), with posting recycling under Generic WAL.
  - **Results so far.**
    - A static 10M MetaCentrum study.
    - A single-level DLI at 10.12M (job 25794264).
    - A native temporal E1 ingestion at 10M (job 25840511). It produced the same Bentley–Saxe topology as Qdrant
      (220K / 4.4M / 5.5M in 100 / 1,000 / 10,000 buckets) and wrote 230 GB of WAL.
  - **Engineering audit of 22 November** (`docs/research/AUDIT_2026-11-22.md`):
    - CI never ran the native suite (fixed).
    - About 15.6 GiB, or 40% of the 10M index, is drained mutable-buffer pages that are never retired. It is a space
      leak, not corruption; the fix is scheduled.
    - The default planner never chooses the learned index, because `amcostestimate` is inherited.
    - The PostgreSQL router computes **exactly** the accepted Qdrant router's function (max |Δ| = 0 on 128 probes),
      but the earlier static cross-engine table paired a different Qdrant training.
    - Static 10M bootstrap CIs: at equal recall HNSW is about 16× faster (188 ms against 11.8 ms median).
  - **Next.** A preregistered 10M temporal *query-quality* job is prepared but not submitted. It asks whether the 2.4×
    multi-level penalty is algorithmic or Qdrant-specific. Its commits were not yet pushed when this was written.
- **Thesis:** the LaTeX repository has Chapter 1 drafted and Chapters 2–9 as skeletons. The submission target is
  10 March 2027.
- **Interview study guide** on testing, using this project's tests as examples (`TESTING_INTERVIEW_GUIDE.md`, outside
  the repositories).
- **First-principles explainer and audit** of both repositories (22 November, read-only):
  `<workspace>/Learning stuff/Progress_Ladder/PROJECT_EXPLAINER.md`. It ranks 14 audit findings and
  lists code–documentation disagreements.

---

## Part XIV: Phase 3 results, the DLI under deletes, drift and consolidation (23–25 November)

*Added 2026-12-03. Sources: `RESULTS_PHASE3_DELETES.md`, `RESULTS_PHASE3_SHIFT.md`, `RESULTS_PHASE3_PARTB.md` and
`SHIFT_MECHANISM.md` (branch `research/dli-emma-path-20261120`), and
`research/dli/emma_path/PHASE3_PRIMARY_JOB_AUDIT_2026-11-23.md`.*

**Setup.** The frozen Phase 3 preregistration (freeze `6538a4483`, run from `f370a0ef0`, with the same compiled
source). N = 1M SISAP23 rows, seed 20261121, 1 + 20 batches, test panel of 1,000 queries, B* = 50,000. The 1M
corpus is a prefix of the SISAP23 10M. One replicate; the CIs cover query sampling only.

### Deletes (H6, H6b, H7): soft deletes are the Qdrant-specific cost
Six scenarios (Heavy, Medium and Constant deletes, random (R) or oldest-first (O)). Arms E1, E1G (Sommerová's
Greedy rebuild) and E1V (vacuum above 20% dead postings). All six jobs (25859938–43) exited 0 and matched the
plan's live-set ledger in every batch.

| | Scenario | Contrast | Δ R@30 (pp) [95% CI] | Outcome |
|---|---|---|---|---|
| H6 | Constant-R | E1V − E1 | **+1.20** [1.15, 1.24] | supported |
| H6b | Medium-R | E1G − E1 | +0.11 [0.08, 0.15] | not supported (< 1 pp) |
| H7 | Medium-O | E1G − E1 | +0.04 [0.03, 0.04] | supported: equivalent within ±1 pp (TOST) |

- **Mechanism.** In Constant-R about 31% of the postings selected at B* are dead under E1; vacuuming cuts that to
  7%, for 41 extra publications (241 against 200).
- **Greedy rebuild is nearly inert in Qdrant:** it triggers on *live* occupancy, which soft deletes barely lower
  (the design flaw found in preflight 1, confirmed at 1M).
- **Oldest-first deletes** empty the deepest level first, so a rebuild has nothing to fix (H7, as Sommerová's
  temporal argument predicts).

### Shift (H5, H12): router reuse fails under drift
Job 25859944, 10 spherical-k-means clusters in nearest-chain order; panels MQ (drifting cluster), IDS
(in-distribution) and OOD (withheld cluster).

| Arm | MQ mean R@30 | Batch 9 | Last | IDS | OOD | Training s | Ingestion s |
|---|---|---|---|---|---|---|---|
| E1 (router reuse) | 0.805 | 0.618 | 0.810 | 0.881 | 0.784 | 185 | 243 |
| E1R (always retrain) | **0.919** | 0.883 | 0.967 | 0.954 | 0.869 | 716 | 784 |
| E1C (consolidation ρ = 0.25) | 0.838 | 0.617 | 0.916 | 0.900 | 0.824 | 167 | 233 |

- **H5 supported:** E1R − E1 = **+11.44 pp** [11.20, 11.68]; Sommerová's analogous contrast was 8.4 pp.
- **Mechanism (`SHIFT_MECHANISM.md`, corrected the same day).** A reused router packs the new clusters into a few
  oversized buckets (the largest level-2 bucket 10–16× the mean, against about 2× with retraining), so a fixed
  budget buys a few huge buckets.
- **H12 (descriptive) came out opposite to the expectation:** E1C − E1 = +3.32 pp [3.15, 3.49].
  - **First explanation, withdrawn:** "E1C retrains more often on a more recent sample". The ledgers show E1C reuses
    155 routers against E1's 159.
  - **The cause is granularity:** after batch 11, consolidation moves the newest clusters into the 1,000-bucket
    level instead of a 100-bucket one.
- **Independent audit** (`PHASE3_PRIMARY_JOB_AUDIT_2026-11-23.md`): every ledger matched the plan, and recall
  recomputed from 180,000 rows reproduces the means above.

### Part B (H9, H10): consolidation and calibrated allocation, insert-only
Job 25859945. The descriptive arm E1C50 could not finish in the 24 h walltime and was cancelled by the author after
E1C completed, so there is no in-job analysis; the analysis was run offline with the frozen `analyze_phase3.py`.

| | Ratio of W@0.90 to E1 [95% CI] | Preregistered bar | Outcome |
|---|---|---|---|
| H9: E1C (consolidation) | **0.841** [0.831, 0.852] | ≤ 0.80 | not supported (a real 16% gain, below the bar) |
| H10: E1L (calibrated allocation) | **0.929** [0.921, 0.936] | ≤ 0.90 | not supported (a real 7% gain) |
| E1CL (both, descriptive) | 0.799 [0.789, 0.810] | — | descriptive |

- **Snapshot dependence.** The per-batch E1C / E1 ratio ranges from 0.46 to 1.73; E1C is worse in 4 of 21 batches.
  A single-snapshot comparison could have reported anything from "halves the work" to "costs 73% more".
- **H5 on insert-only:** +0.54 pp. Router reuse is almost free on uniform data and costs 11.4 pp under drift, for
  the same 3.6–3.9× training. This is the case for retraining *only when drift is detected*.

---

## Part XV: from Phase 3 to DLI-best (23–26 November)

*Sources: `research/dli/policy_replay/`, `research/dli/allocation_tiebreak/`, `research/dli/dli_best/`,
`research/dli/static_qdrant_vs_dli/`.*

### Policy replay: `proportional` against `mdn_code` (frozen `3c0ae9b9a`; final 24 November)
The same Phase 3 snapshots replayed with population-proportional allocation. R = W(prop) / W(mdn).

| Workload / panel | R [95% CI] | Decision |
|---|---|---|
| Insert-only | 0.908 [0.900, 0.915] | proportional better |
| Constant-R | 0.784 [0.776, 0.792] | proportional better |
| Shift mq | 1.023 [1.015, 1.031] | equivalent (±5%) |
| Shift ids | 0.887 [0.874, 0.901] | proportional better |
| Shift ood | 0.693 [0.688, 0.700] | proportional better |

- **Frozen rule:** better or equivalent in all five and better in at least one → **`proportional`**.
- **Failure and rerun.** Shift ood job 25888671 failed at batch 18 on a harness race (`copy_dir` met a file that
  vanished during the frozen-copy step); per the stopping rule it was rerun unchanged (25908996) and passed.
- **Reproduction check (S5):** `mdn_code` rows reproduce the Phase 3 E1 rows at 99.85–100% of cells; the tiny
  per-cell differences point to node-dependent floating point in builds (inferred, not verified).

### The allocation tie-break (frozen `e8f168ed0`; final 25 November)
On DLI-best's topology (E1 + consolidation), calibrated against proportional: R = 1.0375 [1.027, 1.047],
**equivalent**, so the frozen rule keeps `proportional`. Calibrated allocation's earlier 7% gain was over `mdn_code`,
not over proportional; population allocation already captures it, without a calibration panel.

**DLI-best is therefore fixed** (`research/dli/emma_path/DLI_BEST_RULE.md`, branch `research/dli-emma-path-20261120`): E1 + vacuum (> 20% dead) +
consolidation ρ = 0.25 + proportional allocation, served natively (`proportional_native`).

### The DLI-best integration pilot (jobs 25942585–87; 26 November)
- **Passed:** ledger, native = offline control (0 work mismatches in all three workloads), mechanisms active.
- **Failed criterion 3 (known answer ≥ 0.995)** on insert-only and shift, for every policy including E1's own.
  - **The cause is the gold definition, not DLI-best:** the gold scored raw Float16 rows in Float64, while Qdrant
    stores each Cosine vector normalised and cast to f16, so a few points near rank 30 swap order.
  - **The author's decision (26 Nov):** record the pilot as not accepted on criterion 3, with the cause; fix the gold
    in the final benchmark. This produced **G1 gold** (stored representation, with tie sets), used from then on.
- **Descriptive:** DLI-best needed 9–39% less work than E1.

### Static Qdrant LMI against the DLI (pilots 1 and 2; 22–23 November)
Arms D (E1), S1 (Qdrant's static-LMI lifecycle, 1 segment, 1,000 buckets), S4 and SG (granularity-matched).
Validation panels only; not accepted.
- **Pilot 2:** W_D / W_S1 = 4.25 (W1), 2.88 (W2), 6.13 (W3), 7.91 (W4), but against the granularity-matched SG:
  2.31, 2.33, **0.79**, 0.96. In every workload the arm with finer buckets needed less work: **partition granularity
  explains the S-versus-D gap**; no clean lifecycle effect either way.
- **Known-answer failure on shift**, explained on 23 Nov: exact-duplicate ties at rank 30 (88–230 byte-identical
  rows at the cutoff) and f16 storage rounding. A tie-aware gate was proposed; it became G1.
- **Its role:** the study ended at the pilots. Its arms and lessons moved into the final benchmark (S-LMI is "arm S
  of the static-vs-DLI study"), and its result is the benchmark's stated prior: E1 needs 2.3–4.3× more work than the
  static lifecycle.
- A concurrent-service phase (`dli_service_workload`: open-loop readers, a paced writer, background maintenance)
  was built at the same time (`940bdf5a9`) and has not been used in a reported result.

---

## Part XVI: the final benchmark (26 November – 1 December)

*Sources: `research/dli/final_benchmark/PREREGISTRATION.md` (§1–§13, amendments A1–A7), `FREEZE.md`,
`RESULTS_SELECTION_W1.md`, `RESULTS_SELECTION_STAGE2.md`, `RESULTS_PRIMARY.md`.*

### Design (frozen 2026-11-26, `a3b37046d`)
- **Question.** In native Qdrant, under growth, deletes and drift, how does a learned dynamic index (DLI-best) compare
  with E1, HNSW, IVF and Qdrant's static-LMI lifecycle?
- **Workloads:** W1 insert-only, W2 constant size with 100% deletes, W3 shift (mq, ids, ood panels); W4 (10%
  deletes) and W5 (50%) added by A6. LAION 1M, 1 + 20 batches, primary seed 20261201 and replication seed 20261205.
- **The metric, W@0.90:** vectors scored to reach mean Recall@30 = 0.90 under **G1 gold**, at the first measured
  crossing; latency at that point. R(X, Y) = mean_t W_X / mean_t W_Y, from a batch-stratified paired query bootstrap
  (10,000 resamples, seed 20261204).
- **Families.** A: DLI-best against E1, supported if R ≤ 0.90 and the CI upper bound < 1. B: against each baseline,
  better / equivalent / worse at a 0.95 / 1.05 margin. A2: when an arm's cheapest grid point already reaches 0.90,
  its W is an upper bound, and a decision stands only if it cannot flip.
- **Gates per job:** ledger, completeness, monotone work, known answer at the exhaustive knob, timed rows = work rows,
  native = control (DLI-best), and an oracle check.
- **Tools:** `fb_plan.py` (plans and G1 gold), `oracle_check.py`, `analyze_final.py` (estimator), `pbs/fb.pbs`.

### Selection pilots (validation panels only)
- **Stage 1 (W1):** S-LMI and IVF at 250 / 1,000 / 3,162 / 10,000 buckets, HNSW m ∈ {16, 32}. Both static arms chose
  **10,000 buckets** (the largest candidate; the grid was not extended, A1.2), HNSW **m = 16** (A3).
  - **Failure:** the first DLI-best job (26011819) died with EBADF writing `batches.jsonl` after batch 16; rerun
    26027409 passed (A1.1).
  - **Amendment A3.3, the widening restart.** The 10,000-bucket static runs failed the monotone-work gate: when the
    probed buckets hold fewer than 30 points, Qdrant's `widen_until_filled` doubles nprobe and rescores from scratch,
    so work(n) can exceed work(2n). All 486 per-query drops were 1–29 vectors at nprobe 1–4. The gate now accepts
    such drops for S-LMI and IVF only. It admits a stronger baseline, so it cannot favour DLI-best.
- **Stage 2 (W2, W3):** every gate passed. HNSW is `upper_bound` in many uniform batches (ef cannot go below k = 30).

### Primary results (complete 2026-12-01; 40 arms, 39 pass every gate)
**Family A, DLI-best / E1:**

| Workload | Seed 20261201 | Seed 20261205 | Decision |
|---|---|---|---|
| W1 | 0.774 [0.766, 0.783] | 0.775 | supported (the second seed is a re-run of the same plan, not a replication; below) |
| W2 | 0.650 [0.643, 0.658] | 0.648 | supported, replicated |
| W3 mq | 0.933 | 0.835 | split |
| W3 ids | 0.890 | 0.733 | supported, replicated |
| W3 ood | 0.843 | 0.653 | supported, replicated |
| W4 / W5 | 0.796 / 0.826 | — | supported (one seed) |

**Family B, work ratio of DLI-best to each baseline (all "worse"):** S-LMI rebuilt per batch 4.0–17×, IVF 9–35×,
HNSW m = 16 27× on W1. Latency is worse in every comparison but one unreplicated cell.

**Findings, corrections and failures:**
- **W1's two seeds are one plan** (corrected 30 Nov): the insert-only stream ignores the seed, so W1's "replication"
  measures run-to-run variation only. W2 and W3 are true replications.
- **HNSW's unindexed tail** (found 1 Dec): HNSW's rising work under deletes (≈600 → 4,100–5,900) is entirely Qdrant
  leaving up to ~10,000 recent points in a plain segment below the indexing threshold. The graph's own work stays
  at ≈530–650. "A graph degrading under tombstones" was withdrawn; both readings are reported (system-level,
  preregistered; graph-only, descriptive: DLI-best ≈ 25–31× HNSW's graph work under deletes).
- **Maintenance and size** (descriptive): the DLI arms maintain themselves in 6–17 s per batch against 470–2,750 s
  for the rebuilt S-LMI and IVF (55–200×), and their estimated index overhead is 5–8 B per live point against
  HNSW's ≈140 B.
- **The failed arm:** W3 IVF seed 20261205 was killed at its 64 h walltime in the last batch's latency replay
  (A7.5: reported as a failed gate, its comparisons descriptive only).
- **What the primary shows:** DLI-best is a real, replicated improvement on Sommerová's E1 (7–35% less work), but a
  dynamic learned index is not competitive at matched recall with a rebuilt static LMI, IVF or HNSW. What it buys is
  cheap maintenance and a small index.

---

## Part XVII: the CLI arms (A8, 30 November – 1 December)

*Sources: `PREREGISTRATION.md` §A8, `RESULTS_A8_CLI.md`; CLI code on branch `research/cli-20261128`.*

- **What CLI is.** The learned index of the third FI MU thesis (Jakubík), spec v3 frozen at `2261ddded`: MLP routing,
  entropy and growth triggers, DEDRIFT, replay of ⌊0.02 · live⌋. **CLI-I** uses an 8× imbalance trigger instead of
  entropy; **C-CLI** (exploratory) routes by nearest centroid over the same buckets. All at b_max = 500.
- **Architecture (Stage B).** CLI is hosted in the LMI shell of a Qdrant appendable Float16 Cosine segment
  (`lib/segment/src/index/lmi_index/cli_host.rs`) and driven by `lib/segment/tests/cli_stage_b.rs`. Qdrant's
  collection, WAL and optimizer layers are not exercised; latency is not compared. The Stage A/B equivalence gate of
  the CLI pilot failed (attributed to training randomness, not shown to be zero) and is declared.
- **Runs:** 36 jobs (W3 split into one job per panel to stay under 24 h); all gates passed. 204 decisions.
- **Results:**
  - every CLI arm beats E1 and DLI-best in every cell (CLI / DLI-best 0.24–0.83, largest gain under drift);
  - every CLI arm needs more work than the rebuilt S-LMI (CLI 2.6–4.2×; C-CLI 1.04–2.1×) and IVF;
  - **C-CLI beats CLI in all 12 cells** (R 0.34–0.60): in Qdrant at b_max = 500, CLI's router is its main cost;
  - imbalance against entropy triggering is mixed.

---

## Part XVIII: the cross-dataset study (A9, 29 November – 2 December)

*Sources: `PREREGISTRATION.md` §A9 (A9.1–A9.8), `a9/A9_ENGINEERING.md`, `RESULTS_A9_CROSS_DATASET.md`.*

- **Datasets:** imagenet-align-640 (anchor), three drawn from the VIBE pool (arxiv, landmark, coco, all nomic-768,
  coco as OOD), DreaMS (domain), agnews-mxbai-1024 (Euclidean) and llama-128 (inner product). One seed.
- **Arms:** E1, DLI-best, HNSW m = 16, **S-LMI/4** (static LMI rebuilt every 4 batches, replacing per-batch S-LMI and
  IVF), and on the cosine datasets C-CLI and the standard CLI.
- **Engineering (`A9_ENGINEERING.md`):** dataset preparation and draws, per-dataset plans (`a9_plan.py`), Euclidean
  and inner-product DLI behind `LMI_RESEARCH_METRICS=1`, an f16-query sensitivity variant for llama (A9.6c).
- **Two-analyzer agreement (A9.6d–e).** The PostgreSQL-side analyzer (Codex) first disagreed on 76 rows, all from
  departures on its side; after alignment its rerun (job 26211610) agrees with ours on all 750 R and interval values
  (to 1e-9) and all 150 decisions. The rerun was not blind, which is stated.
- **Failures:** landmark W1 S-LMI/4 was killed by its 24 h walltime in batch 20 (A7.5, descriptive over batches
  1–19); agnews W1 E1 failed in its harness and was resubmitted once (A9.6a); the descriptive job 26214346 crashed
  loading inputs (the killed run has no `SHA256SUMS`) and its fix ran as 26214503.
- **Results:**
  - **A9-A, DLI-best / E1:** supported in 6 of 14 cells (arxiv W1/W2, landmark W2, DreaMS W2, agnews W1/W2); not on
    imagenet, coco or llama (llama not decidable under A2).
  - **A9-B:** against HNSW, worse wherever decided (R 1.14–44.3); against S-LMI/4, better on work in most cells
    (R 0.15–0.53) but worse on imagenet, and mixed on latency.
  - **A9-C:** C-CLI is cheaper than DLI-best and the standard CLI on every cosine dataset (20 of 20 cells); the
    standard CLI beats DLI-best in 9 of 10.
- **What is not claimed:** no pooled estimate and no generalisation beyond each dataset.
- **Independent review (Codex, 2 Dec):** the C-CLI wording was overbroad against S-LMI/4 and was fixed
  (`1c984f8dd`); a later audit recomputed the plain-tail shares (32 runs, 639 batches, no mismatch) and the rounded
  display values (all agree).

---

## Part XIX: comparison with the prior FI MU theses (29 November – 1 December)

*Source: `research/dli/final_benchmark/results/COMPARISON_WITH_PRIOR_THESES.md`.*

- **Method.** Sommerová and Plhák report recall at a fixed 50K budget; this thesis holds recall fixed (W@0.90) and
  compares work, with CIs and replication.
- **Agreements:** a rebuilt static LMI searches more efficiently than DLI; IVF beats DLI on search quality; HNSW is
  the fastest searcher on insert-only data; DLI is fragile under shift and OOD.
- **Partial agreement, corrected:** Sommerová's Faiss HNSW degrades under deletes; our Qdrant HNSW graph does not,
  and the system-level rise is Qdrant's unindexed tail (Part XVI). The engines delete differently.
- **New here:** DLI-best's replicated improvement on E1; matched-recall gaps of 4–35×; a delete-rate sweep; two
  native integrations (Qdrant and PostgreSQL, agreeing to ≤ 0.1 pp with shared routers and topology).

---

## Part XX: Task 4.3, filtering, memory and distribution (A10, 2–3 December)

*Sources: `PREREGISTRATION.md` §A10 (A10.0–A10.8), `A10_TASK43_DRAFT.md`, `a10/`, `a10/A10_3_ENGINEERING.md`,
`a10/PBS_MANIFEST.json`.*

### Decisions (author, 2 December)
- Results freeze moved from 20 December to **about 10 January 2027**; thesis deadline unchanged (10 March).
- A10.2 memory-budget evaluation jobs may request less than 96 GB (the cap is the variable).
- Distributed scale on a **real multi-node Qdrant cluster**, behind a feasibility gate due 14 December; otherwise the
  frozen local-shard fallback.
- A correlated filter family as exploratory.

### A10.1 filter selectivity: design and architecture
- **Filter:** payload r = splitmix64(point id) mod 10,000 (independent of the vector); selectivity s ∈ {1, 0.3, 0.1,
  0.03, 0.01, 0.003} as r < 10,000·s; every arm gets an integer payload index on r. **Correlated family:** rc = rank
  of the point's k-means cluster (k = 100, seed 20261211), s ∈ {0.1, 0.01}, W1 only.
- **Filtered gold:** G1 over the live points that match; k_eff = min(30, matches), padded with id 0.
- **Planner** `a10/a10_plan.py` (payload files, filtered sets, gold) and its known-answer tests.
- **The filtered DLI route** (`route_pinned_filtered_traced`, `dli_native_route.rs`): the budget picks buckets as
  unfiltered; per learned member, the exact plan (score every match) when the estimated matches fit the member's
  planned postings, else routed intersection (score only selected candidates that match); Plain members scan their
  matches; the budget doubles until min(30, live) hits are found, ending in exact filtered search.
- **S-LMI** uses Qdrant's static filtered path at a fixed nprobe; **HNSW** uses Qdrant's filterable HNSW.

### What the smoke run and a gate dry run found
- **Smoke 26219235** (100K, validation panel, batches 0–4, all arms): every check passed.
- **A10.7a (recorded before any test job):** the 100K smoke plan's W2 s = 0.003 set has as few as 19 live matches,
  fewer than 30, so **s = 0.003 is dropped under W2**, applied literally although the 1M plans have ≥ 267. Families
  become F-A 11, F-B 44.
- **A gate dry run on the smoke runs** (before any long job) found three things:
  1. a gate-script bug: timed rows carry no k_eff (fixed; it cannot fire at 1M, where every k_eff is 30);
  2. **a defect in the filtered DLI route:** each widening step re-scored the same exact matches, so a smaller
     starting budget cost more work (130 → 104 → 78 → 52 → 26 with 26 matches). Fixed in `d3ba978b2`: exact results
     are scored once per query, and the route stops when a step was exact everywhere;
  3. **S-LMI's work is non-monotone by design:** Qdrant's break-even rule switches from the routed plan (94–148
     vectors at nprobe ≤ 32) to the exact plan (64–75 at nprobe 64).
- **A10.8 (drafted and frozen by the author on 2 Dec, before any test row was read):** under a filter, a work drop is
  accepted when every query whose work falls either switched toward the exact plan or widened at the lower knob;
  W@0.90 and the decision rules are unchanged. It applies to every learned arm, including the S-LMI4 baseline.
  With it, all smoke runs and the re-smoke (26226878, the fixed route) pass with no unexplained drop.

### A10.1 jobs (13)
- HNSW (3) and S-LMI4 (4) from `bdf1ab3f3`; E1 and DLI-best (3 each) from `f7d4eb380` (the fixed route and A10.8
  gates).
- **As of 3 Dec:** 11 of 13 complete with every in-job gate passing (S-LMI4 passed even the pre-A10.8 monotone gate
  at 1M).
- **A sizing failure:** E1 W1 g2 (26235206) cannot finish in its 20 h on a slow zenon node, because the 1M filtered
  sets cost as much per batch as the unfiltered one, while the smoke run suggested cost proportional to
  selectivity. It was not extended (24 h rule) and was replaced by two jobs split by its measured per-set cost
  (26248905/06, `test_ind_0.3` = 49%), avoiding zenon. E1 W1 g1 is projected at 23–23.5 h against 24 h.

### A10.3 multi-node: architecture (2–3 Dec)
- **Server build:** `qdrant --features dli-research`.
- **Collection setting:** `CreateCollection.dli_experimental` (JSON text, validated, carried by Raft; every new shard
  activates the DLI).
- **Per-request budget:** `SearchParams.dli_budget`, through REST and the internal gRPC that forwards searches to
  remote shards; the policy stays a collection setting.
- **Work in the response:** `HwMetric::DliScored` → `usage.hardware.dli_scored`, summed by Qdrant over local and
  remote shards; it counts the learned route's scored vectors and, for the one tolerated fallback (no learned level
  yet), the exact search's.
- **Per-shard DLI telemetry** (publications, errors, learned queries, fallback reasons) for the driver.
- **Several DLI shards:** the one-shard restriction was relaxed to replication factor 1 (every shard has its own
  hierarchy).
- **Driver** `a10/a10_3_driver.py` (REST) and **in-process reference** `dli_a10_3_reference` (S local shards) follow
  the same protocol (one update per buffer-capacity chunk, settle every shard, live-set digest per batch).
- **Local tests (synthetic plan, pipeline checks):** the 2-shard reference is reproducible across processes (240 of
  240 rows equal); a local 2-node cluster, queried through one node, equals the reference on all 240 rows, work and
  recall alike.
- **Next:** the multi-node PBS job and the frozen 2-node gate on the 100K smoke plan.
- **A10.2 (memory budget)** is not started.

---

## Part XXI: the PostgreSQL integration (2 November – 8 December)

*Rewritten 8 December 2026 from the PostgreSQL repository (`nico-occhino/postgresql-learned-indexes`, research branch
`research/cli-postgresql-20261128`, about 500 commits since 2 November): `docs/research/README.md` (the document
index), `STATUS.md` (the dated status ledger), `EVIDENCE_INDEX.md`, `CROSS_ENGINE_SYNTHESIS.md`,
`architecture/ARCHITECTURE_MAP.md`, `native/dli/README.md`, `cli/CLI_PG_IMPLEMENTATION.md` and
`task43/TASK43_FEASIBILITY_MANIFEST.md`. That repository is the record; this part explains it. Paths below are
relative to its `docs/research/` unless they start with `native/`. The work was done by a second coding agent (the
"PostgreSQL agent", called Codex in earlier parts), under the same rules as the Qdrant side.*

### XXI.1 Why a second engine
The thesis assignment has three integration tasks: 4.1 integrate learned indexes into PostgreSQL, 4.2 into Qdrant,
and 4.3 compare them under filters, memory limits and distribution. A second engine matters scientifically too. A
result seen in one engine may be a property of that engine (its delete model, its storage, its planner) rather than of
the algorithm. Where the two engines agree on the same plans, the algorithm is the likely cause; where they differ, the
difference points at an engine mechanism.

### XXI.2 Theory: what an index is inside PostgreSQL
PostgreSQL separates the **table** (the *heap*, where row versions live) from each **index**, which is its own
relation of pages. An index type is an **access method (AM)**: a set of callbacks the server calls.
- **Build** (`ambuild`) reads the heap and writes the index pages; **insert** (`aminsert`) adds one entry per new row
  version.
- **Scan** callbacks return **heap TIDs** (block number, line pointer) in the requested order. The executor then
  fetches each row and checks it against the query's **MVCC snapshot**: the index may return a dead or uncommitted row;
  the heap decides visibility.
- **VACUUM** removes dead row versions from the heap and asks every index to drop their TIDs
  (`ambulkdelete`, `amvacuumcleanup`). Until then, dead entries stay in the index and cost scan work.
- **Durability:** every page change is written to the **WAL** first. Custom AMs usually use *Generic WAL*, which logs
  page images or deltas, so crash recovery replays them without AM-specific code.
- **The planner** decides whether to use an index at all, from the AM's cost estimate (`amcostestimate`).

The contrast with Qdrant (Part II, Part VIII) shapes everything below:

| Concern | Qdrant | PostgreSQL |
|---|---|---|
| Who owns the data | the segment (vectors, IDs); the index holds segment-local offsets | the heap; the index holds heap TIDs |
| Deletes | soft: an ID-tracker bit, postings stay until a rebuild or vacuum of the level | MVCC: dead row versions, removed by VACUUM through `ambulkdelete` |
| Durability | Qdrant's WAL plus segment flush | PostgreSQL's WAL (Generic WAL records for the learned AMs) |
| Publishing a rebuilt index | the optimizer swaps segments | a transaction: build privately, then swap (REINDEX or a selector page), commit or roll back |
| Choosing the index | the collection's configured index answers every search | the cost-based planner chooses per query |
| Filters | applied inside the search (filtered route) | applied after the index returns candidates (post-filter), unless the AM filters itself |
| HNSW | a plain segment of recent points stays unindexed below `indexing_threshold` | pgvector's HNSW inserts each row into the graph directly |

### XXI.3 Static LMI as an access method (2–21 November)
- **2 November:** benchmark foundations with stock pgvector (exact, IVFFlat, HNSW) on the same data.
- **19 November, the native `lmi` AM.** It is built as an *overlay* on a pinned pgvector 0.8.7 source tree
  (`native/lmi/fork/apply_overlay.py`): it reuses pgvector's IVFFlat page format and callbacks, and replaces the choice
  of lists with the learned router.
  - The trained router is stored **inside the index relation** (model pages written with Generic WAL), pinned by a
    SHA-256 and validated on load; corrupt model pages are rejected.
  - Tests cover halfvec storage, ranking stored vectors by SQL cosine (format 4), recovery of unpublished generations,
    heap TID reuse, and the accepted Qdrant router loaded on real CLIP vectors (SISAP23 300K, then 10M on SSD scratch).
- **Results (static, frozen).** The full 10.12M static run is complete with exact SQL ground truth and independent
  Float64 rescoring (`static/STATIC_EXPERIMENT_GAP_DECISION.md`). The PostgreSQL router computes **exactly** the
  accepted Qdrant router's function (max |Δ| = 0 on 128 probes), but the Qdrant query archive it was first paired with
  came from a different training, so the early static cross-engine table is not a paired comparison
  (`static/STATIC_CROSS_ENGINE_COMPARABILITY.md`). At equal recall HNSW was about 16× faster (11.8 ms against 188 ms
  median).

### XXI.4 The DLI as an access method (November)
- **DLI v0.1** (`native/dli/README.md`): a separate `dli` AM with **one frozen learned base level plus one persistent
  insertion buffer**, the buffer being a reserved last list. `SET dli.probes = P` scans P learned buckets and the whole
  buffer. Draining the buffer is a REINDEX inside a transaction that also pins the new model, so a failed validation
  rolls back. A deterministic suite covers update, delete, VACUUM, WAL replay, an interrupted insert, a
  repeatable-read scan during concurrent writes, two writers, crash during an unpublished REINDEX, model corruption and
  875 recycled heap TIDs.
- **The temporal format** (relation format v6, extension 0.7): the multi-level hierarchy of Sommerová's DLI inside one
  index relation, with a level directory, posting chains, a transactional selector that publishes a new generation,
  and recovery tests for committed and interrupted publications. Retired posting pages are recycled under Generic WAL
  (`architecture/DLI_POSTING_RECLAMATION.md`).
- **Runs at 10M.** A single-level DLI at 10.12M (job 25794264). A native temporal E1 ingestion at 10M (job 25840511)
  produced the **same Bentley–Saxe topology as Qdrant** (220K / 4.4M / 5.5M points in 100 / 1,000 / 10,000 buckets)
  and wrote 230 GB of WAL.
- **The 22 November engineering audit** (`architecture/AUDIT_2026-11-22.md`):
  - CI never ran the native suite (fixed).
  - **Page leak:** drained mutable-buffer pages are never reused: about 15.6 GiB, 40% of the 10M index (later counted
    as 2,039,405 unreachable pages). It wastes space; it does not corrupt answers. **(Corrected 17 December: the Task 4.3 build
    does contain the fix, but no run switched it on, and for DLI-best with deletes it was incomplete. See the page-reuse entry of 17
    December.)** As written on 8–9 December: the fix exists only on the unmerged
    engineering branches (`engineering/dli-best-20261127`, `engineering/dli-planner-20261124`), so every Task 4.3 run
    uses the leaking build. A re-measurement job (26399688) failed at start on 8 Dec (an unbound shell variable); the
    fixed re-measurement then passed at 10M (reported by the PostgreSQL side, 9 Dec): 0 unreachable pages, 1,002
    protected build pages, index 40.2 → 25.7 GB. Caveat: its peak memory was 93.4 of 96 GiB.
  - **Planner:** the DLI inherits IVFFlat's cost estimate, so the default planner never chooses it. Every experiment
    forces the named index plan and audits that it was used. A temporal cost estimator exists only on the planner branch.

### XXI.5 Cross-engine replication of the Phase 3 questions (R3, 23 November – 6 December)
The same plans, seeds and query panels as Qdrant's Phase 3 (Part XIV), run on PostgreSQL. Live-ID ledgers and query
payloads were matched before any pairing (`CROSS_ENGINE_SYNTHESIS.md`).

| Question | PostgreSQL | Qdrant | Reading |
|---|---|---|---|
| Q1 multi-level penalty at 10.12M (E1 / static work) | 2.35 [1.88, 3.19] | 2.40 [2.03, 2.79] | the penalty is algorithmic: it reproduces |
| Q2 retraining under drift (Shift MQ, at 50K) | +10.31 pp [10.05, 10.57] | +11.44 pp | both support retraining |
| Shift IDS / OOD (descriptive) | +7.36 / +7.15 pp | +7.28 / +8.54 pp | same direction |
| Q3 Insert-only | all 21 snapshots within ±2 pp of Qdrant; W@0.90 28,582 | 29,102 | equivalent |
| Q3 Constant-R, E1 (descriptive) | mean R@30 0.978854 | 0.979619 | −0.08 pp, CI excludes 0; not an equivalence verdict |
| Q4 snapshot parity, batch 11 | gap 22.50 → 0.21 pp under matched topology | — | differences come from publication timing |
| Q5 imbalance trigger | 39.4% of the retraining gain | 21.3% | the 50% criterion unmet in both |
| Q8 DLI-best / E1 (validation pilots) | 0.71–0.90 | 0.61–0.91 | same direction |

- **What the agreement means.** The multi-level penalty, the value of retraining under drift and DLI-best's gain over
  E1 are properties of the algorithm, not of Qdrant.
- **Where the engines differ, and why.** Qdrant's soft deletes and PostgreSQL's MVCC plus VACUUM give different
  physical posting histories, so Constant-R is descriptive only. pgvector's HNSW has no unindexed tail, so PostgreSQL
  has no measurement of the Qdrant "HNSW under deletes" effect (Part XVI); none is claimed.
- **Two engineering findings on the way:** a DLI-best Constant-R pilot stopped at the exhaustive-work gate (26074468)
  and a posting-identity (TID) audit preceded the post-fix pilot; the Constant-R runner gained one audited cleanup retry
  (approved 2 Dec).

### XXI.6 The CLI in PostgreSQL (from 28 November)
- **Design first:** the native CLI design was approved by the author on 28 November before any code
  (`cli/CLI_PG_DESIGN.md`, recorded in Qdrant's `research/dli/cli/CLI_SPEC_QDRANT_RESPONSE.md`).
- **Mutable posting chains** (`native/cli/fork/cli_postings.c`): each bucket is a chain of pages holding heap TIDs only.
  An append locks the chain's anchor, then the head, and writes one Generic WAL record; readers copy the TIDs under the
  lock and score them after releasing it. Old pages can be tombstoned but never grow, so a reader never sees a page
  change under it.
- **Results** (`cli/CLI_PG_REPLICATION_RESULTS.md`, preregistered): on the seed-20261201 plans C-CLI needs 0.39–0.61×
  CLI's work, and the imbalance trigger (CLI-I) lowers work on W3 ids and mq (0.728, 0.862). Across engines, CLI-I
  lowers work in Shift MQ and IDS in both; Constant-R differs (descriptive).
- **A stated limit:** C-CLI can publish different centroids when FAISS's CPU kernel dispatch changes between hosts
  (`cli/CLI_PG_CCLI_REPLAY_DIAGNOSIS.md`).

### XXI.7 The second analyzer for Qdrant's results
From A9 on, no Qdrant result was released before the PostgreSQL agent's independently written analyzer agreed (1e-9
relative on every value, identical decisions; A9.6d). Its record (`independent_checks/`, `a14_independent/`,
`a13_independent/`):
- **A9:** first disagreed on 76 rows, all from departures on its side; after alignment, all 750 values and 150
  decisions agree (not blind, stated).
- **A10.1, A10.2, A10.3, A11, A12:** agree. In A11 its first attempt took HNSW's exact-search audit row as a knob; it
  was corrected from a frozen clause, never from Qdrant's output (Part XXIII, Process).
- **A12 found the boundary that became C1:** a mean recall of exactly 0.90 was read as below it in floating point. Its
  census (5,779 groups) found exactly one such cell.
- **A14.1, A14.2, A14.4:** agree (A14.2 after the author fixed the latency percentile, A14.5). A14.3 waits for
  Qdrant's input list. The A13 analyzer was written from the protocol alone and its hash committed before any A13 row
  (`6ce7638`).
- **In the other direction,** Qdrant wrote the independent analyzer for PostgreSQL's Task 4.3
  (`research/dli/final_benchmark/pg_task43_independent/`, 7 tests), under the same rule.

### XXI.8 Task 4.3 in PostgreSQL: F-PG, M-PG, D-PG (5–8 December)
The protocol (`task43/PREREGISTRATION_TASK43_DRAFT.md`, frozen by the author on 7 Dec) mirrors Qdrant's A10 on the
shared 1M plans, with one engine-specific choice: PostgreSQL post-filters, so every arm gets a common candidate cap L
and an exact rerank; total work is confirmatory and index-only work descriptive. Latency is compared within PostgreSQL
only, never across engines.
- **Runtime.** A server built in WSL failed on the cluster in 2 s (GLIBC 2.43 missing, job 26327337). It was rebuilt
  inside the R3 container (26336124 interactive, 26336463 sealed) and passed a smoke job (26336500). **Lesson:** build
  binaries where they run.
- **A coverage gate stopped the first timing job** (26336570): pgvector HNSW in `strict_order` missed three exact
  neighbours on a correlated 1% filter. A diagnostic measured coverage failures of 20.1% (strict) against 2.3%
  (`relaxed_order`); the author chose relaxed order by a dated amendment before the rehearsal (40 jobs, 26347802–42).
- **F-PG (filtering).** Frozen on a window plan of 250 jobs (about 3,070 node-hours). Wave 1 (78 jobs,
  26378907–84) found two problems:
  - **walltime:** 22 windows were projected to reach their 24 h limit; they are recovered at the batch where they stop
    and resumed, never extended;
  - **a delete-cleanup gate:** 9 W2 windows stopped at the gate that checks deleted postings are gone. One extra
    VACUUM in the runner fixes it; the finished batches of each stopped window are admitted and the rest resumed on
    the fixed runner (the ninth, 26378980, was admitted to batch 8 and resumed as 26406184/85).
  - The remainder was re-planned from measured times: 363 jobs, about 4,230 node-hours, expected to finish 13–18 Dec
    (approved by the author on 8 Dec). The 64 continuation jobs (26399958–26400022) are queued.
- **M-PG (memory).** The fixed memory B changed definition twice (corrected 9 Dec):
  - at 100K (7 Dec): peak anonymous memory + the configured 256 MiB shared_buffers = 318,783,488 bytes;
  - at 1M, same definition (8 Dec): 401,018,880 bytes;
  - **final (8 Dec): peak anonymous + measured peak shared memory, both at 1M = 423,067,648 bytes** (the shared
    peak was 22 MB above shared_buffers).
  Qdrant's B is defined differently, so the two memory studies are not a cross-engine comparison. The six 1M builds
  (26375533–38) give each arm's snapshot and footprint F; all 18 capped evaluations (26399722–39) completed and passed
  their consistency gates. Qdrant's independent check runs from the published input list (9 Dec).
- **D-PG (distribution).** The 2-node gate passed (26348226). Of 25 main parts (26377786–810), 24 passed; 26377809
  exited after 18 s on node zenon12 with empty logs and was rerun as 26395824 with the zenon cluster excluded (cause not
  determined). The D-PG gate passed on 7 Dec; all 25 main parts are admissible, 26395824 under the stop-check
  note. Its analysis job is 26415851.
- **A13 (100M):** not run on PostgreSQL (author, 8 Dec). PostgreSQL's scale evidence is its 10.12M studies; its role in
  A13 is the independent analysis.
- **Outcome (9–11 Dec; Qdrant ran the independent analyzer, `pg_task43_independent/`, each output hash committed
  before opening PostgreSQL's):**
  - **M-PG released 9 Dec:** 859 values, 0 disagreements. Answers are unchanged under every cap; DLI-best's warm p50
    stays at 27.5 ms at f = ½ and reaches 50.7 ms at f = ¼ (1.85×), HNSW 14.2×, CLI 16.7×, C-CLI 7.6×.
  - **D-PG work released 9 Dec:** 618 values, 0 disagreements. DLI-best's total work grows 2.18× (S = 2) and 2.56×
    (S = 4), nearly the same as Qdrant A10.3 (2.19, 2.56). The latency cells were confounded: parts ran across
    clusters, and some coordinator–shard connections stalled for about 40 ms (Qdrant's diagnostic). A single-cluster
    rerun removed the stall (round trips 0.65–2.81 ms) but its exact work check failed by design: pgvector HNSW builds
    are random and DLI-best retraining is not bit-reproducible across nodes. The Qdrant side had specified that check
    wrongly. **Author, 11 Dec:** the preregistered fallback applies (latency from the original runs with the stall as
    a stated limitation); the rerun's latency is a descriptive sensitivity analysis.
  - **F-PG released 11 Dec:** 91 of 91 comparisons agreed (4,562 values): the 77 decisions of 10 Dec and the 9
    descriptive correlated rows the author added (index-only and latency). DLI-best is cheaper than E1 in all 11 cells
    (0.64–0.87); C-CLI is cheaper than DLI-best in all 11 (0.31–0.70).
  - **D-PG single-cluster rerun agreed 11 Dec (descriptive):** without the stall, DLI-best's latency grows only 1.17×
    (S = 2) and 1.21× (S = 4), against 3.68× and 4.16× in the stall-confounded originals; DLI-best is 5.6× (S = 2) and
    4.6× (S = 4) slower than HNSW. Work in the rerun is close to the agreed cells (2.175 and 2.542 against 2.183 and
    2.555) but not identical (random HNSW builds, retraining on other processors).
  - **Engineering (local, 11 Dec):** crash recovery 100/100, MVCC visibility 0 violations in 3,200 reads, WAL
    consistency pass on the sealed build. **A15-PG and A16-PG frozen by the author (11 Dec)** for 1M jobs.
  - **A16-PG complete 12 Dec (10/10 jobs, pass/fail):** for E1, DLI-best, CLI, C-CLI and HNSW, a streaming replica with
    `wal_consistency_checking = 'all'` replays batches 0–20 with **0 inconsistencies**, answers the 1,000 test queries
    exactly as the primary, and ends with identical index pages; point-in-time recovery to the LSN after batch 10
    restores 550,000 rows and the primary's answers. A logical dump keeps rows but not learned state: DLI indexes are
    rebuilt untrained, and a CLI index is not restored by `pg_restore` (it needs a trained model in the session).
  - **A15-PG at 1M (in progress 12 Dec):** E1 and DLI-best 80/80 trials passed with kills proven mid-statement at every
    kill point; a driver bug in the completion step was found, fixed and the jobs rerun as recorded reruns.
  - **A13 independent analyzer** written by the PostgreSQL side from the Qdrant protocol only, with tests and hashes
    committed before any A13 output exists (PostgreSQL `7927255`).
  - Cross-engine analysis: `FB/results/CROSS_ENGINE_TASK43.md` and the compendium §5.

### XXI.9 What the PostgreSQL track teaches
1. **Visibility belongs to the engine.** Returning heap TIDs and letting MVCC decide made the learned AMs correct under
   concurrent writes and aborted transactions without any visibility code of their own, the same lesson as Qdrant's
   segment-local offsets (Part I).
2. **"Integrated" includes the planner.** An index the planner never chooses is not used in production. Forcing the
   plan is valid for measurement, and the missing cost estimator is a stated limit.
3. **Space reclamation is part of correctness for a write-heavy index.** The page leak changes no answer, but at 10M
   it wastes 40% of the index.
4. **Delete models change physical histories.** The same logical workload produced different posting histories in the
   two engines; only questions that do not depend on them are compared confirmatorily.
5. **Cross-engine agreement is the strongest evidence the thesis has** that a finding is algorithmic.

### XXI.10 As reported at the time (3 and 6 December; kept as written)
- **Independent analyzer for A9** (A9.6d–e): agreement with the Qdrant analyzer on every value and decision after
  alignment.
- **R3 Shift, IDS and OOD panels** (`R3_SHIFT_IDS_OOD_RESULTS.md`, descriptive under the frozen protocol): E1R over
  E1 at the nominal 50K budget gains +7.36 pp [7.15, 7.56] (IDS) and +7.15 pp [6.95, 7.36] (OOD), and needs
  0.462× and 0.628× the work at matched recall. The full independent validator rerun on the eight archives is pending.
- **Constant-R runner amendment** (one audited cleanup retry, parity and correctness gates kept): approved by the
  author on 2 Dec; a pre-data correctness gate must pass before the three primary windows.
- **Task 4.3 draft** for PostgreSQL, aligned with the shared A10 plans (A10.7a applied).

**Update, 6 December** (from the PostgreSQL agent's reports and its `STATUS.md`):
- **R3 completed:** the eight Shift IDS/OOD validator replays match their archived reports; Constant-R ran its three
  windows (accepted 3 Dec) and is descriptive: mean R@30 0.9789 against Qdrant 0.9796 (−0.08 pp, CI excluding 0; a
  small difference, not an equivalence verdict) and 35,341 against 35,334 vectors scored.
- **Independent analyzer** for A10.1, A10.2, A10.3, A11, the A11–A8 recount, A12 and C1: every Qdrant result of those
  studies was released only after its agreement (corrections tied to frozen clauses and disclosed).
- **Task 4.3 in PostgreSQL** (standing authorisation from the author, 6 Dec; freezes stay with the author):
  - F-PG policy frozen before data: a common candidate cap L, payload filter, exact rerank; total work confirmatory,
    index-only work descriptive (PostgreSQL post-filters while Qdrant filters inside the search).
  - The runtime copied from WSL failed on the cluster (GLIBC 2.43, job 26327337); it was rebuilt from source inside
    the R3 container (26336124 interactive, 26336463 sealed) and passed the smoke job (26336500).
  - The timing job (26336570) stopped at the coverage gate: HNSW in `strict_order` missed three exact neighbours on a
    correlated 1% validation query. A strict/relaxed diagnostic runs (26336710); an amendment before the rehearsal
    will follow.
  - M-PG and D-PG engineering started (CLI and C-CLI included); the D-PG 2-node gate is due 20 Dec.

---

## Part XXII: A10.1 results, and the A11 and A10.3 jobs (3–4 December)

*Sources: `RESULTS_A10_FILTERING.md`, `derived/primary_A10_F.json`, `a10/PBS_MANIFEST.json`, `a10/HANDOFF.md` (now `research/HANDOFF.md`).*

### A10.1 analysis and agreement
- **Admission inside the analysis job** (26260691): all 14 run jobs re-gated with the frozen A10.8 rule and the
  filtered known answer; 14 of 14 pass.
- **The job exited 1 after writing every output:** its last line checksummed `admission.json` at the top level,
  but the admission step writes it under `gates/`. Fixed in the script, not rerun; the checksums are in the manifest.
- **Two-analyzer agreement (A9.6d):** Codex's independent analyzer produced the same 65 comparisons; every R and CI
  endpoint agrees to 3.7e-14 relative and all 55 confirmatory decisions are identical.
- **Results** (details in `RESULTS_A10_FILTERING.md`):
  - **F-A** 6 supported, 2 not supported, 3 not decidable (of 11). DLI-best beats E1 by 18–52% at s = 1, 0.3 and
    0.1 on both workloads; at s ≤ 0.03 both arms converge on the exact filtered plan (R 0.99–1.06).
  - **F-B** 12 better, 20 worse, 12 not decidable (of 44). HNSW is better wherever a decision is possible;
    DLI-best needs much less work than S-LMI/4 at s ≥ 0.3 and more at s = 0.03.
  - **The s = 1 control reproduces the primary:** F-A 0.775 (W1) and 0.638 (W2) against 0.774 and 0.650, and
    DLI-best's per-batch W within 0.1% of the primary's.
- **Finding (descriptive): HNSW's unindexed tail now appears on W1.** At s = 1, R(DLI-best, HNSW) on W1 is 4.07
  against the primary's 27.2. The segment topology shows plain segments of 5,000 or 10,000 points in 8 of W1's 20
  analysis batches (the primary's W1 had none), and HNSW's W minus the tail is 989–1,289 in every batch. Graph-only
  R at s = 1 is 14.8 (W1) and 7.5 (W2). Open: why the tail appears on W1 here, and why HNSW's graph-only work
  with the payload index is about 1.8× the primary's.

### A11 W2: two walltime failures, split and resubmitted
- DLI-best and HNSW completed and pass their gates.
- **CLI and C-CLI hit their 16 h walltime** (26258520, 26258521) at 12 and 11 of 21 batches: evaluation through
  `Collection::search` costs about 4,750 s (CLI) and 5,300 s (C-CLI) per batch, so a full run needs 28–31 h.
- **Resubmitted as three query-range parts per arm** (`QUERIES` = 0:334, 334:667, 667:1000; 18 h each; jobs
  26269957–63). Each part replays the full write and maintenance stream; the gate checks its range and the ledger.

### A10.3: placement relaxed
- The gate job (26249143) stayed queued for about two days with "No available resources on nodes": it asked for
  two whole nodes of one cluster (`place=scatter:excl:group=cluster`).
- The frozen gate needs only a 2-node job, and its checks (known answer, summed work counter) do not depend on the
  hardware. Cancelled and resubmitted with `place=scatter` (26270001, same staging).

### A10.2
- All 9 capped evaluations are complete: the cgroup limit equals the budget, and every job reproduces the build's
  timed replay on 3000 of 3000 queries. The descriptive summary is in progress.

---

## Part XXIII: A11 results, A10.3, A12, A13, C1 and A14 (4–6 December)

*In date order (rearranged in the 8 December audit; the 7 December entries moved to Part XXIV). Sources: `RESULTS_A11_LATENCY.md`, `RESULTS_A10_MEMORY.md`, `RESULTS_A12_SECONDARIES.md`, `C1_CENSUS_CHECK.md`, `PREREGISTRATION.md` §A10.3a, §A12,
§A13, A13.6a, C1; `a10/PBS_MANIFEST.json`, `a13/PBS_MANIFEST.json`; PostgreSQL repo `docs/research/`.*

### A10.2 memory budget (complete 4 December)
- The descriptive summary is `RESULTS_A10_MEMORY.md`, cross-checked by Codex (A10.4: all 9 rows match).
- With the index in memory, the warm p50 latency is 0.68 ms for HNSW, 2.55 ms for S-LMI4 and 5.85 ms for DLI-best.
- Below the footprint, DLI-best collapses to 731 ms (f = 0.5) and 1,120 ms (f = 0.25), with about one page fault
  per scored vector. HNSW rises to 8–10 ms. S-LMI4 rises to 42–57 ms: its buckets are read as contiguous runs.
- Answers never change under the cap (3,000 of 3,000 query-passes equal in every job).

### A11 production-path latency (runs 3–5 December, released 5 December)
- **Runs:** 22 jobs, every one complete with its gates passing (the last ended 2026-12-05 03:47 UTC). The two W2
  walltime failures were replaced by query-range parts; W1 was split from the start.
- **Analysis:** job 26295335 re-gated all 22 runs (22 of 22) and computed the 10 comparisons; every comparison
  attains all 20 batches.
- **Agreement:** Codex's independent analyzer agrees on all 66 values (2.1e-14 relative) and all 400 per-batch medians.
  Its first completed attempt disagreed. It had taken HNSW's exact-search audit row as a knob, and grid-point work
  as W@0.90. Codex fixed both from frozen clauses, not from our output, and recorded the attempt.
- **Results:**
  - *DLI-best's latency below is superseded (23 December, A17): 5.43 and 3.04 ms, and it is the fastest learned arm.*
  - HNSW is 12–46× faster than every learned arm (about 0.65 ms).
  - CLI scores 28% (W1) and 22% (W2) fewer vectors than DLI-best but is 15% and 63% slower.
  - C-CLI is the fastest learned arm (0.33–0.55× CLI; 0.38× DLI-best on W1, 0.90× on W2).
- **Finding (descriptive, open):** DLI-best's latency swings between batches (W1 10.6–41.8 ms; W2 alternating about
  6 and 11 ms), and A11's W1 batch 20 (32.8 ms) is far above A10.2's settled snapshot (5.85 ms). Its production latency
  depends on the collection's state at query time. The cause is not established.
- **Gap:** the registered Stage B equality share for CLI and C-CLI was not computed (the analysis job did not pass
  `--a8`).
- **Caveat:** five CPU models across arms and parts; the CIs cover query sampling only.

### A10.3 multi-node: the gate passes, the runs start on shared nodes
- **Gate (4 Dec):**
  - 26270001 failed. The node start script ran under `pbsdsh` with `set -u`, and the site's module scripts read
    `LOGNAME`, which `pbsdsh` does not set. Also, host names were being read from `pbsdsh`'s output, which never
    comes back to the caller. Both were fixed (`7ae1631aa`).
  - The rerun 26276908 passed: 24,192 of 24,192 rows equal to the in-process reference (work and recall), the known
    answer in both, and the summed work equal at the exhaustive budget.
- **Main runs:**
  - The 15 runs were submitted on 4 Dec as whole turin nodes (`place=scatter:excl`). They stayed queued for about
    19 h with none of the 52 turin nodes idle.
  - On 5 Dec the author dropped `excl` (A10.3a, recorded before any A10.3 data; work at W@0.90 is unaffected, latency
    ratios carry a co-location caveat). Each job now has its own server ports. The 15 runs were resubmitted
    (26295505–19).
  - Six started within an hour.
- **A failure that shared nodes exposed:** 26295510 failed at cluster start, before any query.
  - The script handed every node the head node's scratch path. turin nodes keep scratch at either `/scratch.ssd` or
    `/scratch/local.ssd`, so the sister node could not create its directory.
  - 26295511 hit the same pair of nodes and was cancelled.
  - Each node now finds its own scratch directory (`fe1c14a24`). The 9 multi-node runs that did not have the fix
    were resubmitted (26296291–99).
- **Walltime split (5 Dec):** the first three batches of the single-node DLI-best runs projected 23.6–28.9 h
  against the 20 h walltime. Evaluation time grows with the live set (about 8 s per 1,000 live points for 250
  queries), and one server evaluates the whole budget grid. The four runs were cancelled after about 2 h and split into
  eight 125-query parts (26296599–606), splitting rather than extending. The 2-node runs project 15–19 h and continue.
- **First runs complete; a cleanup fault (5 Dec):** HNSW at S = 1 and S = 2 (26295517, 26296298) logged all 21 batches
  and passed every gate, but exited 1 in the final persist step. The servers were stopped only by the exit trap, after
  persist, so the open binary left an NFS placeholder that blocked `rm` and the node logs grew after hashing. Data and
  gates are complete (checksums match except the node logs); only `COMPLETE.json` is missing, which no checker reads.
  The script now stops every server before hashing (`42999be7a`). The three runs still queued were resubmitted with it
  (26299594–96); the running ones keep the old script and will end the same way.
- **Lesson:** whole-node requests had hidden a host-layout assumption; any relaxation of placement needs the
  start script checked against heterogeneous nodes.

### A12 secondaries (computed 4 December, released 5 December)
- Frozen 4 Dec. Concurrent service runs are recorded as not run (the author's option ii, a deviation from §4). Peak
  RSS per primary job was never recorded and is reported as such.
- Job 26277124 computed 57 cells and 45 break-even rows; the C1 re-run (26281195) changed only the W1 HNSW cell and
  its break-even. Codex agreed on all of them (26296594, A12.4); released as `RESULTS_A12_SECONDARIES.md` after the
  author's review (5 Dec).
- **At the prior theses' 50K budget the arms look alike** on stationary data (Recall@30 0.96–1.00), which hides the
  4–12× work gaps to S-LMI and IVF at matched recall; under Shift the DLI arms reach only 0.75–0.89.
- **Amortized cost:** DLI-best is cheaper per query than the rebuilt S-LMI and IVF below about 2–34 queries per
  inserted point (W4 up to 207), than Qdrant's HNSW only below 0.03–0.10 (W1, W2; never on W3–W5), and than E1 at
  almost any rate.
- **Against the prior theses:** the "balance" argument holds against indexes rebuilt from scratch, not against
  Qdrant's bulk-built HNSW (1,900–4,500 IPS here, 50–75 in Sommerová's one-by-one Faiss HNSW).

### A13 scale (frozen 4 December; blocked on data)
- Frozen 4 Dec: 100M LAION, memory up to 384 GB for A13 only, IVF rebuilt every 5 batches.
- The download job 26277053 failed: the official 100M URL returns 404. The author asked the supervisors for the group's
  copy on MetaCentrum.
- **Engineering done:** the plan and gold built by streaming, resumable ingest, and window jobs of at most 24 h each.
- **The E-1 parity gate (A13.6a):** multi-threaded evaluation must give the same rows as single-threaded on one
  snapshot.
  - HNSW and IVF5 passed at once. DLI-best and E1 failed (exit 101).
  - The cause was the iteration order of a `HashMap` in the selection-frontier code. Replaced with an ordered
    `BTreeMap` (`328d9ef72`).
  - The reruns 26282698/99 passed, 19,000 rows each. A13.6a passes for all four arms.

### C1: the 0.90 comparison made exact (4–5 December)
- **Correction (4 Dec, author's option 1, after all results so far):** the float test of mean recall against 0.90
  became the exact integer rule S·10 ≥ 9·k·n. Every affected analysis was re-run (26281195) and diffed per key.
- **Census (Codex, 26281765, 5,779 groups, 0 errors):** exactly one cell has mean recall exactly 0.90 (W1, seed
  20261201, HNSW, batch 3, ef 30); its first crossing moves from ef 45 to ef 30.
- **Comparison (`C1_CENSUS_CHECK.md`, 5 Dec):** every change in the re-run is traced to that cell, to bootstrap
  resamples landing exactly on 0.90, or to rounding (≤ 1e-12). No decision changed.
- **Agreement (5 Dec):** Codex's job 26296594 agreed on A12 (57 cells, 45 break-even rows, max 3.3e-15) and A9
  (24 rows), but not on the primary W1 HNSW latency CIs (3.1e-4): its checker restarted the bootstrap stream at HNSW,
  while the frozen estimator carries one stream per seed. The corrected retry 26301624 agreed (2.55e-16). Only seven
  imagenet rows of the A9 results document printed values that moved (CI bounds, dropped resamples); they are updated.
  The primary W1 HNSW latency R is now 13.986 (was 14.032; not printed in the results document).
- **A11–A8 equality (5 Dec):** job 26296497 and Codex's recount 26301355 agree exactly. W1 CLI, W1 C-CLI and W2 C-CLI
  equal A8 on all 378,000 rows; W2 CLI on 118,071 (31.2%), cause not established (A8 ran on an older EPYC).
  Added to `RESULTS_A11_LATENCY.md` §2a.

### A10.3 distributed scale (released 6 December)
- All 19 runs complete with gates passed, every node an AMD EPYC 7543; analysis 26326666, agreed by Codex (26326767,
  552 checks, max 3.15e-14). `RESULTS_A10_DISTRIBUTED.md`.
- DLI-best's work at W@0.90 grows 2.2× (S = 2) and 2.6× (S = 4); its latency follows the work per shard: 9% slower at
  S = 2, 35% faster at S = 4 (the only "better" cell). HNSW stays 5.9–10× faster; its work grows with S because every
  shard keeps an unindexed plain tail that each query scans (upper bound, not decidable).
- The server path reproduces the in-process benchmark (DLI-best S = 1 work 16,830 against the primary's 16,829).
- With A10.1 (filtering) and A10.2 (memory), Task 4.3 is answered on Qdrant.

### A13.8 and A14: two amendments (6 December)
- **A13.8 (frozen 6 Dec):** the 100M sources are gone (official URL and S3 bucket 404; the organiser's server silent)
  and the group's copy sits in the `fi-lmi-data` project storage, which this account cannot read; no VIBE collection
  reaches 100M (the largest is about 20M vectors). Rule fixed before any A13 data: 100M if readable with md5 verified by
  13 Dec, else 10M on the LAION corpus already used (the primary's 1M is its first million rows).
- **A14 (frozen 6 Dec, author's request):** the CLI arms entered after the A10 arms were fixed, so CLI and C-CLI were
  added to A12 and to all three Task 4.3 questions, each in the original study's design and with its own family.
  - **Why CLI filtering needed new code:** Stage B/C implemented CLI's budgeted search for unfiltered queries only; a
    filtered request fell through to exact search. A filtered CLI route was built on the DLI filtered-route contract
    (filter-agnostic width from the budget, the static LMI break-even between the exact and routed plans, doubling
    until min(k, live) hits, work summed over steps) and tested against brute force.
  - **Why distributed CLI needed new code:** a CLI maintenance step could only be triggered from test code; a research
    endpoint (`POST /collections/{c}/research/cli_step`) now steps every shard a peer holds, so the driver keeps the
    harness's one-step-per-batch cadence. A local 2-shard server matched the in-process harness on 384/384 rows.
  - **Memory:** the CLI harness keeps the end-of-W1 snapshot; reopened CLI answers equal the build's (also at a low
    budget, where exact search would differ); both CLI process bases are below the frozen B.
  - **A14.1** (A12 for CLI) is computed and held for the independent check; A14.2–A14.4 jobs are running.
- **Lesson:** a protocol clause that "the arm falls back to exact" can hide a missing feature; the coverage table
  (which arm answered which question) belongs in the thesis's limits.

### A15 crash injection and the integration status (6 December)
- **Protocol first** (A15, written before any trial): SIGKILL after acknowledged writes, during DLI publication, and
  during a CLI maintenance step; restart on the same storage; criteria recovery, durability, correctness (G1 against
  exact search), liveness.
- **Result:** DLI-best 8/8 (kills during publication in every batch), CLI 32/32, C-CLI 32/32; restarts in 0.4–3.3 s.
- **Two driver errors found on the way, both reported:** maintenance on a 12K plan was too fast to be caught (a 20 ms
  watcher and a 60K plan fixed that), and a checker stricter than the protocol counted a G1 near-tie as a failure.
- **`research/INTEGRATION_STATUS.md`** replaces the November DLI status: what each engine's integration does, the
  evidence for each claim, and what is not supported (distributed lifecycle, quantization and other vector types,
  sustained concurrency, a typed public API).

### Process
- Codex's chat saturated and stalled on 4–5 Dec. The author restarted it with a context prompt. The C1 comparison was
  done on the Qdrant side, at the author's request, and is labelled as such.
- An independent analyzer may be corrected after a disagreement only by a clause of the frozen protocol, written
  down before the rerun, never by the reference output. A11 is the first case where this was needed and documented.

---

## Part XXIV: A14 runs, A13 at 100M, A16, recovery and the audit (7–9 December)

*Sources: `PREREGISTRATION.md` A13.9, A13.10, A14.6, A16; `a10/PBS_MANIFEST.json`, `a13/PBS_MANIFEST.json`, `a13/A13_ENGINEERING.md`, `results/RESULTS_A16_SNAPSHOTS_TRANSFER.md`.*

### A14 progress (7 December)
- **A14.3 gates passed:** for CLI and for C-CLI, a 2-node Qdrant cluster equals the in-process 2-shard reference on
  24,192 of 24,192 rows (work and recall). The first gate jobs had failed before measuring anything (the gate mode never
  created its reference scratch directory); fixed and rerun. 40 main runs submitted, sized from measured times.
- **A14.2:** all six capped evaluations ran under their exact limits on the A10.2 CPU model, each consistent on
  3,000/3,000 query-passes; values held for the independent check.
- **A14.4:** all 34 filtered runs passed their gates; the Family F-CLI analysis is running.

### A13 at 100M: data, branch and the CLI arms (7 December)
- **Data:** the supervisor opened the CODA group's dataset folder to this account. The SISAP 2024 100M file is there
  with its queries and official gold; a job verified the frozen md5 (and the group's sha256) in 15 minutes. The
  file holds 102,144,212 rows; A13 uses the first 100M, and the plan job now says so explicitly (without it, the
  10% + 20-batch split fails).
- **A13.9:** the 100M branch is recorded a week before the frozen date (the condition cannot change; no A13 row exists).
- **A13.10 (frozen):** CLI and C-CLI join A13 (Family CLI-100M); IVF/5 may run in jobs of up to 60 h so a rebuild is
  never split; S-LMI is not run.
- **Engineering:** the CLI harness gained resume across jobs and a parallel work pass with the parity gate; split and
  uninterrupted runs are identical on every row, and 8 threads evaluate 5–9× faster. A `pilot` mode evaluates the
  validation panel only, so the grids are fixed before any test row (A13.4).
- **Jobs:** prepare 26377668; CLI and C-CLI parity gates 26377826/28. Six pilots follow the prepare job.
- **Risk recorded before data:** the CLI harness inserts one point per update (reproducible offsets), about 45 h of
  writes per CLI arm at 100M; MLP-routed CLI must cope with about 200,000 buckets at b_max = 500.

### A16 snapshots and shard transfer (7 December)
- **Protocol first for the cluster runs** (A16). In-process tests written first found two real defects:
  - a DLI shard restored from a snapshot lost its trained hierarchy: the descriptor was neither in shard snapshots nor
    moved on restore, so the shard fell back to exact search and would have retrained;
  - a snapshot taken under writes left Qdrant's temporary proxy segment in DLI and CLI shards.
- **Fixed** (`b27b02a1c`): the snapshot archives the descriptor when no publication happened during the copy, and
  restore moves it and clears a stale one; DLI and CLI snapshots hold back segment updates while copying (writes queue
  in the WAL).
- **Result:** two nodes, `move_shard` with `snapshot` and `stream_records`, quiet and under writes: 8/8 pass. Snapshot
  transfers are identical to the source (every answer, score, work count); stream-records targets rebuild their own
  index. `RESULTS_A16_SNAPSHOTS_TRANSFER.md`.
- **A14.3 queue (same day):** the queued S = 2 and S = 4 runs could not start: they needed 2–4 turin nodes with 96 GB
  free at once, while the runs peak below 10 GB. On the author's decision they were lowered to 48 GB per node while
  queued (A10.3b deviation, recorded in the manifest); CPU model, CPUs per node and placement unchanged.
- **Lesson:** "tested at the segment level" (the CLI's state files were in its snapshot file list) is not "tested at
  the shard level": shard-level metadata outside the segments needs its own path through snapshot and restore.

### A14.3 on the cluster: an outage, hung runs and a resumed part (7–8 December)
*Sources: `PREREGISTRATION.md` A14.6, `a10/PBS_MANIFEST.json`, `a10/a14_3_recover.py`, `a10/pbs/a10_3_run.pbs`.*
- **What happened.** Of the 40 main runs (plus reruns), most completed. Three things went wrong:
  - **A DNS outage** (MetaCentrum, 2026-12-07 20:19 UTC): two runs died in the same second with "Temporary failure in
    name resolution" in the driver, one after 10 of 21 batches. The A10.3 driver could not resume then, so both were
    rerun in full (26379178/79). A third run had died before its script started (node fault) and was rerun as 26366195.
  - **Six S = 2 runs hung after measuring everything** (26364120, 22, 23, 36, 37, 39). They had logged all 21 batches
    and passed their in-job gates, then sat for 7–12 h in the persist phase, stuck in `pbsdsh` while stopping servers
    that had already stopped. All six had been running across the outage; every run that finished before it or started
    after it completed. The inferred cause is PBS's channel to the sister node.
  - **One run hit its walltime** in batch 17 (26364119, CLI, S = 2, queries 375:500).
- **Recovery instead of rerunning (author: "retrieve their results and document"), A14.6 written before the analysis:**
  - a run whose gates passed and whose data is complete is admitted although it never wrote its checksums: they are
    taken after the job (`a14_3_recover.py`) and `RECOVERY.json` says so;
  - 26364119 is admitted for batches 0–16. The first recovery attempt failed its gates on the half-written batch 17
    (work rows written, batch never logged); the gate now excludes an incomplete last batch explicitly
    (`incomplete_batch_excluded`), and the failed attempt is kept;
  - batches 17–20 come from a **resumed part** (26394660): the driver gained `--eval-from`, so the part replays batches
    0–16 (writes, maintenance and live-set checks, no evaluation) and evaluates 17–20. It runs on a side commit with the
    same source key, so it uses the **same server binary** as every other A14.3 run. A local check showed a run resumed
    at batch 2 gives the same rows as an uninterrupted one;
  - the analysis merges parts per batch range, as it already merged query ranges.
- **Engineering change:** every server stop in the persist phase is now bounded (`timeout 180`) and a host that does
  not answer is recorded instead of hanging the job.
- **State on 8 Dec:** a dry run of the input list admits every run except the CLI S = 2 cell, which waits for
  26394660 (queued behind the account's running-job limit). Every admitted node is an AMD EPYC 7543, as A14.3 requires
  for latency decisions against HNSW.

### A13 at 100M: prepare, parity, pilots and the analyzer (7–8 December)
- **Prepare (26377668) completed:** the flat Float16 corpus of the first 100M rows, the W1-100M plan
  (`plan.json` sha256 `f4b8d08c…`) and the G1 gold at batches {0, 5, 10, 15, 20} from one streaming pass. Its batch-20
  gold overlaps the official 100M gold at 0.974, as expected because the official gold covers all 102.1M rows
  (descriptive only).
- **CLI and C-CLI parity gates passed** (26377826/28, 18,000 rows each): with the earlier DLI-best, E1, HNSW and IVF5
  gates, A13.6a holds for all six arms.
- **Pilots submitted (8 Dec):** six jobs, one per arm (26394576, 26394578–81; IVF/5 26394582 with 60 h), at 16 CPUs,
  192 GB and 400 GB of SSD scratch (author's choice within A13's E-3 exception). Queued on 8 Dec behind the account's
  running-job limit.
- **The analyzer was written before any A13 row** (`a13/a13_analyze.py`, 5 tests on synthetic window parts): the pilot
  bracketing check that feeds the grid note, the per-window gates (ledger, reopen, completeness, monotone work, known
  answer, timed = work) and the frozen families. The tests caught one real problem: a loader reused from A11 required a
  latency field that A13's work rows may not carry. The PostgreSQL agent wrote its own A13 analyzer from the protocol
  alone and committed its hash first.

### A13 at 100M: the bucket-size problem and A13.11 (8–9 December)
*Sources: `a13/A13_CLI_FEASIBILITY_NOTE.md`, `PREREGISTRATION.md` A13.11, `a13/A13_ENGINEERING.md`, `a13/PBS_MANIFEST.json`.*
- **The question (author):** will 24 h windows be enough at 100M? For HNSW yes (its pilot ingested 32.5M points in
  about 1.2 h). For the CLI arms, no: every CLI insert scores every bucket, and at b_max = 500 the bucket count grows
  with the data. Measured on A11's 1M runs (EPYC 9554): C-CLI 1.0 → 5.6 ms per insert from 517 to 3,409 buckets.
- **What the earlier theses did at 100M** (checked in their texts): Sommerová recommends b = 10K above 10M (b = 5K cost
  14,035 s per batch against 1,316 s at 100M); Plhák ran 100M at arity 10, bucket 10K; Jakubík used bucket capacity
  10,240 at 10M and 100M; Procházka's LMI used 10,000 buckets (about √n). IVF's √n lists and HNSW m = 16 already
  matched them. A13 had simply inherited the 1M sizes.
- **Decision (author, A13.11):** b = 10,000 for E1 and DLI-best, b_max = 10,240 for CLI and C-CLI at 100M. The 1M
  results keep the 1M sizes, and each scale is shown with its own. The b = 5,000 pilots were deleted after 3 h 20 min
  with no batch logged; the held C-CLI pilot was deleted.
- **A race worth knowing:** a `qhold` placed while PBS was dispatching did not stop the CLI pilot (it started a minute
  later). The author let it run to batch 1 as a measurement: at 10M the MLP router left **86% of its 40,000 buckets
  empty** (5,461 kept), and inserts cost 0.35 ms each. So my CLI projection (bucket count growing as at 1M) was too
  pessimistic; it is corrected in the note. The MLP's collapse at scale is itself a finding.
  **Withdrawn 23 December:** the index held only 1,365,334 of the 10M points; no bucket was empty and nothing collapsed (A13 E-25).
- **Making CLI inserts faster without changing a result.** Three steps, each bit-identical by construction and tested:
  routing scores computed once per insert (the MLP ran twice), an exact multi-centroid kernel (eight sums side by
  side, each in the original order), and **placement in batches**: upserts are queued and routed together under one
  router, so each block of centroids or MLP rows is read once per batch instead of once per point. Searches, bucket
  counts and snapshots taken while upserts are queued see them where they will be placed. Local timing per insert:
  C-CLI 8.6 → 0.47 ms at 17,000 buckets (18×), CLI 0.47 → 0.09 ms (5×).
  - **Lesson from the first attempt:** parallelising one insert at a time gained only 6–10×: each insert read the
    whole router (about 1 GB for C-CLI at 340,000 buckets), so memory bandwidth, not arithmetic, was the limit.
  - **Lesson from the test:** the end-to-end test first "failed" between 1 and 4 threads; the cause was the thread
    count stored in the snapshot's parameters, not the routing. The test now compares with that field set equal.
- **Gates (9 Dec):** the A13.6a parity gate passed for all four arms at the new sizes. The **code-equality gate** (the
  new code at b_max = 500 must reproduce the old code's 1M rows, on the reference run's CPU model) passed for C-CLI:
  72,000 rows and 21 maintenance records equal. Its first comparison flagged only Qdrant's random segment UUIDs, which
  the tool now ignores (with a test that segment sizes must still match); the C-CLI pilot was held until it passed.

### A14.3 analysis (9 December)
- The resumed part 26394660 completed on EPYC 7543 with the same server binary; the input list was frozen (41 runs,
  sha256 `50a5fdfd…2d9b`).
- The analysis job's admission predated A14.6 and would have rejected the recovered runs: it now admits a run carrying
  `RECOVERY.json` on its post-hoc checksums and gates each part on its batch range. Analysis 26412201: 41/41 admitted,
  output hash `afce003c…22bd`, held unread for the PostgreSQL side's independent check.

### 9 December: pilots, two harness faults, the compendium
- **Pilots under A13.11.** E1 and DLI-best passed A13.6a at b = 10,000 (26409403/05); CLI and C-CLI passed it at
  b_max 10,240 (26411863/66). The **C-CLI code-equality gate passed** (26411865): the batched placement reproduced all
  72,000 rows and 21 maintenance records of the old-code run on the same CPU model. Its first comparison flagged only
  Qdrant's random segment UUIDs; the tool now ignores them (with a test that segment sizes still must match), and the
  C-CLI pilot was held until it passed. The pilots were allowed on any CPU vendor (author: grids do not depend on the
  CPU); the E1 pilot started on tyra14 (EPYC 7543).
- **IVF/5 pilot failed on a hidden wait limit** (26394582, 9 h 17 min): the harness gave a static rebuild at most 4 h,
  hard-coded. The first rebuild (10M points, 10,000 lists) took 3.1 h; the batch-5 rebuild of 32.5M did not fit.
  `DLI_P3_SETTLE_LIMIT_S` (default unchanged) now sets it; IVF/5 jobs use 50 h. Rerun 26413575.
- **The resume check found a pre-existing fault.** Redone locally because the CLI code changed, it showed that a
  reopened window replays WAL operations its segments already hold: the deleted count rose by the previous batch's
  deletes and the MLP CLI's drift signal shifted (5.4389 against 5.4445). The old code behaves identically; A13.10's
  check had compared rows only. A window now ends with one pass of Qdrant's own flush worker (flush and acknowledge the
  WAL, `5210df07c`); split runs then equal uninterrupted ones in rows, drift signal and deleted counts (CLI, C-CLI) and
  in rows and levels (DLI-best).
- **Window planner** (`a13/a13_windows.py`): windows from each pilot's measured times, chained with `afterok`.
- **A14.3 released.** The PostgreSQL side's independent check (26413368) agreed on all 16 rows (720 values, maximum
  difference 4.0e-14, identical decisions). Sharding multiplies the CLI arms' work (CLI 1.41× / 2.01×, C-CLI 1.52× /
  2.47× at S = 2 / 4, less than DLI-best's 2.19× / 2.56×), but unlike DLI-best both get faster with every node (CLI
  0.77× / 0.58×, C-CLI 0.82× / 0.80×); HNSW stays 3.6–7.2× faster (`RESULTS_A14_3_DISTRIBUTED_CLI.md`).
- **Merge policy** (author, after `UPSTREAM_MERGE_AUDIT_2026-12-09.md`): no rebase; merges into `main` and any upstream
  update wait until after the results freeze.
- **Results compendium** (`research/compendium/RESULTS_COMPENDIUM.html`, with CSVs and its build script): every result
  since September in one report, with Qdrant and PostgreSQL side by side and Bellitto's campaign. Building it meant
  checking the September–October numbers against the original phase reports: all matched except Phase F's latency
  (corrected in Part III).

### Documentation (7–8 December)
- **Reorganisation** (`b8814bfad`, 39 moves, nothing deleted): `research/README.md` is the index; results documents
  are in `research/dli/final_benchmark/results/`, frozen protocols and drafts in `protocol/`, cross-check requests in
  `crosschecks/`, design notes and history in `research/dli/design/` and `research/dli/history/`; the session handoff
  is `research/HANDOFF.md`. The PostgreSQL repository was reorganised the same way (112 moves).
- **Results skeletons before data:** `RESULTS_A14_3_DISTRIBUTED_CLI.md` and `RESULTS_A13_SCALE_100M.md` fix each
  document's shape before any number exists; every value is filled only after agreement.
- **The journal audit of 8 December** (§16).

### 10–11 December: A13 windows, two harness fixes and the PostgreSQL cross-checks
- **A13 one-thread finding (E-5):** MetaCentrum appends `ompthreads=1` to every job, so PBS exported `NCPUS=1` and
  every A13 job until 9 Dec ran single-threaded (0.85–1.9 of 16 cores). Fixed (`PBS_NCPUS`, `c580ae302`); every
  parity gate was rerun with real threads and is identical to its one-thread run (HNSW by its in-job definition).
- **One CPU model (E-6):** timed A13 jobs are pinned to `cluster=halmir` (AMD EPYC 7543, 1 TB), after windows landed
  on three CPU models.
- **Grids frozen:** A13.12 (E1, DLI-best, HNSW unchanged) and A13.13 (CLI, C-CLI unchanged: a CLI search scores whole
  buckets, so the first budget is already the arm's minimum work). IVF/5 waits for its pilot.
- **Windows:** E1 reached batch 10 and HNSW batch 12. DLI-best's window 2 failed with ENOMEM while 216 GB were free
  (E-8; likely an address-space or map-count limit) and was rerun at 768 GB with the limits now recorded per job.
  The CLI arms' single-thread timed pass timed all 18 budgets (about 9 h per evaluated batch); the author approved
  timing only the W@0.90 grid point (E-9).
- **Window planning** uses the previous measured window, not the pilot planner, whose line fit projects 0 h for
  spiky DLI ingest batches.
- **PostgreSQL Task 4.3** cross-checks: Part XXI.8 "Outcome".
- **Infrastructure:** MetaCentrum suspended interactive logins on 10 Dec (operations); jobs ran on.

### 11–12 December: halmir maintenance, E-8 resolved, windows advance
- **MetaCentrum maintenance:** a kernel upgrade drained most halmir nodes for about a day (20 of 31 still flagged on
  12 Dec), and Kerberos tickets expired twice; no job failed and every saved state stayed intact.
- **E-8 resolved:** DLI-best's window 2, rerun at a 768 GB request, completed batches 5–10 (peak 255 GB), passing
  batch 9 where the 384 GB window had failed with ENOMEM. The recorded limits rule out an address-space cap.
- **Windows:** E1, DLI-best and C-CLI reached batch 10; HNSW batch 12; CLI's first window, on the E-9 timing code,
  finished batches 0–4 in 6 h 42 m (its batch-0 evaluation 1.6 h instead of about 7 h). Queued windows were lowered
  from 768 to 512 GB (projected peaks 360–440 GB) so they fit more nodes; the IVF/5 pilot moved to turin (same CPU
  model, faster clock, times nothing).
- **PostgreSQL:** F-PG released; D-PG rerun agreed; A16-PG complete; A15-PG running (Part XXI.8).
- **Audit (12 Dec):** a separate read-only session audited both implementations and the evaluation. Its main points:
  the "every result was independently verified" wording must be limited to the later campaigns; the bootstrap
  measures conditional precision only; the PostgreSQL page leak and the D-PG latency confound are limitations; and
  several documents have drifted. These feed the "Thesis recap" for the supervisor.

### 12–13 December: PostgreSQL storage, the HNSW crash control, unvacuumed W2 controls, new scope
- **Storage (12 Dec, about 17:15 UTC).** Writes to budejovice1 failed with EDQUOT. Two A15-PG jobs had already
  finished every trial; only their final summary write failed, and the summaries were regenerated from the complete
  trial ledgers. A read-only `du` job measured 1.167 TiB in use. The quota table (13 Dec) shows what binds: budejovice1
  has **970,521 of 1,000,000 files** (hard 1,100,000) but only 1.24 of 3.22 TB (the 3.22 TB recorded on 4 Dec is the
  soft *block* quota). New PostgreSQL outputs go to brno2 (346,672 of 2,500,000 files), as A13's do (E-10).
- **A15-PG learned arms complete (13 Dec):** E1, DLI-best, CLI and C-CLI, 160/160 attempts passed, kills proven
  mid-statement at insert, delete, VACUUM and checkpoint. C-CLI's eight publication attempts never reached
  publication, so C-CLI has no demonstrated recovery from a crash during publication. A summary line that counted
  HNSW's not-applicable publication point as 8 trials was corrected; the ledger was right.
- **A15-PG HNSW control.** The first two jobs ran about 3.7 h per trial and were cut at 24 h (5 + 1 trials, kept as
  partial). Profiling (one trial at 1M, statements ≥ 1 s logged) showed the cause: the control controller never
  vacuumed, so the base had 18 batches of uncleaned deletes, and the first VACUUM after the crash cleaned them all at
  once. Dated notes (12–13 Dec): HNSW publication "not applicable"; the HNSW controller now runs VACUUM after every
  batch, base included, like the learned arms; insert, delete, VACUUM and checkpoint keep 8 trials each. With that,
  a trial takes about 17 minutes. Frozen rerun: 26494424 (checkpoint 8/8 proven) done, 26494423 running.
- **The same gap in F-PG (finding, 13 Dec).** On W2, F-PG's HNSW and IVFFlat controls (`BatchApply`) were never
  vacuumed (autovacuum off) while the learned arms were after every batch with deletes. W1 has no deletes, so W1,
  M-PG, D-PG and A16-PG are unaffected; the 20 released W2 control rows are (DLI-best/HNSW 10, "not decidable";
  DLI-best/IVFFlat 10, "better"). Released numbers stay; the author chose a descriptive sensitivity rerun with
  VACUUM after each control batch (33 windows, dated note before data), running. Whether Qdrant's HNSW rows are
  comparable depends on its optimiser settings (deleted-point vacuum) and on whether measurement waited for it.
- **PostgreSQL ownership and new scope (author, 13 Dec).** Codex took over the PostgreSQL work from the Claude
  session (handover in conversation); Claude continued when Codex reached its usage limit. New scope on PostgreSQL:
  the primary's W3 (mq, ids, ood), W4 and W5 on test panels; A9 on five cosine datasets (two more await a decision on
  native metrics); A12-PG (frozen, with a separately labelled harness-cost proxy); A14.3 with CLI and C-CLI; no A13.
  A9-PG validation passed 7/7. Of 71 authorised feasibility jobs, three representatives passed and 66 were dispatched
  (outputs on brno2); primary submissions are held for the author until the Qdrant side confirms second-analyzer
  capacity.

### 13–14 December: PostgreSQL primary campaign

- **13 December.** Freeze `84563d1` covered W3–W5, A14.3 and A9 on build 26336463.
  A9 includes five cosine datasets plus descriptive native HNSW runs for AG News and Llama.
  Dispatch began under a 100-node cap.
- **First 23 gates.** Eighteen passed. Three IVFFlat builds failed before queries because
  W3 needed 2,942 MB and W4 and W5 needed 4,993 MB each against a 2 GB limit. A14.3 CLI at S = 1
  and A9 AG News HNSW hit walltime.
- **14 December.** Amendment `fb7d604` raised IVFFlat build memory to 8 GB with a reset
  check before queries. Elapsed times justified shorter windows for A9 HNSW and A14.3 CLI
  and C-CLI. C-CLI passed feasibility. Grids, families and gates stayed fixed.
  With 100 windows outstanding, the author raised the cap to 106 nodes for six gates.
  All three IVFFlat replacements and both shorter gates passed. The A14.3 C-CLI primary
  gate was queued at 14:45 UTC.
- **Crash recovery.** All 160 learned-arm and 32 HNSW attempts passed recovery checks.
  None of eight C-CLI attempts reached publication. The independent recount
  agreed on all 24 applicable cells. Of 192 attempts, 172 proved interruption. The reviewer
  knew the pass totals before recounting the classes.
- **Memory and cleanup.** M-PG counted leaked and reusable pages in the cap, giving E1
  and DLI-best more room per used byte. F-PG W2 omitted batch VACUUM on both controls.
  The matched-cleanup sensitivity and A12-PG await independent agreement.

### 15 December: PostgreSQL IVFFlat admission change for independent analyzers

After seeing empty-reply failures, the author relaxed both the nonempty-result
and positive-work checks for the named W4/W5 IVFFlat attempt-2 windows only
(PostgreSQL amendment `1747905`, `docs/research/task43/primary/IVFFLAT_EMPTY_2026-12-15.md`).
Accept `ids=[]` only with matching measured evidence in `ivfflat/empty_replies.jsonl`,
paired NULL or paired empty raw arrays, one IVFFlat candidate-distance trace of zero,
zero executor and total work, zero hits and k_eff 30. Include the query and its time.
Check `empty_counts.json` by batch and probes, keeping warm-ups separate. Exclude
the original attempts. The full-probe oracle, grids, estimators and families stand.
Other empty or inconsistent replies still fail.

### 16 December: A9-PG released, the cross-dataset study in PostgreSQL

*Sources: PostgreSQL `docs/research/task43/A9_PG_RESULTS.md` (`32c1e68`) and `primary/A9_ANALYSIS_2026-12-16.md`; Qdrant
`RESULTS_A9_CROSS_DATASET.md`; `pg_task43_independent/README.md`.*

- **Agreement.** 375 runs, 120 comparisons. Both sides committed their output hash before opening the other's. 17,725
  numbers agree within 4.85e-15 relative, and all 120 decisions are identical.
- **Same plans as Qdrant's A9** (W1 and W2, seed 20261206, test panels). The five cosine datasets have every arm. AG News
  and Llama have only HNSW, because the PostgreSQL build has no learned index for their distances.
- **DLI-best against E1:** at least 10% less work in 5 of 10 cells (ArXiv W1 and W2, COCO W1, DreaMS W2, Landmark W2).
  Qdrant decided the same in 9 of these 10 cells. The exception is COCO W1: 0.880 [0.871, 0.890] here, supported; 0.942
  [0.933, 0.950] in Qdrant, not supported.
- **DLI-best against HNSW:** worse in all nine decided cells, with 9–45 times the work. ImageNet W1 is descriptive, because
  HNSW reaches 0.90 in only 14 of 20 batches.
- **DLI-best against S-LMI/4:** less work in 8 of 10 cells and more on ImageNet. Qdrant's ratios
  point the same way, though three of them are not decidable and one is descriptive. The gain comes
  from the delta that S-LMI/4 scans between rebuilds: counting index work only, S-LMI/4 does less in every cell.
- **CLI:** less work than DLI-best in 9 of 10 cells; ImageNet W1 is worse (1.475), where Qdrant was inconclusive (1.036).
  **C-CLI** (exploratory) needs less work than CLI and DLI-best in 10 of 10 cells in both engines.
- **The HNSW ratios differ between engines because HNSW differs, not DLI-best.** Mean work of DLI-best per cell is within
  about 12% across engines. HNSW scores 7–9 times more vectors in Qdrant than in PostgreSQL on ArXiv and COCO (5,670
  against 733 on ArXiv W1). The cause on both is Qdrant's unindexed tail (next entry).
- **One conclusion reverses:** C-CLI needs less work than HNSW on COCO W1 in Qdrant (0.587, partially unindexed) and 3.9 times
  more in PostgreSQL. The Qdrant cell must not be quoted as C-CLI beating HNSW.
- **Latency stays within each engine.** Against S-LMI/4, DLI-best is faster in 9 of 10 PostgreSQL cells. In Qdrant it is
  slower on ArXiv W1, DreaMS W1 and both ImageNet workloads.
- **Disclosure.** Empty S-LMI/4 replies count as recall 0, an author decision taken after the rows existed. They occur only
  at 1–4 probes and S-LMI/4 reaches 0.90 at 8 or more, so they enter no reported work or latency.
- **Also released, 15 December (descriptive, agreed):** F-PG matched cleanup, M-PG used footprint and A12-PG, listed above as
  awaiting agreement. W3–W5 and A14.3 on PostgreSQL are still running.

### 16 December: why Qdrant's HNSW did more work on ArXiv (descriptive, post hoc)

*Source: `RESULTS_A9_CROSS_DATASET.md` §5a; `derived/a9_hnsw_tail.json`.*

- **Cause: the unindexed tail of Part XVI, not the graph.** The newest rows, up to 10,000 on ArXiv, stay in a plain segment
  below `indexing_threshold`, and every query scans them all. W1 work alternates between about 650 and 10,650.
- **Without the tail the engines agree:** 670 against pgvector's 733 on ArXiv W1, 622 against 701 on W2. COCO and AG News
  behave the same. Landmark and DreaMS have no tail, and their HNSW work was already close.
- **The ratios follow.** DLI-best / HNSW on ArXiv W1 goes from 3.04 to 25.7 (PostgreSQL 24.0). C-CLI / HNSW on COCO W1 goes
  from 0.587 to 4.5 (PostgreSQL 3.9), which explains the reversal above.
- **Missed on 2 December:** the A9.6b check looked at S-LMI/4's rebuilds, so HNSW on ArXiv and AG News got no label. The
  preregistered decisions stand, for Qdrant as configured.

### 17 December: W3–W5-PG released, shift and heavy deletes in PostgreSQL

*Sources: PostgreSQL `docs/research/task43/W3_W5_PG_RESULTS.md` (`8ab1364`); Qdrant `RESULTS_PRIMARY.md` §2;
`pg_task43_independent/README.md`.*

- **Agreement.** 226 runs, 56 comparisons. Both hashes were committed before either side opened the other's output. 9,338 numbers agree
  within 2.8e-15 relative, with all 56 decisions and 21 replication rows.
- **DLI-best against E1 on W3:** less work in all six cells (R 0.675–0.933). The 10% claim replicates on `ids` only. Qdrant splits on
  `mq` in the same way, but there `ood` also replicates (0.843 and 0.653, against 0.930 and 0.675 here). W4 0.806 and W5 0.821
  (descriptive) are close to Qdrant's 0.796 and 0.826.
- **Against HNSW on W3:** worse in every cell, 36–83 times the work and 69–152 times the latency.
- **Against IVFFlat on W3:** more work on `ids` and `ood` on both seeds; the seeds disagree on `mq`.
- **Against S-LMI on W3:** better on both seeds, in work and latency, except work on `ood`. On W4 and W5 DLI-best does 3–4 times
  S-LMI's work at less than half its latency; the cause has not been examined.
- **Not a reversal of Qdrant.** In Qdrant, DLI-best needs 4–17 times the work of S-LMI, but that S-LMI is rebuilt at every batch. The
  PostgreSQL one is built once at batch 0 and then takes inserts. The two ratios answer different questions.
- **Disclosure.** Empty S-LMI and IVFFlat replies count as recall 0, at 1 probe only; they enter no reported ratio.

### 17 December: E1 and DLI-best accepted at 100M (A13.16)

*Source: `a13/A13_ENGINEERING.md` E-17 to E-19; `derived/a13_fullcheck_*.json`.*

- **Problem.** The known-answer gate used the last grid budget, 2,000,000, which is not exhaustive at 10M–100M. Both arms failed it.
- **Test.** Each saved batch-20 index was searched completely: every one of 1,000 queries scored all 100,000,000 points and found its 30
  neighbours. The window's rows at 2,000,000 were reproduced in every field but the time.
- **Deviation.** Batches 0, 5, 10 and 15 could not be tested, because their indexes were overwritten. They are accepted on the other
  checks and reported as such.
- No A13 work, latency or ratio has been computed yet.

### 17 December: A14.3-PG released, the CLI arms on several PostgreSQL servers

*Sources: PostgreSQL `docs/research/task43/A14_3_PG_RESULTS.md` (`7b3cba9`); Qdrant `RESULTS_A14_3_DISTRIBUTED_CLI.md`;
`pg_task43_independent/README.md`.*

- **Agreement.** 71 runs, 16 comparisons; 2,338 numbers and all 16 decisions agree. **One correction was needed on the Qdrant side:** its first output
  took server time at S = 1 where the frozen note says client time. Four latency ratios differed, no decision did. It was
  corrected after the comparison, and the first output is kept.
- **Sharding costs the same work in both engines.** CLI 1.37 and 2.02 times one server's work on 2 and 4 servers (Qdrant 1.41 and 2.02);
  C-CLI 1.57 and 2.53 (Qdrant 1.52 and 2.47). All eight scaling decisions match: more work, lower latency.
- **Latency, within PostgreSQL:** CLI falls to 0.58 on two servers and stays there on four (0.60); C-CLI falls to 0.64 and 0.55.
- **C-CLI does less work than CLI but is not faster here** (32.4 against 28.9 ms on one server, descriptive). On Qdrant's cluster it was
  faster (16.3 against 33.4 ms). Not examined.
- **Against HNSW: worse in all eight rows** (4.5–12 times the work, 4.6–7.5 times the latency). Qdrant could not decide the work rows,
  because its HNSW shards also scan an unindexed tail.

### 17 December: page reuse in PostgreSQL released

*Source: PostgreSQL `docs/research/task43/PAGE_REUSE_RESULTS.md` (`7b3cba9`).*

- **Question.** The Task 4.3 build can reuse the pages that publications leave behind, but no run switched this on. Must anything be rerun?
- **Answer: no.** On ArXiv (1M, W1 and W2, E1 and DLI-best) the index is 32–36% smaller on W1 and 11–15% on W2, with no unreachable page.
  Answers, recall, work and models are identical in 48,000 of 48,000 row pairs. Latency is within the fixed 0.95–1.05 in all four cells.
- **Read with care:** for DLI-best on W2 the two run orders give 0.943 and 1.015, far outside the pooled interval [0.977, 0.979], which resamples
  queries only.
- **Memory caps.** At f = ¼ the warm p50 is 174.6 ms for E1 (released 72.3) and 116.3 ms for DLI-best (released 50.7). F fell by about a
  quarter, so the same f gives a smaller cap. Within each series, f = ¼ against f = 1 is now 5.9 times for E1 and 4.3 for
  DLI-best (released 2.4 and 1.8). The released M-PG ratios were milder because F counted pages that no query reads.
- **Defect found.** With deletes, page reuse stopped DLI-best with an error after a vacuum publication. No page was reused wrongly. Fixed on the
  separate branch; released results are unaffected, since page reuse was off.

### 19 December: AG News and Llama released in PostgreSQL, a follow-up to A9-PG

*Sources: PostgreSQL `docs/research/task43/METRICS_PG_RESULTS.md` (`bce1e07`); Qdrant `RESULTS_A9_CROSS_DATASET.md`;
`pg_task43_independent/README.md`.*

- **Status of the evidence.** A new build added Euclidean and inner-product distance to E1, DLI-best and S-LMI/4. The protocol was frozen on
  16 December, after the A9 results were known, so this is a follow-up and not an original A9 confirmation.
- **Agreement.** 46 runs, 20 comparisons. Both hashes were committed before either side opened the other's output; 3,156 numbers and all 20
  decisions agree.
- **AG News, DLI-best against E1: supported on both workloads** (0.829 and 0.698; Qdrant 0.841 and 0.756).
- **AG News against HNSW: worse** (11–26 times the work, 13–32 times the latency). HNSW passes 0.90 at its smallest setting, so the true ratios
  may be larger.
- **AG News against S-LMI/4: better** in work (0.322, 0.250) and latency (0.092, 0.068). Work agrees with Qdrant; latency on W1 does not (Qdrant
  1.349, worse). Not examined.
- **Llama: no gain over E1** (1.002 and 1.000). Both score about 90% of the live rows at batch 20 of W1 and 69% on W2, close to a full scan.
- **Llama, HNSW never reaches 0.90:** at `ef_search` 1,000 mean recall falls from 0.55 to 0.38 on W1 and is 0.57–0.69 on W2. No ratio exists,
  and this is not a win for DLI-best. S-LMI/4 needs half of DLI-best's work on W1; the other three rows are not decidable.

### 23 December: A13 at 100M, two families released and the CLI family withdrawn

*Sources: `RESULTS_A13_SCALE_100M.md`; `a13/A13_ENGINEERING.md` E-24, E-25; `PREREGISTRATION.md` A13.17; PostgreSQL `docs/research/a13_independent/` (`570e644`).*

- **A-100M is not supported.** DLI-best scores 8% more vectors than E1 (R 1.081 [1.037, 1.131]); at 1M it scored 23% fewer. It is cheaper at 32.5M and dearer at 55M, 77.5M and 100M. Bucket sizes differ from
  1M (10,000 against 5,000), so size alone is not shown to be the cause.
- **B-100M.** Against HNSW DLI-best is worse in work (4.68) and latency (2.76). Against IVF/5 it is worse in work (2.30) and better in latency (0.910), with different chunk sizes. HNSW and IVF/5 run as
  up to 83 and 75 segments.
- **Agreement.** The second analyzer agreed on all 15 rows; one maintenance field was named imprecisely in the request.
- **What agreement did not catch.** On first reading, CLI's work was the same number at every batch while the collection tripled. The CLI index covered one Qdrant segment, 1,365,334 points; the rest was scanned in full and not
  counted. The error is in this project's CLI integration. Eight windows are lost for CLI and C-CLI. The CLI studies at up to 1M have full coverage in their records.
- **Lesson.** Read the values for plausibility before release: agreement between analyzers tests the computation, not the measurement.
- **Missed warning.** On 16 December it was noted that CLI reaches the known answer with less than a full search. That was the symptom.

### 23 December: DLI-best's production latency corrected (A11, A14.1)

*Sources: `RESULTS_A11_LATENCY.md`, `RESULTS_A14_1_A12_CLI.md`, `protocol/DLI_TOPK_RERUN_2026-12-22.md`, `PREREGISTRATION.md` A17.*

- **Error.** A11 and A10.3 timed DLI-best with `materialize_topk` off, so each query built a full hit for every scored vector. The PostgreSQL session found it in an audit on 22 December.
- **Correction.** Four A11 parts rerun. Work and recall are identical in all 756,000 rows. Mean latency falls from 26.21 to 5.43 ms (W1) and from 8.75 to 3.04 ms (W2).
- **A conclusion is reversed.** DLI-best, not C-CLI, is the fastest learned arm: C-CLI takes 1.84 and 2.59 times its time. C-CLI is never cheaper than DLI-best at any query load. HNSW is still faster than all of them.
- **Agreement:** 593 checks, at most 2.1e-14 relative. A10.3 and the reference row of A14.3 are still being rerun.

---

## 14. Cross-cutting lessons

### Scientific method
1. **Controls before claims.**
   - The centroid/affine control (Phase F) and the oracle bound (F.4, G) turned "the MLP is worse" into "the
     MLP is worse *because* of X".
   - Every later study kept a control that needs no learning.
2. **Separate selection from evaluation.**
   - Validation-locked operating points (F.3, Tier 1 Amendment 01, filtering, supervised routing) prevent choosing
     the configuration that happens to look best on test.
3. **Preregister, then amend in writing.**
   - Preregistrations with dated amendments (Tier 1–3, H-10M, filtering, supervised routing) made it possible to
     report negative results without doubt about post-hoc tuning.
   - Stopping rules were honoured (no 10M supervised job).
4. **Compare at matched *actual* work, not nominal knobs.**
   - Nominal budgets misled the DLI allocation study.
   - nprobe is not candidates when buckets are uneven.
5. **Paired query bootstrap intervals** are the default uncertainty. They cover query sampling only. Seed and
   construction variance remained unmeasured in most studies (single replicates), and this is a stated limitation.
6. **Mean recall is not per-query recall:** report tails (share below target, 5th percentile).
7. **Know which contract a number measures:**
   - official gold against stored-Float16 exactness;
   - learned against fallback results;
   - in-process against REST latency;
   - debug against release.

8. **Check the gold before the system** (added 3 Dec). Known-answer failures in the DLI-best pilot and the static-vs-DLI
   pilot 2 were the gold's fault (raw Float16 in Float64 against Qdrant's normalised f16, and exact-duplicate ties),
   not the index's. G1 gold (stored representation, tie sets) fixed it for every later study.
9. **Look for the mechanism before believing a trend** (added 3 Dec). HNSW's "degradation under deletes" was
   Qdrant's unindexed tail; consolidation's shift gain was granularity, not fresher routers. Both first
   explanations were withdrawn in writing.
10. **A gate amendment must not favour the tested method** (added 3 Dec). A3.3 (widening restarts) and A10.8
    (filtered plan transitions) both admit baseline behaviour and are applied to every arm.

### Systems engineering
1. **Separate the gates.** PBS "completed", process exit 0, artifact published and scientifically accepted are four
   different things.
2. **Visibility is not durability.** A search seeing a point does not mean it is flushed (the 1,679 missing points).
3. **Dry-run the gates on smoke data before long jobs** (added 3 Dec). In A10 this caught a gate bug, a route defect
   and a design-level non-monotonicity before any 1M job of the affected arms.
4. **Smoke timings do not scale linearly to full size** (added 3 Dec). At 1M the filtered sets cost about as much per
   batch as the unfiltered one, and zenon nodes run about 2× slower; one A10 job could not finish and was split.
5. **Make research behaviour visible in the product's own channels** (added 3 Dec). A10.3 reports work through
   Qdrant's hardware-usage accumulator, which already crosses shards and nodes, instead of a side channel.
6. **Fail closed.** No silent fills, no relaxed gates, no wait loops that cannot fail, no indefinite optimizer retries.
7. **Evidence is read-only.** Diagnose on verified copies (byte-for-byte inventories), never on the original.
8. **Provenance.** Hash inputs, scripts, binaries and outputs; record the source SHA the job *actually ran*.
9. **Low CPU does not mean stalled.** Distinguish wall time from CPU time; inspect I/O and page faults.
10. **Storage locality dominates at scale.** Cold NFS (§VI) and Cold DLI members (§VIII) dwarfed algorithmic differences.
11. **Floating-point non-associativity is real:** different reduction orders flip near-ties, and Float16 storage
   creates exact ties.
12. **Hidden resource caps.** A hard-coded 1-CPU permit made every DLI build single-threaded for weeks without
   failing anything; it surfaced only when one build became large. Read the permits, not just the job request.
13. **Validate a projection's maximum step, not only its total** (the 45-minute publication against a 30-minute wait).
14. **A small-scale preflight can be degenerate at the primary operating point.** At 100K the buffer filled the primary
    budget, and the delete arms were identical indexes. Measure precision at the primary scale and budget, with a seed
    never used for primary data.
15. **Port a design rule only together with its assumptions.** Sommerová's live-count rebuild assumes hard deletes.
    Under Qdrant's soft deletes the relevant signal is the dead fraction.
16. **Recover before rerunning, under a rule written first** (added 8 Dec). Seven A14.3 runs with complete data were admitted by a dated note (A14.6) written before the analysis, instead of being rerun: the rule, not the result, decides admission.
17. **Bound every remote call in a cleanup path** (added 8 Dec). A `pbsdsh` stop with no timeout hung six finished jobs for up to 12 h after an outage; cleanup must not be able to hold a job forever.
18. **A resumable driver is cheaper than a longer walltime** (added 8 Dec). With `--eval-from` (Qdrant) and window recovery (PostgreSQL F-PG), a cut job costs only its unfinished batches.

### Process
0. **Compare every field a check records, not only the headline rows** (added 9 Dec). The A13.10 resume check passed on
   rows while a drift signal and a deleted count differed; the A16 and C1 checks found defects the same way.
1. **Coding agents** (Codex, then Claude Code) did most implementation and documentation. That needed explicit rules:
   - no push without asking;
   - verify state before acting;
   - an independent audit of agent-written code (continuation 41 found 12 issues);
   - reports that label evidence status.
2. **Handoffs must state verifiable state** (SHA, job IDs, paths), because sessions end mid-task.
3. **Branch sprawl** came from using branches as experiment snapshots. One maintained line plus tags fixed it.

---

## 15. Register of negative results and dead ends

| Date | What was tried | Result | Why it matters |
|---|---|---|---|
| 26 Sep | MLP router (Phase F baseline) | +42% candidates against centroid | Undertraining diagnosed (F.2) |
| 30 Sep | Retrieval-target MLP at 100K (F.4) | Recall +0.025, but more candidates | Idea revisited in §XI |
| 3 Oct | tch acceleration at $B = 10{,}000$ | Tie fallback on every row; no speedup | Kept opt-in only |
| 6 Oct | Three-way Plain/HNSW/LMI planner | Not local: one index per field | Planner deferred |
| 3 Nov | Static LMI against HNSW at 10M | 27× slower at recall 0.95 | Main static result |
| 16 Nov | DLI against static at 300K | −3.4 pp recall, +58% p50 | First DLI cost signal |
| 16 Nov | "Post-update recall 0.997" | It was the exact fallback; learned recall was 0.784 | Count result provenance |
| 17 Nov | T = 2 temperature routing | Helps only at very low work | Not promoted |
| 17 Nov | 128-bucket models for scaling | Rejected for high recall | Better assignment ≠ better retrieval |
| 18 Nov | H-10M: DLI against static | Static needs 45% less work | Buffer and slot priority are the cause |
| 18–19 Nov | MLP against centroid on a fixed partition | Never better; IVF 0.55× candidates | Static LMI router question closed |
| 19 Nov | Cost-model filter probing | Recall 0.66 at $s = 0.01$ | Cost-only planning is unsafe |
| 19 Nov | Filter-probing adoption | Criterion not met | B0 stays default |
| 20 Nov | Neighbour-supervised routing | −1.1% candidates; gate failed | Stopped per rule |
| 21 Nov | E1 trains less than G0 at 10M (H3) | Not supported: 1,543 s vs 1,522 s; one 10,000-bucket build = 1,337 s | Snapshot-dependent; reuse saves training except where a fresh level is born |
| 22 Nov | Her invariant closes the gap to static LMI | No: E1 needs 2.4× the matched static work; the penalty is structural (coarse buckets of a full co-resident level) | Motivates consolidation (Phase 3 Part B) |
| 21 Nov | ±0.5 pp equivalence margin for Phase 3 | Infeasible at the observed per-query noise (≈ 4,000 queries needed) | Margin widened to ±1 pp with TOST |
| 22 Nov | Phase 3 primary budget B* = 0.5% of N | Buffer-dominated: identical arms at B* in preflight 25842074 | B* = 10·b |
| 22 Nov | Sommerová's Greedy rebuild as the Qdrant delete fix | Nearly inert (live-count trigger vs soft deletes) | Vacuum arm E1V added |
| 23 Nov | Greedy rebuild under Medium-R deletes (H6b) | +0.11 pp, not supported | Vacuum (H6, +1.20 pp) is the delete fix |
| 23 Nov | Router reuse under drift (H5) | E1 loses 11.4 pp to always-retrain | Reuse is only free on uniform data |
| 23 Nov | "Consolidation helps shift because it retrains more" | Withdrawn: it reuses more; the cause is granularity | Mechanism checked against ledgers |
| 24 Nov | Consolidation ≥ 20% less work (H9) | 15.9% (0.841 [0.831, 0.852]), not supported | Kept in DLI-best as a real gain |
| 24 Nov | Calibrated allocation ≥ 10% (H10) | 7.1%, not supported; equivalent to proportional on DLI-best | Proportional chosen, no calibration panel |
| 26 Nov | DLI-best pilot known answer ≥ 0.995 | Failed for every policy: gold definition | G1 gold |
| 1 Dec | DLI-best against static and graph baselines at matched recall | 4–35× the work of S-LMI, IVF; ≈27× HNSW (W1) | Dynamic learned indexes not competitive at matched recall |
| 1 Dec | "HNSW degrades under deletes" | Withdrawn: Qdrant's unindexed tail | Report system-level and graph-only |
| 2 Dec | DLI-best ≥ 10% cheaper than E1 on other datasets (A9-A) | Supported in 6 of 14 cells | No generalisation claimed |
| 2 Dec | Filtered DLI route as first written | Re-scored exact matches every widening step | Fixed before the 1M jobs |
| 3 Dec | A10 job sizing from the 100K smoke run | E1 W1 g2 could not finish in 20 h | Split by measured per-set cost |
| Sep–Oct | L2P prototype routing; statistical router | Discussed, not implemented | A statistical router stays the natural control for any future router |
| 6 Dec | PostgreSQL runtime copied from WSL into a cluster job (26327337) | Failed in 2 s: GLIBC 2.43 missing on the nodes | Build binaries where they run (pinned container) |
| 6 Dec | pgvector HNSW `strict_order` under a correlated 1% filter (26336570) | 3 exact neighbours missing; F-PG stopped at the coverage gate | The gate did its job; diagnostic and amendment before the rehearsal |
| 6 Dec | Dating records by assumption (A13.8, A14, job records) | Written as 7 Dec, corrected the same day | Take dates from the frontend clock or job records |
| 7 Dec | A14.3 runs across a MetaCentrum DNS outage | Two runs killed (rerun in full); six hung after measuring | Recovered under A14.6; bounded server stops |
| 7–8 Dec | Recovering 26364119 with the existing gate | Gates failed on its half-written batch 17 | Incomplete last batch excluded explicitly; resumed part for 17–20 |
| 7–8 Dec | F-PG wave 1 sized from early batches (PostgreSQL) | 22 windows cut at 24 h; 9 W2 windows stopped at the delete-cleanup gate | One extra VACUUM; partial windows admitted and resumed; re-plan from measured times |
| 8 Dec | PostgreSQL page-leak re-measurement (26399688) | Failed at start: an unbound shell variable | Fix staged; check scripts with `set -u` locally first |
| 20–22 Oct | Statistical routing instead of CLI's MLP (Bellitto) | Cheaper and better than the adapted CLI; no robust advantage over IVF-768; fails on text queries (.5023 vs .6462) | A trained router is not needed; full-dimensional IVF stays the reference |
| 8 Dec | CLI at b_max 500 at 100M | Insert cost grows with the bucket count (the "86% of buckets empty" reading is withdrawn: A13 E-25) | A13.11: the prior theses' 100M bucket sizes; batched placement |
| 9 Dec | IVF/5 pilot with a 4 h rebuild wait | Failed at the batch-5 rebuild (32.5M points) | Wait limit configurable (50 h for IVF/5) |
| 9 Dec | E-2 resume checked on rows only | WAL replay on reopen shifted the CLI drift signal unseen | Flush and acknowledge at window end; compare every recorded field |
| 16 Dec | DLI-best ≥ 10% cheaper than E1 on other datasets, PostgreSQL (A9-PG) | Supported in 5 of 10 cells | The limit seen in Qdrant holds in the second engine |
| 16–17 Dec | Known-answer gate at 100M with budget 2,000,000 called "exhaustive" (A13) | Failed in 7 of 8 windows: the budget scored 2–20% of the points | Real full search of the saved index; label budgets by the share actually scored |
| 17 Dec | DLI-best ≥ 10% cheaper than E1 under shift, PostgreSQL (W3–W5-PG) | Replicates on 1 of 3 panels (Qdrant: 2 of 3) | Under shift the gain depends on the seed |
| 18–19 Dec | DLI-best ≥ 10% cheaper than E1 on Llama (inner product), PostgreSQL | Not supported (1.002, 1.000); both arms scan most of the data | Learned partitions save little on this dataset; state it as a limit |
| 17 Dec | Qdrant-side A14.3-PG analyzer, first output | Four latency ratios differed: server time at S = 1 instead of client time | Two analyzers and a frozen definition caught it; check each study's clock before the run |
| 23 Dec | DLI-best ≥ 10% cheaper than E1 at 100M, insert-only (A-100M) | Not supported: R 1.081 [1.037, 1.131] | The 1M gain on W1 does not carry over to this setting (bucket sizes differ too) |
| 23 Dec | CLI and C-CLI at 100M | Invalid: the index held 1.4% of the points, the rest was scanned uncounted | Gate "indexed points = live points" for every arm; a known answer cannot detect missing coverage |
| 16–17 Dec | Page reuse with deletes, DLI-best (PostgreSQL) | Publication aborted after a vacuum generation; earlier tests were insert-only | Fixed and retested with deletes and kills; test maintenance features with deletes |

---

## 16. Documentation audit

### Sources audited (20 November 2026)
- **v1.19 line**, reachable only through tags: `docs/lmi-phase-{e,e2,f,f2,f3,f4,g,g2,s,s3a..s3e}.md`,
  `docs/lmi-sisap2023.md`, `docs/lmi-upstream-sync.md`, `docs/thesis-progress-*.md`, the supervisor brief, and 12
  documents in `tools/lmi/sisap23_matched/` (tags `archive/thesis/lmi-integration`, `archive/thesis/lmi-mainline`,
  `archive/thesis/lmi-qdrant-sync`, `archive/rescue/sisap23-small-lifecycle-wip`).
- **v1.20 line**, on `main`: about 85 documents under `research/` (DLI 50, LMI 20, filtering 3, supervised routing 7,
  validation 1).
- **Windows `Learning stuff/`:**
  - `Progress_Ladder/` (Phases A–G reports, incident report, static research report, comprehensive audit, roadmap);
  - `Records/` (meeting transcripts and plans, September–October);
  - `DEVELOPMENT_JOURNAL.md`, which is a copy of the early DLI journal.
- **Evidence trees:** `research-admin/experiments/*` (manifests, provenance, logs).
- **Git:** 234 non-merge project commits, 23 Sep – 20 Nov.

### Gaps and inconsistencies found
1. **Phases A–D and the preliminary characterisation exist only as PDFs on Windows.** They have no Git record and no
   source revision; their dates come from file timestamps.
2. **The v1.19 phase reports are invisible from `main`.** Readers need the archive tags (see §17).
3. **There was no single timeline before this journal.** The static report stops at 12 November; the DLI journal
   covers only DLI.
4. **Gap 23 Oct – 10 Nov in Git.** The accepted campaign ran on the cluster in this period and its analysis lived on
   Windows (`final-scientific-analysis-20261103`). The commit history alone understates this work.
5. **Superseded statements that remain in older documents:**
   - "LMI SISAP2023 181 QPS comparable to ours": the 181 QPS figure is SISAP 2024, 100M, recall 0.8, not comparable.
   - Baseline filtering finding 5: filter checks explain only about 0.75 ms of the 2.2 ms (erratum added).
   - The H-10M job's own `analysis-summary.txt`, whose matched-work section was biased (superseded by
     `TEN_MILLION_VECTOR_ANALYSIS.md`).
   - The 65K selection interpretation, revised after H-10M (`CANDIDATE_SELECTION_REPORT.md`, addendum).
6. **Writing style.** Most reports were written by coding agents in a dense, hedged style with heavy inline
   provenance. They are reliable but hard to read. This journal is the human-readable entry point; the reports remain
   the evidence.
7. **The cause of the F.4 attempt-1 failure was never written down** (§III); only its artifacts survive.
8. **The earliest work (2 Sep) was never committed.** The GitLab clone `integration-of-learned-indexes-into-vector-dbs`
   had seven staged files: Qdrant index-lifecycle notes and two Python experiments. They are preserved in the
   external-disk archive (§17).
9. **Meeting decisions are not in the repository.** Supervisor guidance lives in `Records/` transcripts (Italian and
   English), and only the 24 September alignment was turned into a document.

### The audit of 8 December 2026
**What was checked.** Every part was re-read for correctness against its sources and for readability by someone who
did not follow the project day by day. Figures in §0 and Parts XVI–XXIII were compared with the released results
documents (`RESULTS_PRIMARY.md`, `RESULTS_A10_MEMORY.md`, `RESULTS_A11_LATENCY.md`, `RESULTS_A9_CROSS_DATASET.md`):
all agree. Every file the journal names was checked: the missing ones are, as stated in the text, in the archive tags,
on the `research/dli-emma-path-20261120` branch, on Windows or in the PostgreSQL repository.

**What was changed.**
1. **Order.** Part XXIII had 7 December entries in the middle of 4–5 December ones; it is back in date order, and the
   7–8 December work is a new Part XXIV.
2. **PostgreSQL.** The old Part XXI (two short status updates) became a full account of the PostgreSQL integration:
   how an index works inside PostgreSQL, each access method, the cross-engine replication, the CLI, the second-analyzer
   role and Task 4.3. The old text is kept at its end, as written.
3. **Corrections:** §1.3 no longer says deletions degrade HNSW without the Qdrant finding; the W1 row of Part XVI says
   what "re-run" means; §14's systems list was numbered 1–5 then 3–12, now 1–15, plus three lessons of 7–8 December (16–18).
4. **Navigation:** a reading guide in the header, a grouped contents list, new timeline rows, `§0` status for 8 Dec,
   the priority lists in date order (§17).
5. **Privacy:** a username inside a cluster path and two local paths were replaced with neutral descriptions.

**Addendum, 9 December (old and new folders).** Checked against the documents outside the repositories:
- the Windows `Learning stuff/DEVELOPMENT_JOURNAL.md` is a 13 November snapshot (17 entries) of the early DLI journal,
  superseded by `research/dli/history/DEVELOPMENT_JOURNAL.md`;
- the root `STATIC_LMI_RESEARCH_REPORT.md` is the `Progress_Ladder` copy with one formula reformatted (numbers equal);
- `Progress_Ladder/THESIS_RESULTS_CONSOLIDATED_2026-12-06.md` (the author's consolidated results) was audited on
  6 Dec (`~/worktrees/CONSOLIDATED_RESULTS_AUDIT_2026-12-06.md`); the compendium now supersedes it as the complete
  results view;
- four files in `~/worktrees/` are identical copies of repository documents; `THESIS_CONTEXT_2026-11-28.md` there is
  a superseded chat handoff;
- the sandbox `Sandbox/cli-stat-router` (Bellitto's proposal) had no entry in this journal: Part VIb.
These locations are indexed in `research/README.md` §7. Nothing outside the repositories was edited.

**Still open.** The cluster job scripts and manifests (`*.pbs`, `PBS_MANIFEST.json`) contain the MetaCentrum
storage path with the account name. They are hashed evidence of what ran, so they were not edited; the thesis should
cite `$ROOT` instead.

---

## 17. Where the evidence lives

| Era | Code | Documents | Raw evidence |
|---|---|---|---|
| v1.19 (Sep–Oct) | tags `archive/thesis/lmi-integration`, `archive/thesis/lmi-mainline` | `git show archive/thesis/lmi-integration:docs/lmi-phase-g.md` (and so on) | MetaCentrum campaign root (`$ROOT`, the storage folder named in the job scripts); Windows `Progress_Ladder/` |
| SISAP23 campaign | tag `archive/rescue/sisap23-small-lifecycle-wip` | `tools/lmi/sisap23_matched/*.md` in that tag | MetaCentrum `results/sisap23-matched-final-20261028-01`; `research-admin/archive/rescue-20261120/` |
| v1.20 port | `main` | `research/v120-validation/` | `research-admin/experiments/2026-11-11-*` |
| DLI | `main` (`exp/2026-11-18-dli-h10m`) | `research/dli/` | `research-admin/experiments/2026-11-12-dli-architecture/` (bulk archived to external disk, see `BULK_ON_EXTERNAL.txt`) |
| Static ablation | `main` (`exp/2026-11-19-static-tier3b`) | `research/lmi/` | `research-admin/experiments/2026-11-18-static-lmi-ivf/` |
| Filtering | `main` (`exp/2026-11-19-filter-probing-300k`) | `research/lmi/filtering/` | `research-admin/experiments/2026-11-19-lmi-adaptive-filtering/` |
| Supervised routing | `main` (`exp/2026-11-20-supervised-routing`) | `research/lmi/supervised_routing/` | `research-admin/experiments/2026-11-19-static-supervised-routing/` |
| Emma path (DLI) | branch `research/dli-emma-path-20261120` | `research/dli/emma_path/` | MetaCentrum `dli-emma-path-20261120/results/`; Windows `Research-Results/2026-11-20-dli-emma-path/`; staging `research-admin/experiments/2026-11-20-dli-emma-path/` |
| Policy replay, tie-break, DLI-best pilot, static-vs-DLI | branch `research/final-benchmark-20261126` | `research/dli/{policy_replay,allocation_tiebreak,dli_best,static_qdrant_vs_dli}/` | MetaCentrum `$ROOT/dli-emma-path-20261120/results/`; Windows `Research-Results/2026-11-2[2-5]-*` |
| Final benchmark, A8, A9 | branch `research/final-benchmark-20261126` (CLI: `research/cli-20261128`) | `research/dli/final_benchmark/` (`derived/` holds the small analysis JSONs) | MetaCentrum `$ROOT/final-benchmark-20261126/`, `$ROOT/a9-20261130/`; analysed on MetaCentrum, only derived JSON kept locally |
| Bellitto's statistical routing (Oct) | sandbox, not a repository | Windows `Workspace/Sandbox/cli-stat-router/results/` (`FINAL_RESEARCH_REPORT.md`, stage findings) | the same folder (per-arm CSVs and manifests) |
| All results, one view | branch `research/final-benchmark-20261126` | `research/compendium/RESULTS_COMPENDIUM.html` (+ `key_numbers.csv`, `all_tables.csv`, `build_compendium.py`) | built from the documents above |
| A10 (Task 4.3) | branch `research/final-benchmark-20261126` | `research/dli/final_benchmark/a10/` | MetaCentrum `$ROOT/a10-20261202/` (plans, smoke, results); not copied locally |
| A11, A12, A14, A15, A16 | the same branch | `research/dli/final_benchmark/results/` (results), `a10/`, `a15/`, `a16/` (code and records), `research/INTEGRATION_STATUS.md` | MetaCentrum `$ROOT/a10-20261202/`; A15 and A16 local (debug server) |
| A13 (100M) | the same branch | `research/dli/final_benchmark/a13/` | MetaCentrum `$ROOT/a13-20261204/` (corpus, plan, runs); the source data in the CODA group's folder |
| PostgreSQL | `nico-occhino/postgresql-learned-indexes`, branch `research/cli-postgresql-20261128` (engineering branches unmerged) | its `docs/research/` (index `README.md`, `STATUS.md`, `EVIDENCE_INDEX.md`) | MetaCentrum `$ROOT/a10-20261202/` (Task 4.3) and the R3 archives named in its records |

### External-disk backup (20 November)

All bulk research data (vector stores, Qdrant segment storage, `.f32`/`.f16` samples, build trees and vendored
dependencies) was moved off the WSL disk. One verified `tar --sparse | zstd -3` archive per unit is on the external
disk at `D:\Research-Backups\qdrant-lmi-consolidation-2026-11-20\`. `MANIFEST.tsv` lists every archive with source
path, byte and entry counts, and the sha256 taken at write time and on read-back. A local copy of the manifest and the
full file listing of each archive (`<archive>.list`) are in `~/research-admin/archive/backup-index-20261120/`, so
you can see what an archive holds without connecting the disk.

- **What stays local:** every document-type file (`.md .json .jsonl .csv .tsv .log .py .sh .pbs .yaml .toml .rs
  .png .svg .pdf .html .tex`, < 50 MB) and every other non-bulk file < 1 MB. Each trimmed folder has a
  `BULK_ON_EXTERNAL.txt` naming its archive, sha256 and restore command. The legacy `~/work/*` checkouts and data
  folders (including the 78 GB `lmi-sisap2023-storage`) were removed entirely after verification; only `~/work/qdrant`
  and `muni-integration-repo` remain.
- **Read-only HPC result trees** (`hpc-tier2`, `hpc-tier3a`, `hpc-tier3b`, `hpc-native-profile*`, `hpc-pilot`,
  `hpc-results-*`) were deliberately left untouched (0.6 GiB), so the frozen campaigns stay bit-identical locally.
- **Problem encountered:** the 48 GB stream for `continuation-25` failed on the 9p `/mnt/d` mount (`ENOMEM`,
  truncated file), and the write-vs-read-back sha256 check caught it. That unit was re-archived as one archive per
  subdirectory, each written in 4 GiB parts (`*.tar.zst.part000…`; restore with `cat parts | zstd -dc | tar -xf -`).
  **Lesson:** never trust a large single-stream write to a WSL drvfs mount without a read-back checksum.
- **Scripts:** `~/research-admin/archive/backup-to-external-20261120.sh`, `backup-retry-c25-20261120.sh`,
  `cleanup-bulk-20261120.py` (logs next to them).

### Next priorities (9 December)
Results freeze about 10 January 2027; submission 10 March 2027.
- **A13:** pilots (E1 running; DLI-best, C-CLI, IVF/5 rerun queued; CLI after its equality gate) → grid note (author
  freezes) → window chains on a commit with the window flush (`5210df07c` or later) → analysis and agreement.
- **A14.3:** the PostgreSQL side's independent check, then the results document.
- **Thesis:** the compendium is the source for tables and figures; the MLP-versus-centroid pattern across six studies
  is worth a section.

### Next priorities (8 December, kept as written)
Results freeze about 10 January 2027; submission 10 March 2027.
- **A14.3:** when the resumed part 26394660 finishes, the input list, the analysis job, the PostgreSQL agent's
  independent check, then `RESULTS_A14_3_DISTRIBUTED_CLI.md` (skeleton written).
- **A13:** the six pilots → the grid note (dated, before any test row) → the ingest and evaluation windows → analysis
  and agreement. Stop rule: not completed by the freeze means reported as not completed.
- **PostgreSQL:** F-PG remainder (finishing 13–18 Dec; its independent check runs as a job); M-PG independent check
  (9 Dec, on the frontend); D-PG independent check locally once 26415851 publishes (`pg_task43_independent/`).
- **Writing:** the stable chapters from the released results; the supervisor status (`research/SUPERVISOR_STATUS_2026-12-08.md`).

### Earlier priority lists (kept as written, oldest first)

**Next priorities** (agreed 19–20 November): Tier 3B synthesis into the thesis; thesis writing; DLI replication
against Sommerová's reported results; CLI; and finally external API tests across Plain, HNSW, LMI, DLI and CLI with
filtering, against one `main` build.



**Next priorities (updated 22 November, evening).** The thesis is submitted on 10 March 2027, and the author writes it;
agents advise.
- Phase 3 primary jobs (8 scenarios at 1M), then analysis and conditional 10M confirmation.
- The PostgreSQL 10M temporal quality job, to compare engines.
- CLI implementation.
- An original contribution: candidates are "reuse until drift", hierarchy cost models, and vacuum-aware rebuilds.
- Thesis chapters in order of evidence stability: 5, 2–3, 6, 8, 9.

**Next priorities (updated 3 December).** Results freeze about 10 January 2027; submission 10 March 2027.
- A10.1: the last E1 jobs, then the A10 analysis with the frozen estimator and A10.8 gates, and two-analyzer
  agreement (Codex's independent analyzer).
- A10.3: the multi-node PBS job and the 2-node feasibility gate by 14 December, else the local-shard fallback.
- A10.2: the memory-budget engineering (process base B on the smoke plan, then the capped evaluation).
- PostgreSQL (Codex): the Constant-R pre-data gate and primaries, the R3 validator rerun, the A10 mirror.


**Next priorities (updated 5 December).** Results freeze about 10 January 2027; submission 10 March 2027.
- A10.3: the 15 multi-node runs (6 running, 9 resubmitted after the scratch fix), then the gates, the analysis job
  and Codex's cross-check.
- A11: the registered Stage B equality share for CLI and C-CLI (`a11_gates.py --a8`), not yet computed.
- C1: Codex's independent recomputation of the three changed groups, then the printed values in the results documents.
- A12: Codex's cross-check (A12.4), then the results document and the translation table.
- A13: the 100M data from the supervisors; nothing runs before it arrives.
- PostgreSQL (Codex): Task 4.3 on the PostgreSQL side.


**Next priorities (updated 6 December).** Results freeze about 10 January 2027; submission 10 March 2027.
- A14: A14.2 capped evaluations, A14.3 gates then main runs, A14.4 runs (34, running); analyses and Codex's checks.
- A13: the branch decision on 14 Dec (100M or 10M), then the plan-and-gold job.
- PostgreSQL (Codex): F-PG coverage diagnostic and amendment, then the 100K rehearsal and the F-PG freeze; M-PG; D-PG
  gate by 20 Dec.
- Writing: the stable chapters from the released results.

