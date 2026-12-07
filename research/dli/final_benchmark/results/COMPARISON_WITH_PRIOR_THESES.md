# The final benchmark against the prior FI MU theses (Sommerová 2026, Plhák 2026)

**Status: draft (2026-11-29), numbers re-checked against the complete primary on 2026-12-07.** It compares the primary
results ([RESULTS_PRIMARY.md](RESULTS_PRIMARY.md), complete since 2026-12-01; first written on the partial results at
`e657df435`) with the two theses below. Three ranges written on the partial results were stale and are corrected in
place (S-LMI ratio, Shift ratio, W3 mq verdict); every other number matches the final tables. Not yet folded in: A9
(other datasets), A10–A12 (Task 4.3, latency, amortized cost) and A13 (100M, running). The two theses:
- **E. Sommerová**, *Temporally Dynamic Learned Index for Similarity Search over Complex Data*, MSc thesis, FI MU,
  2026: the DLI framework that our E1 reproduces. Cited as [ES §/Table].
- **Š. Plhák**, *A High-Performance Dynamic Learned Index for Complex Data in Rust*, MSc thesis, FI MU, 2026: the
  Rust DLI. Cited as [SP §].

## 1. How each work measures
| | Sommerová | Plhák | This thesis (Qdrant primary) |
|---|---|---|---|
| Data | LAION2B-10M and others, up to 100M | LAION-5B 10M/100M, Deep1B, VIBE | SISAP23 LAION CLIP-768, 1M, 20 batches |
| Search setting | fixed n_candidates = 50K for DLI and LMI; IVFFlat nprobe matched to 50K; HNSW efSearch = 100 [ES §4.1.3–4.1.5] | fixed n_candidates = 50K [SP §5.2.2] | **matched recall**: vectors scored to reach Recall@30 = 0.90 (W@0.90), first crossing; R@30 at 50K secondary |
| What is reported | average recall, QPS, inserts/s, deletes/s and memory [ES Tables 4.8–4.9] | recall, QPS, build time, IPS, DPS and memory [SP §5.2] | work at matched recall, latency at that point, per batch, with paired bootstrap CIs and two-seed replication |
| Static LMI baseline | LMI rebuilt **every 4 batches**, 11,110 buckets [ES §4.1.3] | LMI **retrained incrementally** from the first batch [SP §5.2.2] | S-LMI **rebuilt every batch** (10,000 buckets, chosen by pilot) |
| HNSW | Faiss, M = 16, soft deletes by filtering [ES §4.1.3] | — | Qdrant native HNSW, m = 16, ef swept |
| IVF | Faiss IVFFlat, nlist = √\|first batch\| | Faiss IVFFlat | Qdrant-native centroid routing, 10,000 buckets, rebuilt every batch |

- **The main methodological difference.** At a fixed nominal budget, recall and work move together. Whole-bucket
  selection lets real work exceed the budget, and each index reaches a different recall there.
  - **What we hold fixed instead.** Recall, so that search cost can be compared directly.
  - **What it is not.** A better or worse method. It answers a narrower question.

## 2. Where the results agree
1. **A rebuilt static LMI searches more efficiently than DLI.**
   - **Sommerová:** her periodically rebuilt LMI has the highest recall at the same 50K budget in every scenario.
     For example, Insert-only is 96.65 against DLI OPT's 92.18, and Shift-M 90.28 against 68.78 [ES Table 4.8].
     Under deletes it is 96.72–98.84 against 92.27–96.35 [ES Table 4.9].
   - **Ours:** DLI-best needs **4–17×** S-LMI's work to reach 0.90 (W1–W5; 3.98× on W3 ood seed 1 to 17.2× on W3
     ids seed 2; `RESULTS_PRIMARY.md` §2).
   - **The difference.** Our S-LMI is rebuilt every batch, a stronger baseline than every 4 batches.
2. **IVF beats DLI on search quality.**
   - **Plhák:** "IVFFlat attains the highest recall overall" and "IVFFlat maintains a better recall" [SP §5.2.1];
     under drift, IVFFlat 0.77–0.95 against DLI 0.48–0.60 [SP §5.2.2].
   - **Sommerová:** IVFFlat's recall is at or above DLI OPT's in every scenario [ES Tables 4.8–4.9].
   - **Ours:** DLI-best needs **9–35×** IVF's work.
3. **HNSW is the fastest searcher on insert-only data.**
   - **Sommerová:** HNSW QPS is about 8–18× DLI OPT's [ES Table 4.8].
   - **Ours:** DLI-best needs about 27× HNSW's work on W1, and is slower in latency.
4. **HNSW under deletes: partly agrees, and corrected (2026-12-01).**
   - **Sommerová:** HNSW recall falls to 84.64 under constant inserts and deletes (CI/RD), against 96.35 for DLI OPT
     [ES Table 4.9], and its memory grows to 14 GB. Her HNSW is Faiss with soft deletes by filtering, so the
     tombstones stay in the graph.
   - **Ours, at the system level:** Qdrant HNSW's work rises from about 600 (insert-only) to 4,100–5,900 at 10–100%
     deletes.
   - **Ours, decomposed** (`RESULTS_PRIMARY.md` §3a): the rise is entirely an **unindexed tail**. Qdrant left up to
     about 10,000 recent points in a plain segment below its indexing threshold, and every query scans them.
     Without the tail, the graph's work stays at about 530–650 under deletes.
   - **So:** our data do **not** show a Qdrant HNSW graph degrading under deletes; they show a lifecycle cost. The
     two engines delete differently (Qdrant rebuilds segments through its optimizer; Faiss filters soft-deleted
     ids), so the results are not in conflict.
5. **DLI is more fragile under shift and OOD queries.**
   - **Sommerová:** Shift-OOD recall is 53.63 for DLI OPT, against 83.94 for LMI [ES Table 4.8], and she names OOD
     sensitivity as open [ES §5.0.1].
   - **Ours:** under Shift, DLI-best's advantage over E1 is smallest on the drifting-cluster panel, where the two
     seeds split (R = 0.933, not supported, on seed 1; 0.835, supported, on seed 2), and the work ratio to S-LMI and
     IVF is largest on Shift.

## 3. What is new here
1. **DLI-best improves on Sommerová's E1, and the improvement replicates.** It needs **0.65–0.83×** E1's work on the
   uniform and delete workloads, on both seeds where both exist, and 0.65–0.93× under Shift (panels and seeds).
   - **What it is.** The two prior theses tune within Sommerová's design space; DLI-best is a new combination of
     threshold rebuild, consolidation and proportional allocation.
   - **How it was tested.** Preregistered and replicated.
2. **The comparison at matched recall, with CIs and replication.** This quantifies the gaps that the prior theses
   show only at a fixed budget: 4–35× the work of rebuilt or partition baselines.
3. **The delete-rate sweep (0, 10, 50, 100%).** Deletes lower the work of partition indexes. HNSW's graph cost stays
   flat, and only Qdrant's unindexed tail raises its system-level cost (`RESULTS_PRIMARY.md` §3a). Neither prior
   thesis varies the delete rate continuously.
4. **Two native integrations.** The comparison runs inside Qdrant, and a cross-engine replication runs in
   PostgreSQL. With shared routers and topology, the engines agree to ≤ 0.1 pp (Q4).

## 4. Where DLI's claimed strengths lie, and what our data say
- **What the prior theses rest DLI's case on.** Memory footprint, and insert/delete throughput or "balance"
  [ES abstract, §4.7; SP Conclusion].
- **What our primary adds.** Neither is a preregistered estimand, but both are now reported descriptively from the
  primary runs ([RESULTS_PRIMARY.md](RESULTS_PRIMARY.md) §4).
  - **Maintenance per batch:** E1 and DLI-best about 6–17 s; HNSW 10–23 s; S-LMI and IVF, rebuilt every batch,
    470–2,750 s. That is 55–200× the DLI arms, consistent with the stage-2 pilot (0.07–0.08 h of W3 ingest for the
    DLI arms against 12.0 h for S-LMI and 8.7 h for IVF).
  - **Index overhead (estimated from final topology):** the DLI arms about 5–8 B per live point, S-LMI 10–14 B, IVF
    35–60 B, HNSW about 140 B.
- **Agreement with the prior theses.** Sommerová reports HNSW's memory growing to 14 GB under deletes
  [ES Table 4.9]; our estimate puts HNSW's index structure at 20–25× the DLI's. The prior theses' memory figures are
  process-level; ours estimate the index structure only, so only the direction is comparable, not the GB values.
- **So the honest summary is a trade-off.**
  - **Static rebuilding** buys 4–17× cheaper searches with about 55–200× more index maintenance (55–470× counting
    W4's rebuilds, A12).
  - **DLI** buys cheap maintenance and the smallest index with more search work.
  - **This matches the prior theses' "balance" framing,** now with both sides measured on the same workloads.

## 5. Answer to "did we fail?"
**No.**
- **The preregistered hypothesis held, and replicated.** DLI-best improves on E1.
- **The finding about baselines is negative, but expected.** At matched recall, dynamic learned indexes are not
  competitive with rebuilt static or partition indexes for search cost. That agrees with, and sharpens, what both
  prior theses report in their own tables at a fixed budget.
- **What was refuted is a stronger claim than either prior thesis made.** Neither claimed that DLI out-searches
  IVF or a rebuilt LMI at equal recall.
- **The defensible position.** DLI's value is cheap, incremental maintenance. Its cost is search work. This thesis
  is the first to measure both, at matched recall, in a production vector database.
