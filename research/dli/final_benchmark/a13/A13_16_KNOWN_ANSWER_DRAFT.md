# DRAFT A13.16: the known-answer gate of E1 and DLI-best at 100M (2026-12-16)

**Status: draft for the author. Not frozen, not in force.** Nothing has been submitted. `PREREGISTRATION.md` and
`a13_analyze.py` are unchanged. Both arms stay NOT ACCEPTED (A13 E-17) until the author decides.

## Why
- Section 6, gate 4: every DLI arm "at full search" has mean G1 Recall@30 >= 0.999 in every batch.
- The gate code uses the last grid budget, 2,000,000. A13.12 calls it "(exhaustive)". That was true at 1M. At 10M-100M it
  scores about 20% to 2% of the live points. The gate as coded therefore measured an approximate search.
- E1 and DLI-best fail it in 7 of 8 windows (0.9902-0.9984; E1 batch 0 passes at 0.9990).

## What had been seen when this was written (to be disclosed with any A13 result)
- For both arms, at every evaluated batch, on the test panel: mean G1 recall and vectors scored at budgets 320,000 and 2,000,000;
  the cost of reaching the gold neighbours; and, over all budgets, why gold neighbours were missed.
- For CLI and C-CLI: mean G1 recall and vectors scored at budget 2,000,000.
- **Not computed or read:** W@0.90 of any arm, any latency, any ratio or decision between arms.

## Proposed text (A13.16)
1. **Correction of fact.** In A13.12, "2,000,000 (exhaustive)" is wrong for A13. The budget stays in the grid. No grid, family,
   threshold, estimator, eligible batch or cut-off date changes.
2. **Batch 20: gate 4 as first written, by a real full search.** For each arm, the collection state saved after batch 20 is
   replayed at budget 200,000,000 (twice the live count). The arm meets gate 4 at batch 20 if `a13_fullcheck.py full` passes:
   - the topology and live count equal those of the window that was measured;
   - every test query scored all 100,000,000 live points;
   - mean G1 recall is >= 0.999 (the threshold of section 6, unchanged);
   - the replay at budget 2,000,000 reproduces the window's 1,000 rows in every field but the time.
3. **Batches 0, 5, 10 and 15: a deviation.** Gate 4 cannot be run there, because those states were overwritten by later windows.
   They are accepted without it, and reported as such, only if all of these hold:
   - the arm passes point 2;
   - every other frozen gate and check of `a13_accept.py` passes in all its windows;
   - `a13_fullcheck.py attribution` passes at every evaluated batch: no lost neighbour is left unexplained;
   - the 1M parity run of the same binary scored every live point and reached recall 1.0.
4. **If point 2 fails for an arm,** the arm is not accepted. It is reported as a failed gate, its comparisons get no
   decision, and nothing is rerun without a new dated decision of the author.
5. **Section 6, gate 5 (native equals control), DLI-best only.** A13 never ran it. It is evaluated at batch 20 in the same job: native and
   offline control must score the same number of vectors in every row of the window's grid. If it fails, point 4 applies. For
   batches 0-15 it is reported as not run.
6. **Other arms.** HNSW is checked by Qdrant's exact search and IVF/5 with all 10,000 lists, so both are real full
   searches. CLI and C-CLI have the same wrong label, but reach 0.9997-1.0000 at that budget in every window, so they meet
   the threshold with less than a full search. Their gate result stands; the thesis says what it tested.
7. **The second analyzer** (PostgreSQL side) applies the same rule. It is told before it runs its A13 gates.

## Evidence available now
| Check | Result |
|---|---|
| 1M parity runs, same binary, budget 2,000,000 (full there) | every live point scored, recall 1.0 (both arms, batches 5 and 10) |
| Source-gold neighbours located in the index, all 1,000 test queries | 30 of 30, every evaluated batch, both arms |
| Lost G1 neighbours explained by unsearched buckets or a source/stored gold difference | all 125,623 rows with a loss, of 180,000 (both arms, 5 batches, 18 budgets); none unexplained |
| Queries whose whole source gold was searched at some budget | 9,172 of 9,174 query-batch pairs reach 30 of 30; the other 2 miss one neighbour, within the source/stored difference |
| Stored-vector read-back (gate 3) | 2,000 of 2,000 bit-identical per arm |

**What this does not prove.** The harness locates the *source* gold (original vectors), while the gate uses the *stored* gold (Float16).
They differ in about 80-100 of 30,000 neighbours per batch. Only a full search tests the stored gold completely.

## The job (prepared, not submitted)
- **Code:** `dli_65k_selection_frontier` accepts the G1 tie files (test code only; no engine or routing change). Script
  `pbs/a13_fullcheck.pbs`, checker `a13_fullcheck.py` with known-answer tests.
- **Request, one job per arm:** 16 CPUs on halmir, 384 GB (within E-3), 800 GB SSD, 12 h.
- **Expected time (projection):** about 3-3.5 h of search per arm, from 3.6 s (E1) and 3.9 s (DLI-best) per query at 2,000,000 scored
  points, scaled by 50 over 16 threads, plus copying and the build.
- **Writes nothing to the saved state.** It copies the shard to scratch.

## Options
- **A (recommended):** freeze points 1-7, then run both jobs.
- **B:** accept on the evidence above without a full search. Faster, but the threshold would be waived after its failure was seen.
- **C:** keep the gate as coded. Then E1 and DLI-best are rejected at 100M, and Families A-100M and B-100M get no decision, although
  no defect was found.
