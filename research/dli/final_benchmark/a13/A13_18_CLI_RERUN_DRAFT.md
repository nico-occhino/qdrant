# DRAFT A13.18: CLI and C-CLI at 100M run again with a complete index (2026-12-23)

**Not frozen. Needs the author's approval.** If approved, this text goes into `PREREGISTRATION.md` with its date, before any job is submitted.

- **Why.** The first runs indexed 1,365,334 of up to 100M points (A13.17, E-25). They stay withdrawn, whatever the new runs show.
- **What had been seen.** All values of the first CLI and C-CLI runs, and the released 100M values of DLI-best, E1, HNSW and IVF/5. This is a repair after the results were read, and is reported as such.
- **Unchanged:** plan, queries, gold, b_max 10,240, routing, one maintenance step per batch, estimator, bootstrap, Family CLI-100M (size 4), its decision rule and the A2 rule, two-analyzer agreement.
- **Changed:** the segment size limit (E-26), 32 MiB vector chunks as for DLI-best and E1 (the 512 KiB default risks the mapping limit of E-11), a new binary, and one new gate.
- **New gate.** After every batch the index holds every live point. A failure stops the run, and it is not accepted.
- **1M parity first.** For each arm the in-job parity gate (A13.6a) must pass, and every row must equal the 1M parity run of 9 December (26411863, 26411866).
- **Pilot, then grid.** Validation queries only, batches 0 and 5. The frozen grid (budgets 1,000 to 320,000 and 2,000,000) stays if mean recall reaches 0.90 inside it at both batches. If it does not, no window runs before a new dated note.
  Budget 2,000,000 is not a full search here.
- **Known answer.** At batch 20 a real full search of the saved state (budget 200,000,000) must reach 0.999, by the rule of A13.16. If batch 20 is not reached, it runs on the last saved evaluated batch.
- **Timing.** Only the W@0.90 budget is timed (E-9), on EPYC 7543 (`halmir`). CLI latency stays descriptive.
- **Windows** of at most 24 h, with ranges set from the pilot's times. Saved states carry a new tag, so an old state cannot be loaded.
- **Cut-off 31 December, 24:00 CET,** as A13.15. If an arm has not completed batch 20, its comparisons use the evaluated batches completed by then, if they include batch 10; otherwise it has no result at 100M.
- **Failures** are reported before any resubmission.
