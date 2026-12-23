# A13 (100M): request for the independent analysis

**2026-12-23. Contains no result value.** Two-analyzer rule (A9.6d): each side commits its output hash before opening the other's.

- **Input list, frozen:** [`../a13/a13_inputs.json`](../a13/a13_inputs.json), sha256 `439ee5ef28c1c5df9808e6d179535f81a7e0eaef35549e68c510c9c12c915fa9`: 24 windows,
  6 arms, and the `a13_16` section. `$ROOT` is the A13 output root on brno2 for every path. Four window directories in `$ROOT/runs` are links to budejovice1.
- **Plan:** `plans/W1-100M/plan.json`, sha256 `f4b8d08c4e82a5477df02459ce17a8dd8994c53d05a996ceb714e59dfb69ff12`.
- **Rules:** `PREREGISTRATION.md` A13.2, A13.4, A13.5, A13.10, A13.12-A13.16, sections 5.1 and 5.2, A2, C1. Eligible batches 5, 10, 15, 20; panel `test`; 10,000 resamples,
  seed 20261204, restarted per comparison. The fallback of A13.15 is not used: every arm completed batch 20 before the cut-off.
- **Rows to recompute (15):**

| Family | Rows |
|---|---|
| A-100M (1) | DLI-best / E1, work |
| B-100M (4) | DLI-best / HNSW and DLI-best / IVF5, work and latency |
| CLI-100M (4) | CLI / E1, DLI-best, IVF5, HNSW, work |
| Exploratory | C-CLI / CLI, work and latency |
| Descriptive | CLI / E1, DLI-best, IVF5, HNSW, latency |

  For each: R, the 95% and Bonferroni intervals, the per-batch X and Y with their kinds, the decision.
- **Points that need care:**
  1. CLI, and C-CLI from batch 5 on, have timed rows only at the W@0.90 budget (A13 E-9).
  2. The known-answer gate of E1 and DLI-best follows A13.16. HNSW's known answer is its exact-search row.
  3. CLI 16:21 (26509081) and C-CLI 16:21 (26509082) have no `COMPLETE.json` or `SHA256SUMS`: use the post-hoc hashes in `../a13/PBS_MANIFEST.json` (E-14).
  4. HNSW, CLI and C-CLI were accepted by the author with the provenance differences listed in A13 E-24, before any value was computed.
- **Also asked, descriptive:** per arm and evaluated batch, W@0.90 and latency; maintenance seconds per batch (writes plus settle; CLI arms: writes plus
  maintenance), mean over batches 1-20.
- **This side's output,** committed here before opening the other side's: job 26716154, exit 0, 24 of 24 windows admitted.

| File | sha256 |
|---|---|
| `A13.json` | `448276ec365f2993cd6fd7f1377d8e6fa477c340c55639e6dbb53ca84627826f` |
| `A13_descriptive.json` | `919370eff328df30de0f55054f46e7a126e6a899462ba4b5c36e437085d7c282` |
| `admission.json` | `6058e14b69758c01be0665a28a21a171a68ea9bfea9cfec7ac33ca7fae709cfc` |
