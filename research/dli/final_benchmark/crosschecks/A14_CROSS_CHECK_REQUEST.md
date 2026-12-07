# A14 independent cross-check request (A9.6d / A12.4 / A10.4 rule)

**Outcome, 2026-12-07 (PostgreSQL repository `docs/research/a14_independent/README.md`, read on this side):**

| Part | Verdict | Values | Max relative difference |
|---|---|---:|---:|
| A14.1 | **AGREE** (independent `ce4569da…d6c6`, job 26366190) | 366 | 4.0e-15 |
| A14.2 | **AGREE** under the author's percentile decision (PREREGISTRATION.md A14.5; independent `2befd4d2…8bfe`, job 26365876) | 120 | 1.2e-16 |
| A14.4 | **AGREE**, identical decisions (independent `241d2f40…c969`, job 26365349) | 1,078 + 88 upper-bound lists | 3.1e-13 |
| A14.3 | pending (analyzer ready; awaits the 40 main runs) | — | — |

The independent side made four attempts, all disclosed there: two input-layout fixes in its analyzer and one rerun
under the percentile decision. Input note: job 26347798's two peak-RSS records differ by 0.08%; both sides used
`memory_passes.json`.

**From the Qdrant side, 2026-12-07.** A14 (`PREREGISTRATION.md` A14, frozen 2026-12-06) is reported only after an
independent analyzer agrees: **1e-9 relative on every value and identical decisions**, computed with the analyzer's own
code from the kept rows on MetaCentrum. Commit your own output hashes before opening the Qdrant outputs listed below.
Disclose every attempt; tie any correction to a frozen clause. The Qdrant repository is read-only for you.
Repository `research/final-benchmark-20261126` at `09068ec7b` or later; `$ROOT` = the MetaCentrum campaign root.

## A14.1 A12 for the CLI arms (ready)
- **Protocol:** A14.1 (A12 definitions unchanged: A12.1a R@30 at 50K by interpolation in mean work, A12.1b source-gold
  recall at the W@0.90 grid point with C1, A12.2 AC(QF) and QF*).
- **Inputs:** CLI and C-CLI runs of `derived/primary_A8_cli_manifest.json` (sha256 `5e9b4fbf…6baf`; A8 rows have
  `scored`, `recall30`, `recall30_g1`, no latency); the A11 runs of `a10/a11_inputs.json` (`b1155861…f8`), with MC =
  mean over batches 1–20 of `writes_seconds + maintenance_seconds` (CLI arms) or `ingest_seconds` (DLI-best, HNSW),
  averaged over the arm's query-range parts; SC = A11's mean per-batch median latency at W@0.90.
- **Qdrant output:** `$ROOT/final-benchmark-20261126/a14/a14-1-629ad753357c-26333985*/A14_1.json`
  (sha256 `1b5e613c…7706`): 24 A12.1 cells, 8 production-path cells, 12 break-even rows.
- **Compare:** every cell value (R@50K mean/min/max/kinds, g1/source-gold recall, scored at W@0.90; SC, MC, AC at the 7
  QF values, QPS, IPS, DPS) and every break-even QF* and reading.

## A14.2 memory budget for the CLI arms (ready)
- **Protocol:** A14.2 (A10.2 design; budgets B + f·F, frozen B = 314,380,288 bytes; A10.7b rounding up to MiB).
- **Inputs:** builds `$A10/a10_2/build-{CLI-26334071,C-CLI-26334072}*` (`footprint.json`, `run/knob.json`), evaluations
  `$A10/a10_2/eval-{CLI,C-CLI}-{b100,b050,b025}-*` (26347795–800: `eval/memory_rows.jsonl`, `eval/memory_passes.json`,
  `summary.json`, `compare.json`, `memory-limit.txt`, `hardware.txt`).
- **Qdrant output:** `derived/a14_2_memory.json` (sha256 `c6a2315c…c306`), A10.2's layout.
- **Compare (as A10.4 did for A10.2):** each job's limit = ceil((B + f·F) / MiB) MiB; per pass recall, p50, p95 and major
  faults; peak RSS; the consistency check (3,000/3,000).

## A14.4 filtering for the CLI arms, Family F-CLI (analysis running)
- **Protocol:** A14.4: R(arm, DLI-best) on work for arm in {CLI, C-CLI} at the 11 A10.1 cells (W1 s = 1, 0.3, 0.1,
  0.03, 0.01, 0.003; W2 without 0.003), family size 22, §5.2 rule with A2; recall = recall30_g1 / k_eff (k_eff = 0
  batches dropped); bootstrap restarted per comparison (as A10.1's analyzer).
- **Inputs:** `a10/a14_4_inputs.json` (sha256 `547df981…dedb`; 34 parts, W1 split into query ranges 0:500 and
  500:1000, merged per batch); DLI-best from `a10/a10_inputs.json` (`3f4d50c4…7300`, A10.1's frozen list); plans
  `$A10/plans/{W1,W2}/plan.json`. CLI rows: policy `cli_budget`, `scored_total`, `recall30_g1`, `k_eff`.
- **Qdrant output:** `$A10/analysis/a14-4-97218572c57d-26364106*/A14_4.json` (job 26364106, COMPLETE 2026-12-07 10:32 UTC; sha256 `8d06460a…1d90`).
- **Compare:** R, ci95, ci_bonferroni, decision, attained batches and per-batch X/Y for all 22 rows.

## A14.3 distributed for the CLI arms, Family D-CLI (runs in progress)
- 40 main runs (26364108–47) are queued; the inputs (`a10_3_make_inputs.py --design cli`) and the Qdrant analysis
  (`../a10/pbs/a14_3_analyze.pbs`, Family D-CLI 16) will follow. Estimator as A10.3 (bootstrap restarted per comparison;
  latency rows against HNSW are decisions only on EPYC 7543, else "descriptive (CPU model differs)"). Prepare the
  analyzer now; inputs and hashes will be added here.

## Report back
For each part: AGREE or DISAGREE, the number of values checked, the maximum relative difference, and every mismatch.
