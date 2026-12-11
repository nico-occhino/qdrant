# Research documentation (Qdrant side): start here

The thesis *Integration and Evaluation of Learned Indexes in Vector Database Systems* (due 2027-03-10; results freeze
about 2027-01-10). This folder holds every protocol, result and engineering record of the Qdrant side. The PostgreSQL
side lives in its own repository (`postgresql-learned-indexes`, branch `research/cli-postgresql-20261128`, folder
`docs/research/`); its documents are indexed there.

**Reading order:** this page → [EVIDENCE_INDEX.md](EVIDENCE_INDEX.md) (what the thesis may claim, and the evidence) →
[INTEGRATION_STATUS.md](INTEGRATION_STATUS.md) (what each integration does) →
[DEVELOPMENT_JOURNAL.md](DEVELOPMENT_JOURNAL.md) §0 (the project in one page) → the results documents.

**Conventions.** Documents are never deleted. A superseded document stays, with a status line naming what replaced
it. Every study folder keeps its protocol, results, scripts and data together; the job scripts and the Rust sources
cite several documents by path, so those stay where they are.

## 1. Current state (read first)
| Document | What it is |
|---|---|
| [EVIDENCE_INDEX.md](EVIDENCE_INDEX.md) | Each claim the thesis may make: document, protocol section, verification level |
| [INTEGRATION_STATUS.md](INTEGRATION_STATUS.md) | What the Qdrant and PostgreSQL integrations do, the tests behind each claim, what is not supported (incl. A15 crash injection, A16 snapshots and shard transfer) |
| [DEVELOPMENT_JOURNAL.md](DEVELOPMENT_JOURNAL.md) | The project-wide account, September – December: summary, timeline, every phase, negative results, lessons |
| [SUPERVISOR_STATUS_2026-12-08.md](SUPERVISOR_STATUS_2026-12-08.md) | One-page status for the supervisor meeting: released, running, PostgreSQL, questions, timeline |
| [compendium/RESULTS_COMPENDIUM.html](compendium/RESULTS_COMPENDIUM.html) | Every result since September in one HTML report: curated tables with sources, charts, Qdrant and PostgreSQL side by side, Bellitto's campaign, every table verbatim (CSV exports beside it) |
| [dli/final_benchmark/results/CROSS_ENGINE_TASK43.md](dli/final_benchmark/results/CROSS_ENGINE_TASK43.md) | Task 4.3 across engines: PostgreSQL F-PG, M-PG, D-PG beside Qdrant A10.1/A14.4, A10.2/A14.2, A10.3/A14.3; what replicates and what differs by system design (11 Dec) |
| [UPSTREAM_MERGE_AUDIT_2026-12-09.md](UPSTREAM_MERGE_AUDIT_2026-12-09.md) | Merge, rebase and upstream audit of both repositories: recommendations, test-merge results, pinned versions |
| [HANDOFF.md](HANDOFF.md) | Operational state for the next working session: jobs, staging, rules, what to do next |
| [BUILD_ENVIRONMENT.md](BUILD_ENVIRONMENT.md) | How to build and test locally (WSL) and on MetaCentrum |

## 2. The final benchmark (26 November → now): [dli/final_benchmark/](dli/final_benchmark/README.md)
The preregistered evaluation that the thesis's results chapters rest on: protocol, amendments A1–A16 and C1, results,
engineering and cross-checks. Its own index lists every document.

## 3. The dynamic learned index before the final benchmark: [dli/](dli/README.md)
Design (`dli/design/`), the November development log (`dli/history/`), and the studies that led to DLI-best and the
CLI: the Sommerová-faithful E1 (`emma_path/`), policy replay, allocation tie-break, the DLI-best pilot, static Qdrant
LMI against the DLI, the 10M scaling and search-optimisation work, and the collection-level CLI (`cli/`). Its own index
lists every document.

## 4. The static learned index (September – November): `lmi/`
| Document | What it is | Status |
|---|---|---|
| [lmi/LMI_VS_IVF_ROUTING_ABLATION.md](lmi/LMI_VS_IVF_ROUTING_ABLATION.md) | Does the learned router help? Static LMI against IVF, Tiers 1–3B (1M to 10M) | complete; IVF wins |
| [lmi/ivf_ablation/](lmi/ivf_ablation/) | Its preregistrations (Tier 1 with Amendment 01, Tier 2, Tier 3) | frozen |
| [lmi/supervised_routing/FINAL_SCIENTIFIC_REPORT.md](lmi/supervised_routing/FINAL_SCIENTIFIC_REPORT.md) | Nearest-neighbour-supervised routers over IVF (design, preregistration, training, 1M results, open issues, reproduce in the same folder) | complete; negative |
| [lmi/filtering/FILTER_PROBING_REPORT.md](lmi/filtering/FILTER_PROBING_REPORT.md) | Filtered-search probing policies (with its preregistration and the 300K baseline) | complete |
| [lmi/STATIC_LMI_INDEPENDENT_AUDIT.md](lmi/STATIC_LMI_INDEPENDENT_AUDIT.md) | Independent audit of the static LMI in the v1.20 fork | complete |
| [lmi/STATIC_LMI_RESEARCH_OPPORTUNITIES.md](lmi/STATIC_LMI_RESEARCH_OPPORTUNITIES.md) | Research opportunities, prior work and reuse audit (planning note, 18 Nov) | historical |
| [v120-validation/README.md](v120-validation/README.md) | The port to Qdrant v1.20: 9,980/9,980 identical rankings | complete |

The September–October phases (native integration, Phases F–G, the SISAP23 10M campaign) are told in
[DEVELOPMENT_JOURNAL.md](DEVELOPMENT_JOURNAL.md) Parts I–VI; their raw records are on the archive tags (journal §17).

## 5. Where else things are
- **Job records:** every campaign's `PBS_MANIFEST.json` (beside its scripts), e.g.
  `dli/final_benchmark/a10/PBS_MANIFEST.json`, `dli/final_benchmark/a13/PBS_MANIFEST.json`.
- **Small derived data** (the numbers behind released documents): `dli/final_benchmark/derived/` and each study's
  `derived/`. Large outputs stay on MetaCentrum.
- **Other folders in `~/work`:** see §6.

## 6. The `~/work` folder (WSL audit, 2026-12-07)
Every folder, what it is, and whether it holds work not on the current branches. Nothing here was deleted or moved.

| Folder | Branch | Markdown | Role | Unique work? |
|---|---|---:|---|---|
| `qdrant` | `research/final-benchmark-20261126` | 133 in `research/` | **current Qdrant repository** (this folder) | — |
| `postgresql-cli-20261128` | `research/cli-postgresql-20261128` | 150 | **current PostgreSQL repository** (the PostgreSQL session works here) | — |
| `qdrant-cli` | `research/cli-20261128` | 138 | worktree of the CLI branch | no: merged into `qdrant` |
| `qdrant-uniform` | `research/uniform-questions-20261127` | 137 | worktree of the "uniform questions" branch | **yes: 31 commits** (to 28 Nov) not on the current branch |
| `postgresql-learned-indexes` | `feature/native-dli` | 69 | original PostgreSQL checkout (native DLI) | **yes: 5 commits** (to 30 Nov) |
| `postgresql-dli-planner` | `engineering/dli-best-20261127` | 51 | PostgreSQL engineering worktree (DLI-best, planner) | **yes: 27 commits** (to 28 Nov) |
| `postgresql-dli-maintenance-report` | `engineering/dli-planner-20261124` | 48 | PostgreSQL engineering worktree (maintenance report) | **yes: 21 commits** (to 27 Nov; the drained-buffer fix lives on these engineering branches) |
| `muni-integration-repo` | `thesis/lmi-integration` | 2 | the September static-LMI integration (v1.19 patch series) | historical |
| `pg-dli-env` | — | 5 | local PostgreSQL runtime and Python environment (not a repository) | environment |
| `qdrant-cli-target` | — | 6 | Cargo build directory (not a repository) | build output |
| `research-skill-config` | `main` | 6 | the agents' skill configuration | configuration |
| `repository-backups` | — | 0 | backups | — |
| `drunken-crocodile-secret-santa` | `master` | 2 | unrelated to the thesis | — |

- **The four worktrees with unique commits** stay as they are. Their branches are on GitHub; merging or retiring them
  is the author's decision.
- **PostgreSQL documentation:** a reorganization plan in the same form as this folder's (112 moves into 13 folders;
  11 documents pinned because code and records cite them by path) is prepared for the PostgreSQL session in
  `~/worktrees/docs-reorg-postgresql/` (`INSTRUCTIONS.md`, `moves.json`, `reorg.py`).

## 7. Documents outside the repositories (audited 2026-12-09)

Nothing here was edited; this is where each lives and how it relates to the repository record.

| Location | What | Status |
|---|---|---|
| Windows `Workspace/Learning stuff/Progress_Ladder/` | Phase A–G reports (A–D as PDF only), `STATIC_LMI_RESEARCH_REPORT.md` (the accepted SISAP23 campaign), `SISAP23_LMI_INCIDENT_REPORT_2026-10-26.md`, `lmi-comprehensive-audit.md`, `PROJECT_EXPLAINER.md`, `POSTGRESQL_LEARNED_INDEXES_REPORT.md`, `THESIS_RESULTS_CONSOLIDATED_2026-12-06.md`, `Supervisor_Aligned_LMI_Priorities.md` | primary sources for September–October (the compendium checks its numbers against them); the consolidated results are superseded by the compendium |
| Windows `Workspace/Learning stuff/` (root) | `STATIC_LMI_RESEARCH_REPORT.md` (13 Nov: the `Progress_Ladder` copy with one formula reformatted), `DEVELOPMENT_JOURNAL.md` (13 Nov snapshot of the early DLI journal), `PG_AGENT_PROMPT_2026-11-23.md` | copies or snapshots; the repository versions govern |
| Windows `Workspace/Learning stuff/Learned/` | the prior theses and papers (Sommerová, Plhák, Jakubík, Procházka, LMI) | references |
| Windows `Workspace/Sandbox/cli-stat-router/` | Bellitto's statistical-routing campaign, stages A–F (20–22 Oct) | its only record; summarised in the journal Part VIb and the compendium §6 |
| WSL `~/worktrees/` (loose files) | `MULTILEVEL_DIAGNOSIS.md`, `PHASE3_PREFLIGHT.md`, `PHASE3_PREREGISTRATION.md`, `RESULTS_10M.md` | identical copies of repository documents (`emma_path/`, branch `research/dli-emma-path-20261120`) |
| WSL `~/worktrees/` (loose files) | `CONSOLIDATED_RESULTS_AUDIT_2026-12-06.md`, `THESIS_CONTEXT_2026-11-28.md`, `TESTING_INTERVIEW_GUIDE.md` (also in `Progress_Ladder`) | unique: an audit of the consolidated results, a superseded chat handoff, an interview guide |
| WSL `~/thesis-audit/THESIS_RESULTS_AUDIT.md` | the 24 Nov results audit | historical |
| WSL `~/research-admin/` | experiment evidence trees and the external-disk backup index | evidence (journal §17) |
| WSL `~/worktrees/docs-reorg-postgresql/`, `~/worktrees/page-leak/` | the PostgreSQL reorganization kit; a PostgreSQL worktree for the page-leak work | tools and a worktree |
