"""Build the results compendium: one self-contained HTML report plus CSV exports.

    python3 build_compendium.py            (from anywhere; paths are resolved from this file)

Writes, next to this script:
* RESULTS_COMPENDIUM.html  - curated comparison tables, charts (inline SVG with hover values and a table view under
                              each), the status of every study, and an appendix with every table of every results
                              document, verbatim, with its source;
* key_numbers.csv          - every number of the curated tables, one per row, with its source document;
* all_tables.csv           - every row of every table of every source document, verbatim.

Local home directories in the copied documents are replaced by $HOME and $WINHOME; the build stops if one is left.

Rules: numbers are copied from a results document or read from an analysis output (derived/*.json); nothing is
recomputed except the plotting itself. Results still waiting for the two-analyzer check are listed without values.
Sources outside this repository: the PostgreSQL repository (sibling checkout `postgresql-cli-20261128`), the branch
`research/dli-emma-path-20261120` and the archive tags (read with `git show`).
"""
import csv
import html
import json
import math
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent                     # ~/work/qdrant
FB = REPO / "research/dli/final_benchmark"
PG = REPO.parent / "postgresql-cli-20261128"  # ~/work/postgresql-cli-20261128
PG_DOCS = PG / "docs/research"
WIN = next(iter(Path("/mnt/c/Users").glob("*/Workspace")), Path("/nonexistent"))  # Windows workspace (read only)
SANDBOX = WIN / "Sandbox/cli-stat-router"               # Bellitto's statistical-router proposal (20-22 Oct)
JOURNAL = "research/DEVELOPMENT_JOURNAL.md"

# --------------------------------------------------------------------------------------------------------------
# Sources for the appendix (every table of each, verbatim). (study, label, kind, location)
# kind: file (repo-relative) | pg (PostgreSQL docs/research-relative) | git (ref:path)
# --------------------------------------------------------------------------------------------------------------
SOURCES = [
    ("Static LMI (Sep–Oct)", "Phase F: router baseline (100K)", "git", "archive/thesis/lmi-integration:docs/lmi-phase-f.md"),
    ("Static LMI (Sep–Oct)", "Phase F.2: undertraining diagnosis", "git", "archive/thesis/lmi-integration:docs/lmi-phase-f2.md"),
    ("Static LMI (Sep–Oct)", "Phase F.3: frozen models, validation-locked", "git", "archive/thesis/lmi-integration:docs/lmi-phase-f3.md"),
    ("Static LMI (Sep–Oct)", "Phase F.4: oracle headroom", "git", "archive/thesis/lmi-integration:docs/lmi-phase-f4.md"),
    ("Static LMI (Sep–Oct)", "Phase S: scaling engineering", "git", "archive/thesis/lmi-integration:docs/lmi-phase-s.md"),
    ("Static LMI (Sep–Oct)", "SISAP 2023 subset build (10.12M)", "git", "archive/thesis/lmi-integration:docs/lmi-sisap2023.md"),
    ("Static LMI (Sep–Oct)", "Phase G: 10M failure analysis", "git", "archive/thesis/lmi-integration:docs/lmi-phase-g.md"),
    ("Static LMI (Sep–Oct)", "Phase G2 (Qdrant 1.19)", "git", "archive/thesis/lmi-mainline:docs/lmi-phase-g2-qdrant119.md"),
    ("Static LMI (Sep–Oct)", "Phase F.4 and earlier: static LMI research report (accepted SISAP23 campaign, 3 Nov)", "win", "Learning stuff/Progress_Ladder/STATIC_LMI_RESEARCH_REPORT.md"),
    ("Statistical routing (Bellitto, 20–22 Oct)", "Final research report (stages A–F)", "sandbox", "results/FINAL_RESEARCH_REPORT.md"),
    ("Statistical routing (Bellitto, 20–22 Oct)", "Stage A: one fixed partition (300K)", "sandbox", "RESULTS.md"),
    ("Statistical routing (Bellitto, 20–22 Oct)", "Stage A.1: five partition seeds", "sandbox", "results/stage_a_robustness/STAGE_A_1_FINDINGS.md"),
    ("Statistical routing (Bellitto, 20–22 Oct)", "Stage B.0: controlled updates", "sandbox", "results/stage_b_controlled/STAGE_B_0_FINDINGS.md"),
    ("Statistical routing (Bellitto, 20–22 Oct)", "Stage B.1: original CLI and independent indexes", "sandbox", "results/stage_b1/B1_FINDINGS.md"),
    ("Statistical routing (Bellitto, 20–22 Oct)", "Statistical replacement extension", "sandbox", "results/stage_b1/STATISTICAL_REPLACEMENT_FINDINGS.md"),
    ("Statistical routing (Bellitto, 20–22 Oct)", "Stage B.2: CLI training dose", "sandbox", "results/stage_b2/B2_FINDINGS.md"),
    ("Statistical routing (Bellitto, 20–22 Oct)", "Stage B conclusions", "sandbox", "results/STAGE_B_RESEARCH_CONCLUSIONS.md"),
    ("Statistical routing (Bellitto, 20–22 Oct)", "Stage C: three-seed confirmation", "sandbox", "results/stage_c/STAGE_C_CONCLUSIONS.md"),
    ("Statistical routing (Bellitto, 20–22 Oct)", "Stage D: router vs redistribution", "sandbox", "results/stage_d/STAGE_D_FINDINGS.md"),
    ("Statistical routing (Bellitto, 20–22 Oct)", "Stage E: matched IVF comparison (findings)", "sandbox", "results/stage_e/STAGE_E_FINDINGS.md"),
    ("Statistical routing (Bellitto, 20–22 Oct)", "Stage E conclusions", "sandbox", "results/stage_e/STAGE_E_CONCLUSIONS.md"),
    ("Statistical routing (Bellitto, 20–22 Oct)", "Stage F: arrival and query shift (findings)", "sandbox", "results/stage_f/STAGE_F_FINDINGS.md"),
    ("Statistical routing (Bellitto, 20–22 Oct)", "Stage F conclusions", "sandbox", "results/stage_f/STAGE_F_CONCLUSIONS.md"),
    ("Static LMI (Nov)", "Static LMI vs IVF routing ablation (Tiers 1–3B)", "file", "research/lmi/LMI_VS_IVF_ROUTING_ABLATION.md"),
    ("Static LMI (Nov)", "Filtered search probing study", "file", "research/lmi/filtering/FILTER_PROBING_REPORT.md"),
    ("Static LMI (Nov)", "Supervised routing: 1M results", "file", "research/lmi/supervised_routing/RESULTS_1M.md"),
    ("Static LMI (Nov)", "Supervised routing: final report", "file", "research/lmi/supervised_routing/FINAL_SCIENTIFIC_REPORT.md"),
    ("Dynamic index (Nov)", "Search optimisation results", "file", "research/dli/search_optimization/05_SEARCH_OPTIMIZATION_RESULTS.md"),
    ("Dynamic index (Nov)", "Release results", "file", "research/dli/search_optimization/07_RELEASE_RESULTS.md"),
    ("Dynamic index (Nov)", "Candidate selection (65K)", "file", "research/dli/selection_frontier/CANDIDATE_SELECTION_REPORT.md"),
    ("Dynamic index (Nov)", "H-10M thesis results", "file", "research/dli/selection_frontier/ten_million/THESIS_RESULTS_10M.md"),
    ("Dynamic index (Nov)", "H-10M analysis", "file", "research/dli/selection_frontier/TEN_MILLION_VECTOR_ANALYSIS.md"),
    ("Dynamic index (Nov)", "Quantization results", "file", "research/dli/unified_architecture/QUANTIZATION_RESULTS.md"),
    ("Dynamic index (Nov)", "Routing results", "file", "research/dli/unified_architecture/ROUTING_RESULTS.md"),
    ("Dynamic index (Nov)", "Concurrent workload", "file", "research/dli/concurrency/CONCURRENT_WORKLOAD_REPORT.md"),
    ("Emma path & Phase 3 (Nov)", "Emma path pilot (300K)", "file", "research/dli/emma_path/RESULTS_PILOT.md"),
    ("Emma path & Phase 3 (Nov)", "Emma path 10M", "file", "research/dli/emma_path/RESULTS_10M.md"),
    ("Emma path & Phase 3 (Nov)", "Multi-level diagnosis", "git", "research/dli-emma-path-20261120:research/dli/emma_path/MULTILEVEL_DIAGNOSIS.md"),
    ("Emma path & Phase 3 (Nov)", "Phase 3: deletes", "git", "research/dli-emma-path-20261120:research/dli/emma_path/RESULTS_PHASE3_DELETES.md"),
    ("Emma path & Phase 3 (Nov)", "Phase 3: shift", "git", "research/dli-emma-path-20261120:research/dli/emma_path/RESULTS_PHASE3_SHIFT.md"),
    ("Emma path & Phase 3 (Nov)", "Phase 3: Part B", "git", "research/dli-emma-path-20261120:research/dli/emma_path/RESULTS_PHASE3_PARTB.md"),
    ("Emma path & Phase 3 (Nov)", "Shift mechanism", "git", "research/dli-emma-path-20261120:research/dli/emma_path/SHIFT_MECHANISM.md"),
    ("DLI-best (Nov)", "Policy replay", "file", "research/dli/policy_replay/RESULTS_POLICY_REPLAY.md"),
    ("DLI-best (Nov)", "Allocation tie-break", "file", "research/dli/allocation_tiebreak/RESULTS_TIEBREAK.md"),
    ("DLI-best (Nov)", "DLI-best integration pilot", "file", "research/dli/dli_best/RESULTS_INTEGRATION_PILOT.md"),
    ("DLI-best (Nov)", "Static Qdrant vs DLI, pilot 1", "file", "research/dli/static_qdrant_vs_dli/PILOT_RESULTS.md"),
    ("DLI-best (Nov)", "Static Qdrant vs DLI, pilot 2", "file", "research/dli/static_qdrant_vs_dli/PILOT2_RESULTS.md"),
    ("DLI-best (Nov)", "CLI centroid control", "file", "research/dli/cli/RESULTS_CENTROID_CONTROL.md"),
    ("Final benchmark (Qdrant)", "Selection pilot W1", "file", "research/dli/final_benchmark/results/RESULTS_SELECTION_W1.md"),
    ("Final benchmark (Qdrant)", "Selection pilot W2–W3", "file", "research/dli/final_benchmark/results/RESULTS_SELECTION_STAGE2.md"),
    ("Final benchmark (Qdrant)", "Primary (W1–W5, two seeds)", "file", "research/dli/final_benchmark/results/RESULTS_PRIMARY.md"),
    ("Final benchmark (Qdrant)", "A8 CLI arms", "file", "research/dli/final_benchmark/results/RESULTS_A8_CLI.md"),
    ("Final benchmark (Qdrant)", "A9 cross-dataset", "file", "research/dli/final_benchmark/results/RESULTS_A9_CROSS_DATASET.md"),
    ("Final benchmark (Qdrant)", "A10.1 filtering", "file", "research/dli/final_benchmark/results/RESULTS_A10_FILTERING.md"),
    ("Final benchmark (Qdrant)", "A10.2 memory budget", "file", "research/dli/final_benchmark/results/RESULTS_A10_MEMORY.md"),
    ("Final benchmark (Qdrant)", "A10.3 multi-node [DLI-best latency being rerun since 22 Dec, do not cite it: A17]", "file", "research/dli/final_benchmark/results/RESULTS_A10_DISTRIBUTED.md"),
    ("Final benchmark (Qdrant)", "A11 production-path latency [DLI-best latency being rerun since 22 Dec, do not cite it: A17]", "file", "research/dli/final_benchmark/results/RESULTS_A11_LATENCY.md"),
    ("Final benchmark (Qdrant)", "A12 secondaries", "file", "research/dli/final_benchmark/results/RESULTS_A12_SECONDARIES.md"),
    ("Final benchmark (Qdrant)", "A13 scale at 100M (CLI and C-CLI invalid: A13.17)", "file", "research/dli/final_benchmark/results/RESULTS_A13_SCALE_100M.md"),
    ("Final benchmark (Qdrant)", "A14.1 A12 for CLI [DLI-best latency being rerun since 22 Dec, do not cite it: A17]", "file", "research/dli/final_benchmark/results/RESULTS_A14_1_A12_CLI.md"),
    ("Final benchmark (Qdrant)", "A14.2 memory for CLI", "file", "research/dli/final_benchmark/results/RESULTS_A14_2_MEMORY_CLI.md"),
    ("Final benchmark (Qdrant)", "A14.4 filtering for CLI", "file", "research/dli/final_benchmark/results/RESULTS_A14_4_FILTERING_CLI.md"),
    ("Final benchmark (Qdrant)", "A14.3 multi-node cluster for CLI [DLI-best latency being rerun since 22 Dec, do not cite it: A17]", "file", "research/dli/final_benchmark/results/RESULTS_A14_3_DISTRIBUTED_CLI.md"),
    ("Final benchmark (Qdrant)", "A16 snapshots and shard transfer", "file", "research/dli/final_benchmark/results/RESULTS_A16_SNAPSHOTS_TRANSFER.md"),
    ("Final benchmark (Qdrant)", "C1 census check", "file", "research/dli/final_benchmark/results/C1_CENSUS_CHECK.md"),
    ("Final benchmark (Qdrant)", "Comparison with prior FI MU theses", "file", "research/dli/final_benchmark/results/COMPARISON_WITH_PRIOR_THESES.md"),
    ("Integration (both engines)", "Integration status", "file", "research/INTEGRATION_STATUS.md"),
    ("Integration (both engines)", "Task 4.3 across engines (analysis, 11 Dec)", "file", "research/dli/final_benchmark/results/CROSS_ENGINE_TASK43.md"),
    ("Integration (both engines)", "PostgreSQL Task 4.3 independent checks (Qdrant side)", "file", "research/dli/final_benchmark/pg_task43_independent/README.md"),
    ("Integration (both engines)", "D-PG latency diagnostic (cross-cluster stall)", "file", "research/dli/final_benchmark/pg_task43_independent/DPG_LATENCY_DIAGNOSTIC_2026-12-09.md"),
    ("PostgreSQL", "Cross-engine synthesis (Q1–Q8)", "pg", "CROSS_ENGINE_SYNTHESIS.md"),
    ("PostgreSQL", "Static cross-engine comparability", "pg", "static/STATIC_CROSS_ENGINE_COMPARABILITY.md"),
    ("PostgreSQL", "Single-level DLI at 10.12M", "pg", "dli_10m/DLI_10M_RESULTS.md"),
    ("PostgreSQL", "Temporal DLI quality at 10.12M", "pg", "DLI_10M_QUALITY_RESULTS.md"),
    ("PostgreSQL", "R3 pilot", "pg", "r3_replication/R3_PILOT_RESULTS.md"),
    ("PostgreSQL", "R3 Insert-only", "pg", "R3_INSERT_ONLY_RESULTS.md"),
    ("PostgreSQL", "R3 Shift MQ", "pg", "R3_SHIFT_MQ_RESULTS.md"),
    ("PostgreSQL", "R3 Shift IDS/OOD", "pg", "r3_replication/R3_SHIFT_IDS_OOD_RESULTS.md"),
    ("PostgreSQL", "R3 Constant-R", "pg", "r3_replication/R3_CONSTANT_R_RESULTS.md"),
    ("PostgreSQL", "Shift topology replay", "pg", "r3_replication/DLI_SHIFT_TOPOLOGY_REPLAY.md"),
    ("PostgreSQL", "Imbalance trigger", "pg", "DLI_IMBALANCE_TRIGGER_RESULTS.md"),
    ("PostgreSQL", "Imbalance trigger interim cost", "pg", "trigger/DLI_TRIGGER_INTERIM_COST.md"),
    ("PostgreSQL", "DLI-best native pilot", "pg", "DLI_BEST_NATIVE_PILOT_RESULTS.md"),
    ("PostgreSQL", "Filter fixture", "pg", "FILTER_FIXTURE_PG_RESULTS.md"),
    ("PostgreSQL", "Q7 warm filtered latency", "pg", "Q7_WARM_FILTER_LATENCY.md"),
    ("PostgreSQL", "CLI replication", "pg", "cli/CLI_PG_REPLICATION_RESULTS.md"),
    ("PostgreSQL", "CLI cross-engine comparison", "pg", "cli/CLI_PG_CROSS_ENGINE_COMPARISON.md"),
    ("PostgreSQL", "CLI cross-engine addendum", "pg", "cli/CLI_PG_CROSS_ENGINE_ADDENDUM.md"),
    ("PostgreSQL Task 4.3", "F-PG filtering (91 comparisons agreed 11 Dec)", "pg", "task43/fpg/FPG_RESULTS.md"),
    ("PostgreSQL Task 4.3", "M-PG memory budget (released 9 Dec)", "pg", "task43/mpg/MPG_RESULTS.md"),
    ("PostgreSQL Task 4.3", "D-PG distribution (work released 9 Dec; latency 11 Dec, fallback)", "pg", "task43/dpg/DPG_RESULTS.md"),
    ("PostgreSQL Task 4.3", "Cross-engine table (PostgreSQL side)", "pg", "CROSS_ENGINE_TABLE.md"),
    ("PostgreSQL Task 4.3", "Training non-determinism diagnosis", "pg", "task43/TRAINING_NONDETERMINISM_2026-12-10.md"),
    ("PostgreSQL Task 4.3", "Crash, WAL and visibility engineering tests (local)", "pg", "ENGINEERING_CRASH_WAL_TESTS_2026-12-11.md"),
    ("PostgreSQL Task 4.3", "Physical replication and restore at 1M (A16-PG, complete 12 Dec)", "pg", "engineering/A16_PG_RESULTS.md"),
    ("PostgreSQL Task 4.3", "Crash injection at 1M (A15-PG, execution complete 14 Dec)", "pg", "engineering/A15_PG_RESULTS.md"),
    ("PostgreSQL Task 4.3", "F-PG W2 control cleanup limitation (13 Dec)", "pg", "task43/fpg/FPG_CONTROL_VACUUM_LIMITATION_2026-12-13.md"),
    ("PostgreSQL Task 4.3", "F-PG W2 matched cleanup (descriptive, released 15 Dec)", "pg", "task43/fpg/FPG_MATCHED_CLEANUP_RESULTS.md"),
    ("PostgreSQL Task 4.3", "M-PG used footprint (descriptive, released 15 Dec)", "pg", "task43/mpg/MPG_USED_FOOTPRINT_RESULTS.md"),
    ("PostgreSQL Task 4.3", "A12-PG secondary measures (descriptive, released 15 Dec)", "pg", "task43/A12_PG_RESULTS.md"),
    ("PostgreSQL Task 4.3", "A9-PG other datasets (120 comparisons agreed, released 16 Dec)", "pg", "task43/A9_PG_RESULTS.md"),
    ("PostgreSQL Task 4.3", "W3–W5-PG shift and heavy deletes (56 comparisons agreed, released 17 Dec)", "pg", "task43/W3_W5_PG_RESULTS.md"),
    ("PostgreSQL Task 4.3", "A14.3-PG distributed CLI and C-CLI (16 comparisons agreed, released 17 Dec)", "pg", "task43/A14_3_PG_RESULTS.md"),
    ("PostgreSQL Task 4.3", "Page reuse in E1 and DLI-best (agreed, released 17 Dec)", "pg", "task43/PAGE_REUSE_RESULTS.md"),
    ("PostgreSQL Task 4.3", "AG News and Llama follow-up (20 comparisons agreed, released 19 Dec)", "pg", "task43/METRICS_PG_RESULTS.md"),
]


LOCAL = [(re.compile(r"/mnt/c/Users/[^/\s`]+|[A-Z]:\\Users\\[^\\\s`]+"), "$WINHOME"),
         (re.compile(r"(?<![\w/])/home/[^/\s`]+"), "$HOME")]     # not /storage/<site>/home, which is the cluster


def without_local_paths(text):
    for pattern, placeholder in LOCAL:
        text = pattern.sub(lambda m: placeholder, text)
    return text


def read_source(kind, loc):
    text = read_verbatim(kind, loc)
    return None if text is None else without_local_paths(text)


def read_verbatim(kind, loc):
    if kind == "file":
        p = REPO / loc
        return p.read_text() if p.exists() else None
    if kind == "pg":
        p = PG_DOCS / loc
        return p.read_text() if p.exists() else None
    if kind in ("win", "sandbox"):
        p = (WIN if kind == "win" else SANDBOX) / loc
        return p.read_text(encoding="utf-8", errors="replace") if p.exists() else None
    r = subprocess.run(["git", "-C", str(REPO), "show", loc], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


def source_ref(kind, loc):
    return {"file": loc, "pg": f"PostgreSQL repo: docs/research/{loc}", "git": f"git {loc}",
            "win": f"Windows workspace: {loc}", "sandbox": f"Sandbox cli-stat-router: {loc}"}[kind]


def parse_tables(text):
    """Every markdown table with the heading it sits under: (heading, header cells, rows of cells)."""
    out, heading, lines = [], "", text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r"^(#{1,6})\s+(.*)", line)
        if m:
            heading = m.group(2).strip()
        if line.strip().startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|[\s:\-|]+\|\s*$", lines[i + 1]):
            cells = lambda s: [c.strip() for c in s.strip().strip("|").split("|")]
            header = cells(line)
            rows = []
            j = i + 2
            while j < len(lines) and lines[j].strip().startswith("|"):
                rows.append(cells(lines[j]))
                j += 1
            out.append((heading, header, rows))
            i = j
            continue
        i += 1
    return out


# --------------------------------------------------------------------------------------------------------------
# Curated tables: (caption, header, rows, source). Every value is copied from the source named.
# --------------------------------------------------------------------------------------------------------------
J = lambda part: f"{JOURNAL} {part}"
CURATED = []


def table(section, caption, header, rows, source, note=None):
    CURATED.append({"section": section, "caption": caption, "header": header, "rows": rows, "source": source,
                    "note": note})


S1 = "static"
table(S1, "Phase F–F.4 (99,780 LAION CLIP-768, cosine, k = 10, 64 buckets): MLP router against centroid routing",
      ["Measurement", "Centroid (IVF) control", "MLP router", "Note"],
      [["Candidates at nprobe 4 (Phase F, 30 epochs): recall 0.8975 centroid / 0.9015 MLP", "10,197", "14,504", "+42%; 24 of 64 MLP buckets empty"],
       ["Median latency at nprobe 4 (Phase F; HNSW ef 16: 0.16 ms at recall 0.9000)", "3.53 ms", "4.91 ms", "component harness, not HTTP"],
       ["Candidates near 0.90 (F.2, 4,096-sample / 60-epoch models)", "10,231.49", "9,372.16–9,565.69", "training accuracy of the 30-epoch baseline 71.73%"],
       ["Candidates saved at 0.90 / 0.95 (F.3, frozen, test panel)", "—", "9.61–10.02% / 4.25–4.50%", "1 of 3 models passed both gates at 0.90; 3 of 3 at 0.95"],
       ["Recall@10 at 4 probes (F.4)", "oracle 0.9803", "0.8822", "headroom 0.0981 [0.0883, 0.1081]; retrieval-target MLP 0.9071"]],
      "docs/lmi-phase-f.md, lmi-phase-f2.md, lmi-phase-f3.md, lmi-phase-f4.md (tag archive/thesis/lmi-integration); checked against the originals 9 Dec")
table(S1, "Phase G (SISAP 2023 subset, 10,120,191 vectors, B = 3,162): coverage at the same postings",
      ["nprobe", "Oracle coverage", "Router coverage"],
      [["1", "0.6641884", "0.5592886"], ["2", "0.8343487", "0.7100902"], ["4", "0.9493988", "0.8188577"],
       ["8", "0.9988277", "0.8924349"], ["16", "1.0000000", "0.9395190"], ["32", "1.0000000", "0.9684770"]],
      "docs/lmi-phase-g.md and docs/lmi-sisap2023.md (tag archive/thesis/lmi-integration); checked against the originals 9 Dec",
      "Router column = candidate-gold coverage, not returned recall. Accepted build (5 Oct): mean Recall@10 0.8153 at "
      "17,667 candidates per query; HTTP p50 13.30 ms, p95 170.99 ms. Decision G1: router-limited (mean oracle–router "
      "gap 0.1305 against a partition ceiling loss of 0.0506).")
table(S1, "SISAP23 matched campaign, Qdrant 1.19.2, 10.12M (accepted 3 Nov): methods at recall ≥ 0.95",
      ["Method", "Median latency (ms)", "Recall@10 (panel)", "Index-only bytes", "Build time (s)"],
      [["LMI, nprobe 30", "36.879", "0.9600", "48.570 MB", "1,988.8"],
       ["HNSW-A (m 16, ef_c 100), ef 256", "1.379", "0.9578", "515.828 MB", "6,910.9"],
       ["HNSW-B (m 32, ef_c 200), ef 128", "1.339", "0.9570", "702.166 MB", "22,882.9"],
       ["Plain (exhaustive)", "563.645", "0.9965", "—", "—"]],
      "STATIC_LMI_RESEARCH_REPORT.md (Windows Progress_Ladder; accepted analysis manifest final-scientific-analysis-20261103); checked 9 Dec",
      "LMI at nprobe 30: about 117,212 candidates (1.158% of the corpus), routing 3.138 ms and candidate scoring 33.412 ms "
      "on average. HNSW is about 26.7× (A) and 27.5× (B) lower in median latency at these points; LMI uses 10.6–14.5× less "
      "index-only space. Build times are source-defined construction phases, not a controlled total-cost comparison.")
table(S1, "Static LMI against IVF on the same partition (Tiers 1–3B, 18–19 Nov)",
      ["Measurement", "Value"],
      [["Centroid / MLP work ratio, fixed partition (Tier 1, B = 64…4,096)", "0.555–0.995 (MLP never better)"],
       ["MLP train accuracy", "0.997–1.000 (memorises its sample)"],
       ["Tier 3A native 10M, locked R@10 ≈ 0.95: IVF candidates / LMI", "0.551×"],
       ["Tier 3A: IVF p50 / LMI p50", "0.588×"],
       ["Tier 3A: HNSW p50 against the learned index", "1.30 ms against 20.5 ms (≈16×), 20× throughput at 16 threads"],
       ["Tier 3B: IVF-8192, nprobe 20", "R@10 0.946 in 12.4 ms (0.49× candidates, 0.44× p50 of IVF-3162)"],
       ["Tier 3B: HNSW ef 160", "R@10 0.952 in 0.95 ms"]],
      J("Part IX") + "; research/lmi/LMI_VS_IVF_ROUTING_ABLATION.md")
table(S1, "Filtered search (SISAP23 300K, 19 Nov) and supervised routing (1M, 19–20 Nov)",
      ["Study", "Result"],
      [["Baseline B0 (nprobe 16)", "routed 12–38× faster than exact; IVF R@10 0.953 → 0.874 from s = 1 to 3%"],
       ["Recall-calibrated policies R1/R2", "mean R@10 ≥ 0.94 at every selectivity, at 1.8–6× B0's latency"],
       ["Cost-only policy at s = 0.01", "recall 0.66 (exact gives 1.0 in 0.33 ms)"],
       ["Adoption criterion", "not met: B0 stays the default"],
       ["Supervised routing, best router A4occ", "−1.1% candidates at native matched 0.95 (gate: ≥ 10%); no 10M job"]],
      J("Parts X–XI") + "; research/lmi/filtering/FILTER_PROBING_REPORT.md; research/lmi/supervised_routing/")

table("compare", "Same question across studies: does a learned (MLP) router beat centroid-style routing?",
      ["Study", "Setting", "MLP-routed arm", "Centroid / statistical arm", "Source"],
      [["Phase F (26 Sep)", "Qdrant, 100K, 64 buckets, nprobe 4", "14,504 candidates (recall 0.9015)", "centroid 10,197 (0.8975)", "docs/lmi-phase-f.md"],
       ["Static ablation (18–19 Nov)", "Qdrant, 1M–10M, fixed partition", "never better", "centroid/MLP work 0.555–0.995", "LMI_VS_IVF_ROUTING_ABLATION.md"],
       ["Bellitto Stage C (21 Oct)", "Python sandbox, 300K, 3 seeds, insertion-only, nominal 2K", "original CLI .646 recall@30", "statistical CLI-style .828; IVF .772", "Sandbox stage_c/STAGE_C_CONCLUSIONS.md"],
       ["A8 (1 Dec)", "Qdrant, 1M, 12 cells", "CLI", "C-CLI better in all 12 cells (R 0.34–0.60)", "RESULTS_A8_CLI.md"],
       ["A11 (5 Dec)", "Qdrant production path, 1M", "CLI 30.26 / 14.27 ms (W1 / W2)", "C-CLI 10.01 / 7.89 ms", "RESULTS_A11_LATENCY.md"],
       ["PostgreSQL CLI replication", "PostgreSQL, 1M plans", "CLI", "C-CLI / CLI work 0.392–0.610", "PG cli/CLI_PG_REPLICATION_RESULTS.md"]],
      "see each row",
      "Across engines, scales and implementations the centroid-style or statistical router matched or beat the MLP router; "
      "no study found a robust MLP advantage. Bellitto's sandbox measures recall at a nominal candidate budget, not W@0.90.")

S2 = "dynamic"
table(S2, "The dynamic index against a static LMI over the same data (Qdrant, R@30 = 0.90 unless stated)",
      ["Study", "Scale", "Dynamic arm", "Static / reference", "Reading"],
      [["First DLI run (16 Nov)", "300K", "R@10 0.7625, p50 6.9 ms", "R@10 0.7962, p50 4.4 ms", "−3.4 pp, +58% p50; not recall-matched"],
       ["H-10M (job 25677858)", "10M", "DLI-slot 305K; proportional 285K scored vectors", "static 166K", "static needs 45% less (CI 32–51%)"],
       ["Emma path (job 25827532)", "10M", "E1 82K; G0 296K", "static, 11,100 buckets: E1 needs 2.4×", "H1 −72.4% [67.5, 77.8] vs G0"]],
      J("Parts VIII, XIII") + "; research/dli/emma_path/RESULTS_10M.md")
table(S2, "Phase 3 at 1M (frozen preregistration, seed 20261121): deletes, shift and Part B",
      ["Hypothesis", "Contrast", "Result [95% CI]", "Outcome"],
      [["H6 (Constant-R)", "E1V − E1, Δ R@30", "+1.20 pp [1.15, 1.24]", "supported"],
       ["H6b (Medium-R)", "E1G − E1", "+0.11 pp [0.08, 0.15]", "not supported"],
       ["H7 (Medium-O)", "E1G − E1", "+0.04 pp [0.03, 0.04]", "equivalent (TOST ±1 pp)"],
       ["H5 (Shift MQ)", "E1R − E1", "+11.44 pp [11.20, 11.68]", "supported"],
       ["H12 (Shift MQ, descriptive)", "E1C − E1", "+3.32 pp [3.15, 3.49]", "descriptive"],
       ["H9 (insert-only)", "W@0.90 ratio E1C / E1", "0.841 [0.831, 0.852]", "not supported (bar ≤ 0.80)"],
       ["H10 (insert-only)", "W@0.90 ratio E1L / E1", "0.929 [0.921, 0.936]", "not supported (bar ≤ 0.90)"],
       ["E1CL (descriptive)", "W@0.90 ratio", "0.799 [0.789, 0.810]", "descriptive"]],
      J("Part XIV") + "; RESULTS_PHASE3_{DELETES,SHIFT,PARTB}.md (branch research/dli-emma-path-20261120)")
table(S2, "Policy replay and tie-break: allocation policies on the Phase 3 snapshots",
      ["Workload / panel", "R = W(proportional) / W(mdn_code) [95% CI]", "Decision"],
      [["Insert-only", "0.908 [0.900, 0.915]", "proportional better"],
       ["Constant-R", "0.784 [0.776, 0.792]", "proportional better"],
       ["Shift mq", "1.023 [1.015, 1.031]", "equivalent (±5%)"],
       ["Shift ids", "0.887 [0.874, 0.901]", "proportional better"],
       ["Shift ood", "0.693 [0.688, 0.700]", "proportional better"],
       ["Tie-break: calibrated / proportional on DLI-best's topology", "1.0375 [1.027, 1.047]", "equivalent: proportional kept"]],
      J("Part XV") + "; research/dli/policy_replay/RESULTS_POLICY_REPLAY.md; research/dli/allocation_tiebreak/RESULTS_TIEBREAK.md")
table(S2, "Static Qdrant LMI against the DLI, pilot 2 (validation panels, not accepted): W_D / W_S",
      ["Workload", "against S1 (1 segment, 1,000 buckets)", "against SG (granularity-matched)"],
      [["W1", "4.25", "2.31"], ["W2", "2.88", "2.33"], ["W3", "6.13", "0.79"], ["W4", "7.91", "0.96"]],
      J("Part XV") + "; research/dli/static_qdrant_vs_dli/PILOT2_RESULTS.md",
      "Partition granularity explains the S-versus-D gap; no clean lifecycle effect either way.")

S3 = "final"
table(S3, "Final benchmark, primary: Family A, R = W@0.90(DLI-best) / W@0.90(E1)",
      ["Workload / panel", "Seed 20261201", "Seed 20261205", "Decision"],
      [["W1 test", "0.774 [0.766, 0.783]", "0.775 [0.767, 0.784]", "supported; seed 2 re-runs the same plan"],
       ["W2 test", "0.650 [0.643, 0.658]", "0.648 [0.641, 0.656]", "supported, replicated"],
       ["W3 mq", "0.933 [0.924, 0.941]", "0.835 [0.826, 0.843]", "split"],
       ["W3 ids", "0.890 [0.882, 0.898]", "0.733 [0.725, 0.742]", "supported, replicated"],
       ["W3 ood", "0.843 [0.836, 0.852]", "0.653 [0.648, 0.659]", "supported, replicated"],
       ["W4 test (10% deletes)", "0.796 [0.786, 0.807]", "—", "supported (single seed)"],
       ["W5 test (50% deletes)", "0.826 [0.817, 0.837]", "—", "supported (single seed)"]],
      "research/dli/final_benchmark/results/RESULTS_PRIMARY.md §1")
table(S3, "A10.2 memory budget and A14.2 (CLI arms): warm p50 latency (ms) at memory budget B + f·F",
      ["Arm", "f = 1.0", "f = 0.5", "f = 0.25", "Source"],
      [["HNSW", "0.68", "7.97", "9.56", "RESULTS_A10_MEMORY.md"],
       ["S-LMI4", "2.55", "42.4", "57.5", "RESULTS_A10_MEMORY.md"],
       ["DLI-best", "5.85", "731.1", "1,120.1", "RESULTS_A10_MEMORY.md"],
       ["C-CLI", "15.96", "269.98", "542.86", "RESULTS_A14_2_MEMORY_CLI.md"],
       ["CLI", "424.11", "698.71", "1,284.58", "RESULTS_A14_2_MEMORY_CLI.md (does not fit B + F even at f = 1.0)"]],
      "research/dli/final_benchmark/results/RESULTS_A10_MEMORY.md, RESULTS_A14_2_MEMORY_CLI.md")
table(S3, "A10.3 multi-node Qdrant cluster (1M W1, test panel): per arm, mean over batches 1–20 at W@0.90",
      ["Arm", "S (nodes)", "Work (vectors scored, all shards)", "Latency (ms, client median)"],
      [["DLI-best", "1", "16,830", "33.2 (being rerun, do not cite: A17)"], ["DLI-best", "2", "36,870", "36.2 (being rerun, do not cite: A17)"], ["DLI-best", "4", "43,130", "21.5 (being rerun, do not cite: A17)"],
       ["HNSW", "1", "8,354 (upper bound)", "3.31"], ["HNSW", "2", "16,350 (upper bound)", "3.61"],
       ["HNSW", "4", "26,890 (upper bound)", "3.62"]],
      "research/dli/final_benchmark/results/RESULTS_A10_DISTRIBUTED.md §2")
table(S3, "A14.3 CLI arms on the multi-node cluster (1M W1): Family D-CLI, R [95% CI] and decision",
      ["Comparison", "Work", "Latency"],
      [["CLI S = 2 / S = 1", "1.405 [1.384, 1.428] worse", "0.771 [0.769, 0.773] better"],
       ["CLI S = 4 / S = 1", "2.015 [1.983, 2.052] worse", "0.576 [0.575, 0.578] better"],
       ["C-CLI S = 2 / S = 1", "1.523 [1.505, 1.543] worse", "0.824 [0.822, 0.826] better"],
       ["C-CLI S = 4 / S = 1", "2.466 [2.429, 2.495] worse", "0.795 [0.793, 0.797] better"],
       ["CLI / HNSW at S = 2", "0.999 [0.978, 1.022] not decidable (upper bound)", "7.150 [7.136, 7.165] worse"],
       ["CLI / HNSW at S = 4", "0.871 [0.854, 0.892] not decidable (upper bound)", "5.320 [5.302, 5.335] worse"],
       ["C-CLI / HNSW at S = 2", "0.455 [0.447, 0.464] not decidable (upper bound)", "3.717 [3.709, 3.727] worse"],
       ["C-CLI / HNSW at S = 4", "0.448 [0.440, 0.455] not decidable (upper bound)", "3.574 [3.561, 3.584] worse"]],
      "research/dli/final_benchmark/results/RESULTS_A14_3_DISTRIBUTED_CLI.md (released 9 Dec, two analyzers)")
table(S3, "A11 production path (Collection::search, 1M): mean latency and W@0.90 per arm",
      ["Workload", "Arm", "Mean latency (ms)", "Mean W@0.90 (scored vectors)"],
      [["W1", "HNSW", "0.652", "not recorded"], ["W1", "C-CLI", "10.01", "4,880"], ["W1", "DLI-best", "26.21 (being rerun, do not cite: A17)", "16,829"],
       ["W1", "CLI", "30.26", "12,172"], ["W2", "HNSW", "0.657", "not recorded"], ["W2", "C-CLI", "7.89", "3,433"],
       ["W2", "DLI-best", "8.75 (being rerun, do not cite: A17)", "7,339"], ["W2", "CLI", "14.27", "5,732"]],
      "research/dli/final_benchmark/results/RESULTS_A11_LATENCY.md")

S4 = "compare"
table(S4, "Same experiment, same dataset (LAION 1M, W1 insert-only): DLI-best and E1 across studies",
      ["Study", "Quantity", "Value", "Source"],
      [["Primary (seed 20261201)", "R(DLI-best / E1)", "0.774 [0.766, 0.783]", "RESULTS_PRIMARY.md"],
       ["Primary (seed 20261205, same plan)", "R(DLI-best / E1)", "0.775 [0.767, 0.784]", "RESULTS_PRIMARY.md"],
       ["A10.1 filtering, s = 1 control", "R(DLI-best / E1)", "0.775", "RESULTS_A10_FILTERING.md"],
       ["Primary", "DLI-best W@0.90 (in-process)", "16,829", "A10.3 results, §2"],
       ["A10.3 cluster, S = 1 (server path)", "DLI-best work at W@0.90", "16,830", "RESULTS_A10_DISTRIBUTED.md"],
       ["A11 production path", "DLI-best mean W@0.90", "16,829", "RESULTS_A11_LATENCY.md"],
       ["Primary W2 / A10.1 s = 1 control (W2)", "R(DLI-best / E1)", "0.650 / 0.638", "RESULTS_A10_FILTERING.md"]],
      "research/dli/final_benchmark/results/",
      "The same quantity measured by independent runs and paths agrees to the fourth digit; W1's two seeds are one plan.")
table(S4, "Same scope: how much faster HNSW is than a learned index, across studies (each at its own recall target)",
      ["Study", "Engine, scale", "Learned arm", "HNSW", "Source"],
      [["SISAP23 matched (Nov 3)", "Qdrant 1.19, 10.12M, R@10 ≥ 0.95", "LMI 36.879 ms", "1.379 / 1.339 ms (≈27×)", "STATIC_LMI_RESEARCH_REPORT.md"],
       ["Static ablation Tier 3A", "Qdrant 1.20, 10M, R@10 ≈ 0.95", "20.5 ms", "1.30 ms (≈16×)", J("Part IX")],
       ["Static ablation Tier 3B", "Qdrant 1.20, 10M", "IVF-8192 12.4 ms (R 0.946)", "0.95 ms (R 0.952)", J("Part IX")],
       ["Static 10M (PostgreSQL)", "PostgreSQL + pgvector, 10M, equal recall", "LMI 188 ms (median)", "11.8 ms (≈16×)", J("Part XIII")],
       ["A10.2 in memory (f = 1)", "Qdrant, 1M W1 end", "DLI-best 5.85 ms", "0.68 ms", "RESULTS_A10_MEMORY.md"],
       ["A10.3 cluster", "Qdrant, 1M, S = 1/2/4", "DLI-best 33.2 / 36.2 / 21.5 ms (being rerun, do not cite: A17)", "3.31 / 3.61 / 3.62 ms", "RESULTS_A10_DISTRIBUTED.md"],
       ["A11 production path", "Qdrant, 1M", "CLI and C-CLI (DLI-best is being rerun: A17)", "12–46× faster (≈0.65 ms)", "RESULTS_A11_LATENCY.md"],
       ["R3 Insert-only (same node)", "PostgreSQL, 1M", "E1 31.651 ms", "10.474 ms (small HNSW)", "PG R3_INSERT_ONLY_RESULTS.md"]],
      "see each row")

S5 = "engines"
table(S5, "Qdrant and PostgreSQL side by side: the questions both engines answered on the same plans",
      ["Question", "PostgreSQL", "Qdrant", "Reading", "Source"],
      [["Q1 multi-level penalty at 10.12M: E1 / static work", "2.35 [1.88, 3.19]", "2.40 [2.03, 2.79]", "reproduces: algorithmic", "PG DLI_10M_QUALITY_RESULTS.md; CROSS_ENGINE_SYNTHESIS.md"],
       ["Q1 E1 scored vectors at 0.90 (10.12M)", "79,889", "81,580 (static 34,023)", "", "CROSS_ENGINE_SYNTHESIS.md Q1"],
       ["Q2 retraining under drift (Shift MQ, at 50K)", "+10.31 pp [10.05, 10.57]", "+11.44 pp", "both support retraining", "CROSS_ENGINE_SYNTHESIS.md"],
       ["Shift IDS, retraining gain (descriptive)", "+7.36 pp [7.15, 7.56]", "+7.28 pp [7.09, 7.47]", "same direction", "CROSS_ENGINE_SYNTHESIS.md"],
       ["Shift OOD, retraining gain (descriptive)", "+7.15 pp [6.95, 7.36]", "+8.54 pp [8.32, 8.76]", "same direction", "CROSS_ENGINE_SYNTHESIS.md"],
       ["Q3 Insert-only, E1 W@0.90 (1M)", "28,582", "29,102", "all 21 snapshots within ±2 pp", "PG R3_INSERT_ONLY_RESULTS.md"],
       ["Q3 Constant-R, E1 mean R@30 at 50K", "0.978854", "0.979619", "Δ −0.000765 [−0.001305, −0.000224]; descriptive", "PG r3_replication/R3_CONSTANT_R_RESULTS.md"],
       ["Q3 Constant-R, E1 vectors scored", "35,341", "35,334", "", "DEVELOPMENT_JOURNAL.md Part XXI"],
       ["Q4 snapshot parity, batch 11 gap", "22.50 → 0.21 pp under matched topology", "shared routers: ≤ 0.1 pp", "publication timing", "CROSS_ENGINE_SYNTHESIS.md"],
       ["Q5 imbalance trigger: share of E1R's gain recovered", "39.4%", "21.3%", "50% rule unmet in both", "CROSS_ENGINE_SYNTHESIS.md"],
       ["Q8 DLI-best / E1 work, validation pilots", "0.9014 / 0.8815 / 0.7788 / 0.7066 (Insert-only / Shift MQ / IDS / OOD)", "0.614–0.909", "same direction", "PG DLI_BEST_NATIVE_PILOT_RESULTS.md"],
       ["CLI: C-CLI / CLI work (seed 20261201 plans)", "0.392 (W1) … 0.610 (W2)", "C-CLI better than CLI in all 12 A8 cells", "same direction", "PG cli/CLI_PG_REPLICATION_RESULTS.md; RESULTS_A8_CLI.md"],
       ["CLI: CLI-I / CLI work, W3 ids / mq", "0.728 / 0.862", "CLI-I lowers work in Shift MQ and IDS", "same direction", "PG cli/CLI_PG_CROSS_ENGINE_COMPARISON.md"],
       ["Static router (10.12M)", "bit-identical to Qdrant's accepted router (max |Δ| = 0 on 128 probes)", "—", "paired archive came from another training", "DEVELOPMENT_JOURNAL.md Part XXI"]],
      "PostgreSQL repo docs/research/CROSS_ENGINE_SYNTHESIS.md (released results, 7 Dec)")

table(S5, "Task 4.3 filtering, DLI-best / E1 total work (F-A rule): Qdrant A10.1 beside PostgreSQL F-PG-A",
      ["Cell", "Qdrant R [95% CI]", "Qdrant", "PostgreSQL R [95% CI]", "PostgreSQL"],
      [["W1, s = 1", "0.775 [0.767, 0.784]", "supported", "0.803 [0.795, 0.813]", "supported"],
       ["W1, 0.3", "0.596 [0.590, 0.604]", "supported", "0.757 [0.750, 0.766]", "supported"],
       ["W1, 0.1", "0.785 [0.761, 0.810]", "supported", "0.735 [0.727, 0.742]", "supported"],
       ["W1, 0.03", "0.990 [0.979, 1.000]", "not supported", "0.754 [0.748, 0.760]", "supported"],
       ["W1, 0.01", "1.002 [1.000, 1.004]", "not decidable (upper bound)", "0.792 [0.786, 0.798]", "supported"],
       ["W1, 0.003", "1.011 [1.009, 1.012]", "not decidable (upper bound)", "0.872 [0.867, 0.878]", "supported"],
       ["W2, s = 1", "0.638 [0.631, 0.647]", "supported", "0.686 [0.680, 0.695]", "supported"],
       ["W2, 0.3", "0.475 [0.470, 0.481]", "supported", "0.637 [0.632, 0.644]", "supported"],
       ["W2, 0.1", "0.822 [0.813, 0.831]", "supported", "0.635 [0.632, 0.640]", "supported"],
       ["W2, 0.03", "0.989 [0.987, 0.990]", "not supported", "0.729 [0.724, 0.734]", "supported"],
       ["W2, 0.01", "1.058 [1.056, 1.059]", "not decidable (upper bound)", "0.860 [0.857, 0.862]", "supported"]],
      "RESULTS_A10_FILTERING.md §1; PG task43/fpg/FPG_RESULTS.md §1 (agreed 10 Dec); analysis CROSS_ENGINE_TASK43.md §1.1",
      "Same filter and gold in both engines. At s ≥ 0.1 both support the claim (6 of 6 cells). Below, Qdrant switches "
      "to an exact filtered plan whose cost does not depend on routing (arms converge), while PostgreSQL's declared "
      "fixed raw cap L keeps routing through the learned index (DLI-best stays 13–27% cheaper): a filter-policy "
      "difference, not an index difference. PostgreSQL E1/DLI-best cells pool several training realisations.")
table(S5, "Task 4.3 filtering, CLI arms / DLI-best total work: Qdrant A14.4 (F-CLI) beside PostgreSQL F-PG-CLI",
      ["Cell", "Qdrant C-CLI", "PostgreSQL C-CLI", "Qdrant CLI", "PostgreSQL CLI"],
      [["W1, s = 1", "0.290 better", "0.310 better", "0.723 better", "0.696 better"],
       ["W1, 0.3", "0.323 better", "0.322 better", "0.792 better", "0.763 better"],
       ["W1, 0.1", "0.237 better", "0.386 better", "0.563 better", "0.837 better"],
       ["W1, 0.03", "0.430 better", "0.465 better", "1.047 inconclusive", "0.982 equivalent"],
       ["W1, 0.01", "0.982 not decidable", "0.531 better", "1.020 not decidable", "1.087 worse"],
       ["W1, 0.003", "1.098 not decidable", "0.578 better", "1.098 not decidable", "1.092 worse"],
       ["W2, s = 1", "0.468 better", "0.509 better", "0.781 better", "0.789 better"],
       ["W2, 0.3", "0.508 better", "0.496 better", "0.799 better", "0.829 better"],
       ["W2, 0.1", "0.372 better", "0.568 better", "0.970 equivalent", "0.855 better"],
       ["W2, 0.03", "0.968 equivalent", "0.637 better", "0.997 equivalent", "0.972 equivalent"],
       ["W2, 0.01", "1.035 not decidable", "0.701 better", "1.035 not decidable", "0.960 equivalent"]],
      "RESULTS_A14_4_FILTERING_CLI.md §1; PG task43/fpg/FPG_RESULTS.md §4; CROSS_ENGINE_TASK43.md §1.2",
      "At s = 1 and 0.3 the two independent CLI implementations agree closely (C-CLI 0.29–0.51, CLI 0.70–0.83). "
      "C-CLI needs less work than CLI in 20 of 22 cells; the two Qdrant ties are cells where both take the exact plan.")
table(S5, "Task 4.3 distribution, work ratios: Qdrant A10.3 beside PostgreSQL D-PG (1M W1, S = 1, 2, 4)",
      ["Work ratio", "Qdrant A10.3", "PostgreSQL D-PG"],
      [["DLI-best S = 2 / S = 1", "2.19 [2.16, 2.23] worse", "2.183 [2.152, 2.217] worse"],
       ["DLI-best S = 4 / S = 1", "2.56 [2.53, 2.60] worse", "2.555 [2.518, 2.592] worse"],
       ["HNSW S = 2 / S = 1", "1.958 [1.956, 1.959] not decidable (upper bound)", "1.954 [1.947, 1.959] not decidable (upper bound)"],
       ["HNSW S = 4 / S = 1", "3.219 [3.216, 3.221] not decidable (upper bound)", "3.761 [3.746, 3.770] not decidable (upper bound)"],
       ["DLI-best / HNSW, S = 2", "2.25 [2.22, 2.29] worse", "27.211 [26.832, 27.624] worse"],
       ["DLI-best / HNSW, S = 4", "1.60 [1.58, 1.62] worse", "16.547 [16.355, 16.747] worse"],
       ["Latency, DLI-best S = 2 / S = 1 (within each engine)", "1.091 [1.086, 1.095] worse", "3.677 worse (original, cross-cluster stall); single-cluster rerun 1.166 [1.161, 1.171], descriptive"],
       ["Latency, DLI-best S = 4 / S = 1 (within each engine)", "0.647 [0.644, 0.650] better", "4.163 worse (original); rerun 1.207 [1.203, 1.211], descriptive"],
       ["Latency, DLI-best / HNSW, S = 2 / S = 4", "10.04 / 5.93 worse (being rerun, do not cite: A17)", "1.388 / 0.886 (original, stall-confounded); rerun 5.605 / 4.588, descriptive"]],
      "RESULTS_A10_DISTRIBUTED.md §1; PG task43/dpg/DPG_RESULTS.md §1, §2, §2b (work released 9 Dec; latency 11 Dec under the fallback; rerun agreed 11 Dec); CROSS_ENGINE_TASK43.md §3",
      "DLI-best's work grows by the same factor in both engines (overlapping intervals). DLI-best/HNSW differs by an order "
      "of magnitude because every Qdrant HNSW shard keeps an unindexed plain segment scanned in full (A10.3 §2); "
      "pgvector's HNSW has none. Latency is read within each engine only. PostgreSQL's confirmatory latency cells are the "
      "original runs under the preregistered fallback (cross-cluster stall of 37–67 ms; several point estimates fall outside "
      "their own intervals); the single-cluster rerun (round trips 0.65–2.81 ms) is a descriptive sensitivity analysis, "
      "agreed by both analyzers: without the stall, sharding barely slows DLI-best (1.17× at S = 2, 1.21× at S = 4).")
def a143(c):
    d = c["decision"]
    return f'{c["R"]:.3f} [{c["ci95"][0]:.3f}, {c["ci95"][1]:.3f}] ' + {"undecidable": "not decidable"}.get(d, d)


A143_ARM = {"CLI": "cli", "C-CLI": "ccli", "HNSW": "hnsw"}
A143P = {(c["X"], c["S_X"], c["Y"], c["S_Y"], c["metric"]): c for c in json.loads(
    (FB / "pg_task43_independent/outputs-20261217/A14_3_PG_independent.json").read_text())["comparisons"]}
A143Q = {(c["X"], c["Y"], c["metric"]): c for c in json.loads((FB / "derived/a14_3.json").read_text())["comparisons"]}
table(S5, "Distributed CLI arms (1M W1, Family D-CLI): Qdrant A14.3 beside PostgreSQL A14.3-PG",
      ["Comparison", "Work, Qdrant", "Work, PostgreSQL", "Latency, Qdrant", "Latency, PostgreSQL"],
      [[f"{x} S={s} / {y} S={t}"] + [f(m) for m in ("work", "latency") for f in (
          lambda m: a143(A143Q[f"{x} S={s}", f"{y} S={t}", m]), lambda m: a143(A143P[A143_ARM[x], s, A143_ARM[y], t, m]))]
       for x, y, s, t in [(a, a, s, 1) for a in ("CLI", "C-CLI") for s in (2, 4)] + [(a, "HNSW", s, s) for a in ("CLI", "C-CLI") for s in (2, 4)]],
      "RESULTS_A14_3_DISTRIBUTED_CLI.md §1 (derived/a14_3.json); PG task43/A14_3_PG_RESULTS.md (released 17 Dec; "
      "pg_task43_independent/outputs-20261217/A14_3_PG_independent.json, agreed with PostgreSQL's a14.3.json)",
      "Read latency within each engine only. All eight scaling decisions match. Against HNSW, Qdrant's work rows are not decidable "
      "because its HNSW work is an upper bound and includes an unindexed tail. C-CLI is exploratory. The second analyzer's first PostgreSQL "
      "output used server time at S = 1 and was corrected after the comparison (four latency ratios, no decision).")
REUSE = json.loads((FB / "pg_task43_independent/outputs-20261217/REUSE_PG_independent.json").read_text())
table(S5, "Page reuse in PostgreSQL (ArXiv 1M): index size and latency with reuse on against off",
      ["Cell", "Index off → on, GB", "Latency on / off [95% CI]", "Reuse second / first", "Rule"],
      [[f'{c["workload"]} {"E1" if c["arm"] == "e1" else "DLI-best"}',
        f'{c["orders"]["off-on"]["index_bytes"]["off"] / 1e9:.2f} → {c["orders"]["off-on"]["index_bytes"]["on"] / 1e9:.2f}',
        f'{c["latency_ratio"]:.3f} [{c["ci95"][0]:.3f}, {c["ci95"][1]:.3f}]',
        f'{c["orders"]["off-on"]["latency_ratio"]:.3f} / {c["orders"]["on-off"]["latency_ratio"]:.3f}', c["decision"]] for c in REUSE["b1"]],
      "PG task43/PAGE_REUSE_RESULTS.md (released 17 Dec; pg_task43_independent/outputs-20261217/REUSE_PG_independent.json, agreed with reuse.json)",
      "Answers, recall and work are identical in all 48,000 row pairs. The interval resamples queries only; on W2 DLI-best the two run "
      "orders differ by more than it shows. W2 DLI-best ran on a fixed build.")


def a9_engines():
    """A9 (Qdrant) beside A9-PG: rows read from the two released analysis outputs, the five cosine datasets."""
    q = json.loads((FB / "derived/primary_A9.json").read_text())["comparisons"]
    p = json.loads((FB / "pg_task43_independent/outputs-20261216/A9_PG_independent.json").read_text())["comparisons"]
    arm = {"DLI-best": "dli_best", "E1": "e1", "HNSW": "hnsw", "S-LMI4": "slmi4", "CLI": "cli", "C-CLI": "ccli"}
    out = {}
    for c in q:
        if c.get("variant") == "primary" and c["X"] in arm and c["Y"] in arm:
            out[("Q", c["dataset"].split("-")[0], c["workload"], c["X"], c["Y"], c["metric"])] = c
    back = {v: k for k, v in arm.items()}
    for c in p:
        out[("P", c["dataset"].split("-")[0], c["workload"], back[c["X"]], back[c["Y"]], c["metric"])] = c
    return out


A9X = a9_engines()
A9_CELLS = [(lab, ds, wl) for wl in ("W1", "W2") for lab, ds in (("ArXiv", "arxiv"), ("COCO", "coco"), ("DreaMS", "dreams"),
                                                                 ("ImageNet", "imagenet"), ("Landmark", "landmark"))]


def a9_cell(engine, ds, wl, x, y, metric="work", ci=False):
    c = A9X[(engine, ds, wl, x, y, metric)]
    s = f'{c["R"]:.3f}' + (f' [{c["ci95"][0]:.3f}, {c["ci95"][1]:.3f}]' if ci else "")
    return f'{s} {c["decision"] or "descriptive (A7.5)"}'


A9_SRC = ("RESULTS_A9_CROSS_DATASET.md (derived/primary_A9.json); PG task43/A9_PG_RESULTS.md (released 16 Dec; "
          "pg_task43_independent/outputs-20261216/A9_PG_independent.json, agreed with PostgreSQL's a9.json)")
table(S5, "Other datasets, DLI-best / E1 total work (A9-A rule): Qdrant A9 beside PostgreSQL A9-PG",
      ["Cell", "Qdrant R [95% CI]", "PostgreSQL R [95% CI]"],
      [[f"{lab} {wl}"] + [a9_cell(e, ds, wl, "DLI-best", "E1", ci=True) for e in "QP"] for lab, ds, wl in A9_CELLS], A9_SRC,
      "Same plans and queries. The decisions agree in 9 of 10 cells; COCO W1 differs. AG News and Llama are missing because "
      "that PostgreSQL build has no learned index for their distances; a later build ran them as a follow-up (next table).")
METP = {(c["dataset"].split("-")[0], c["workload"], c["Y"], c["metric"]): c for c in json.loads(
    (FB / "pg_task43_independent/outputs-20261218/METRICS_PG_independent.json").read_text())["comparisons"]}


def met_cell(ds, wl, y, metric):
    c = METP[ds, wl, y, metric]
    if c["R"] is None:
        return "no ratio: 0.90 not attained"
    return f'{c["R"]:.3f} [{c["ci95"][0]:.3f}, {c["ci95"][1]:.3f}] {c["decision"]}'


table(S5, "AG News (Euclidean) and Llama (inner product), DLI-best against E1, HNSW and S-LMI/4: Qdrant A9 beside the PostgreSQL follow-up",
      ["Comparison", "Qdrant R [95% CI]", "PostgreSQL R [95% CI]"],
      [[f"{lab} {wl}, / {y}, {m}", a9_cell("Q", ds, wl, "DLI-best", y, m, ci=True), met_cell(ds, wl, yp, m)]
       for lab, ds in (("AG News", "agnews"), ("Llama", "llama")) for wl in ("W1", "W2")
       for y, yp, m in (("E1", "e1", "work"), ("HNSW", "hnsw", "work"), ("HNSW", "hnsw", "latency"), ("S-LMI4", "slmi4", "work"),
                        ("S-LMI4", "slmi4", "latency"))],
      "RESULTS_A9_CROSS_DATASET.md (derived/primary_A9.json); PG task43/METRICS_PG_RESULTS.md (released 19 Dec; "
      "pg_task43_independent/outputs-20261218/METRICS_PG_independent.json, agreed with PostgreSQL's metrics.json)",
      "A follow-up frozen after the A9 results were known, not an original A9 confirmation. Compare latency within one engine only. On AG News "
      "pgvector's HNSW reaches 0.90 at its smallest setting in every batch, so those ratios may be too small. On Llama it never reaches 0.90 "
      "(mean recall at ef 1,000: 0.55 falling to 0.38 on W1, 0.57–0.69 on W2), which does not make DLI-best better than HNSW. DLI-best "
      "and E1 score about 90% (W1) and 69% (W2) of Llama's live rows at batch 20. In Qdrant, Llama's HNSW is mostly unindexed.")
table(S5, "Other datasets, DLI-best against HNSW and S-LMI/4, total work: Qdrant A9 beside PostgreSQL A9-PG",
      ["Cell", "/ HNSW, Qdrant", "/ HNSW, PostgreSQL", "/ S-LMI/4, Qdrant", "/ S-LMI/4, PostgreSQL"],
      [[f"{lab} {wl}"] + [a9_cell(e, ds, wl, "DLI-best", y) for y in ("HNSW", "S-LMI4") for e in "QP"]
       for lab, ds, wl in A9_CELLS], A9_SRC,
      "DLI-best's own mean work is within about 12% across engines. The HNSW ratios differ because Qdrant's HNSW scores 7–9 "
      "times more vectors than pgvector's on ArXiv and COCO. The cause is Qdrant's unindexed tail, which every query scans; "
      "without it the two engines' HNSW work is close (next table). In PostgreSQL, HNSW reaches 0.90 at its smallest setting in some batches of every cell except COCO W1 and "
      "ImageNet, so those ratios may be too small. Counting index work only, S-LMI/4 does less work than DLI-best in "
      "every PostgreSQL cell. Empty S-LMI/4 replies count as recall 0 (author decision after the rows existed).")
A9T = [r for r in json.loads((FB / "derived/a9_hnsw_tail.json").read_text())["rows"] if r["metric"] == "work" and r["X"] == "DLI-best"]
table(S5, "Other datasets, Qdrant HNSW work with and without its unindexed tail (descriptive, post hoc, 16 Dec)",
      ["Cell", "Batches with a tail (max rows)", "Qdrant HNSW, mean W", "W minus tail", "pgvector HNSW, mean W",
       "DLI-best / HNSW, Qdrant", "… without tail", "DLI-best / HNSW, PostgreSQL"],
      [[f'{r["dataset"].split("-")[0]} {r["workload"]}', f'{r["batches_with_tail"]} of {r["batches"]} ({r["tail_rows_max"]:,})',
        f'{r["HNSW_mean"]:,.0f}', f'{r["graph_mean"]:,.0f}', f'{r["postgresql_HNSW_mean"]:,.0f}', f'{r["R_qdrant"]:.2f}',
        f'{r["R_graph"]:.2f}', f'{r["R_postgresql"]:.2f}' if r["R_postgresql"] else "—"] for r in A9T],
      "RESULTS_A9_CROSS_DATASET.md §5a (derived/a9_hnsw_tail.json)",
      "Not a measurement of a fully indexed Qdrant: the tail's rows also contribute to recall. The preregistered decisions are "
      "unchanged and describe Qdrant as configured. Llama is left out because its HNSW is mostly unindexed.")
table(S5, "Other datasets, CLI arms, total work: Qdrant A9 beside PostgreSQL A9-PG",
      ["Cell", "CLI / DLI-best, Qdrant", "CLI / DLI-best, PostgreSQL", "C-CLI / DLI-best, Qdrant", "C-CLI / DLI-best, PostgreSQL",
       "C-CLI / HNSW, Qdrant", "C-CLI / HNSW, PostgreSQL"],
      [[f"{lab} {wl}"] + [a9_cell(e, ds, wl, x, y) for x, y in (("CLI", "DLI-best"), ("C-CLI", "DLI-best"), ("C-CLI", "HNSW"))
                          for e in "QP"] for lab, ds, wl in A9_CELLS], A9_SRC,
      "C-CLI is exploratory. Its Qdrant win over HNSW on COCO W1 is not reproduced: that Qdrant index was partially unindexed, "
      "and in PostgreSQL C-CLI needs 3.9 times HNSW's work.")
W35P = {(c["workload"], c["seed"], c["panel"], c["Y"], c["metric"]): c for c in json.loads(
    (FB / "pg_task43_independent/outputs-20261217/W3_W5_PG_independent.json").read_text())["comparisons"]}
W35Q = {k: v for f in ("primary_W3W4W5.json", "primary_W3r_W4.json") for k, v in json.loads((FB / "derived" / f).read_text())["family_A"].items()}
W35_CELLS = [("W3", s, p) for p in ("mq", "ids", "ood") for s in (20261201, 20261205)] + [(w, 20261201, "test") for w in ("W4", "W5")]
W35_SRC = ("RESULTS_PRIMARY.md §2 (derived/primary_W3W4W5.json, primary_W3r_W4.json); PG task43/W3_W5_PG_RESULTS.md (released 17 Dec; "
           "pg_task43_independent/outputs-20261217/W3_W5_PG_independent.json, agreed with PostgreSQL's w3-w5.json)")


def w35(c, digits=3):
    return f'{c["R"]:.{digits}f} [{c["ci95"][0]:.{digits}f}, {c["ci95"][1]:.{digits}f}] {c["decision"]}'


table(S5, "Shift and heavy deletes (W3–W5), DLI-best / E1 total work: Qdrant primary beside PostgreSQL W3–W5-PG",
      ["Cell", "Qdrant R [95% CI]", "PostgreSQL R [95% CI]"],
      [[f"{w} {p}, seed {s}", w35(W35Q[f"{w}/{s}/{p}"]), w35(W35P[w, s, p, "e1", "work"])] for w, s, p in W35_CELLS], W35_SRC,
      "Same streams and rule; each engine trains its own models and no test compares the engines. Five of six W3 decisions match. "
      "mq splits between seeds in both engines; ood on seed 20261201 is supported in Qdrant only. In PostgreSQL, W4 and W5 are "
      "descriptive by design.")
table(S5, "Shift and heavy deletes in PostgreSQL: DLI-best against S-LMI, IVFFlat and HNSW (W3–W5-PG)",
      ["Cell", "/ S-LMI, work", "/ S-LMI, latency", "/ IVFFlat, work", "/ IVFFlat, latency", "/ HNSW, work", "/ HNSW, latency"],
      [[f"{w} {p}, seed {s}"] + [f'{W35P[w, s, p, y, m]["R"]:.3f} {W35P[w, s, p, y, m]["decision"]}' if y != "hnsw" else
                                 f'{W35P[w, s, p, y, m]["R"]:.1f} {W35P[w, s, p, y, m]["decision"]}'
                                 for y in ("slmi", "ivfflat", "hnsw") for m in ("work", "latency")] for w, s, p in W35_CELLS], W35_SRC,
      "Do not set these beside Qdrant's S-LMI and IVF ratios: PostgreSQL builds S-LMI and IVFFlat once at batch 0 and then inserts into "
      "them, while Qdrant rebuilds S-LMI per batch and keeps IVF in optimizer-built segments. HNSW reaches 0.90 at its smallest "
      "setting in all batches of W4 and W5, 15 and 20 of W3 ids and 2 and 3 of W3 mq, so those ratios may be too small. 15 of 21 W3 comparisons "
      "replicate across seeds.")
table(S5, "PostgreSQL primary campaign, 13–14 December 2026",
      ["Stage", "Observation", "Action"],
      [["Freeze 84563d1", "W3–W5, A14.3 and A9 on build 26336463", "Dispatch under a 100-node cap"],
       ["First 23 gates", "18 passed. IVFFlat needed 2,942 MB on W3 and 4,993 MB on W4 and W5 against a 2 GB limit.", "Raise build memory to 8 GB and check reset before queries."],
       ["Two walltime cuts", "A14.3 CLI at S = 1 and A9 AG News HNSW", "Shorten windows using observed times. Admit C-CLI after feasibility."],
       ["Amendment fb7d604", "100 windows outstanding", "Raise the cap to 106 nodes for six gates."],
       ["14 December, 14:45 UTC", "All three IVFFlat replacements and both shorter gates passed.", "A14.3 CLI advanced to two nodes. C-CLI primary gate queued."]],
      "PG task43/primary/FREEZE_2026-12-13.md, AMENDMENT_2026-12-14.md and task43/TASK43_FEASIBILITY_MANIFEST.md",
      "Execution record only. Search grids, decision families and acceptance gates stayed fixed.")
table(S5, "Robustness: crash recovery, snapshots, replication and restore in both engines",
      ["Test", "Qdrant", "PostgreSQL"],
      [["Abrupt kill and restart (incl. during publication / maintenance)", "A15: DLI-best 8/8, CLI 32/32, C-CLI 32/32", "A15-PG at 1M: learned arms E1, DLI-best, CLI, C-CLI 160/160 attempts passed, kills proven mid-statement at insert, delete, VACUUM and checkpoint (C-CLI's 8 publication attempts never reached publication: no demonstrated mid-publication recovery for C-CLI); HNSW matched-VACUUM rerun 32/32 passed, one insert interruption unproven. Across all arms, 172 of 192 attempts proved interruption."],
       ["Replica / snapshot consistency", "A16: collection and shard snapshots restore every answer, score and work count (also during writes)", "A16-PG at 1M: streaming replica with wal_consistency_checking, 0 replay inconsistencies, 1,000/1,000 answers equal, all index pages identical, for E1, DLI-best, CLI, C-CLI, HNSW"],
       ["Point-in-time / shard transfer", "A16: shard transfer (snapshot and stream_records), quiet and under writes, 4/4 per learned variant", "A16-PG: PITR to the LSN after batch 10, 550,000/550,000 rows and 1,000/1,000 answers, every arm"],
       ["Logical export", "—", "pg_dump/pg_restore keeps rows, not learned state: DLI rebuilt untrained (top-30 overlap 0.91–0.92 at the knob); a CLI index is not restored (needs a trained model in the session)"]],
      "RESULTS_A16_SNAPSHOTS_TRANSFER.md; INTEGRATION_STATUS.md §2; PG engineering/A16_PG_RESULTS.md (complete 12 Dec); PG engineering/A15_PG_RESULTS.md and A15_PG_CROSS_CHECK_REQUEST.md (agreed 14 Dec)",
      "Engineering checks use each engine’s fault model. The A15-PG recount matched all 24 applicable cells. The reviewer had seen pass totals. A16-PG shows that every "
      "change the PostgreSQL learned access methods make is WAL-logged and replays to identical pages.")
table(S5, "Task 4.3 memory, warm p50 (ms) at caps B + f·F, f = 1 / ½ / ¼: Qdrant A10.2/A14.2 beside PostgreSQL M-PG (within-engine shapes only)",
      ["Arm", "Qdrant", "Qdrant ¼ ÷ 1 (derived)", "PostgreSQL", "PostgreSQL ¼ ÷ 1"],
      [["DLI-best", "5.85 / 731.1 / 1,120.1", "191", "27.465 / 27.512 / 50.715", "1.85"],
       ["HNSW", "0.68 / 7.97 / 9.56", "14.1", "2.623 / 13.026 / 37.171", "14.2"],
       ["C-CLI", "15.96 / 269.98 / 542.86", "34.0", "64.336 / 331.866 / 490.198", "7.62"],
       ["CLI", "424.11 / 698.71 / 1,284.58 (does not fit B + F at f = 1)", "3.03", "77.256 / 828.421 / 1,287.817", "16.7"]],
      "RESULTS_A10_MEMORY.md, RESULTS_A14_2_MEMORY_CLI.md; PG task43/mpg/MPG_RESULTS.md §2 (released 9 Dec), MPG_PAGE_LEAK_LIMITATION_2026-12-13.md; CROSS_ENGINE_TASK43.md §2",
      "B and storage differ: PostgreSQL B = peak anonymous + peak shared memory at 1M, buffer manager with read(); Qdrant "
      "B = process base at 100K, memory-mapped segments. Answers are unchanged under every cap in both engines. "
      "PostgreSQL counted leaked and reusable pages in F for E1 and DLI-best. Equal nominal cap fractions therefore leave different amounts of room per used byte. "
      "With page reuse on (one run per cell, no test), ¼ ÷ 1 is 5.9 for E1 (released 2.39) and 4.3 for DLI-best (released 1.85): the cap is tighter "
      "because F is smaller, which does not show that page reuse slows searches. Quote both (PG task43/PAGE_REUSE_RESULTS.md; MPG_RESULTS.md §2, 18 Dec).")

S6 = "bellitto"
table(S6, "Stage A and A.1: one fixed physical partition (SISAP23 LAION 300K, 512 buckets), Recall@30 at a nominal 5K candidates",
      ["Router", "Stage A (seed 42, 200 held-out queries)", "Stage A.1 (5 seeds, 1,000 untouched queries)"],
      [["IVF-768, empirical spherical means", ".8430", ".8493"], ["IVF-768, trained spherical centroids", ".8338", "—"],
       ["PCA-256, Euclidean nearest mean", ".8200", ".8357"], ["PCA-256, total-covariance head (S), no prior", ".8345", ".8407 (full) / .8401 (diagonal)"],
       ["Same head, population prior", ".8258", "prior lowers recall by about .0056"]],
      "Sandbox cli-stat-router: RESULTS.md; results/FINAL_RESEARCH_REPORT.md §4.1–4.2",
      "Stage A paired differences (10,000 bootstrap resamples): S − IVF −0.0085 [−0.0182, +0.0008]; S − PCA +0.0145 "
      "[−0.0027, +0.0340]; prior − no prior −0.0087 [−0.0178, −0.0017].")
table(S6, "Stages B.1–C: original CLI against the no-gradient statistical system (300K, Recall@30 at nominal 2K)",
      ["Stage", "Stream", "CLI", "Statistical (diagonal)", "IVF-768", "PCA-256", "Update time (s)"],
      [["B.1 (5/3 epochs)", "insertion-only", ".449", ".762", "—", "—", "49.9 CLI / 16.4 S"],
       ["B.1 (5/3 epochs)", "moderate deletion", ".521", ".786", "—", "—", "33.8 CLI / 10.8 S"],
       ["B.2 (10 batches, 165K)", "insertion", ".527 (5/3) → .686 (30/20)", ".774 (reference)", "—", "—", "15.69 → 53.68 CLI"],
       ["C (3 seeds, 30/20 epochs)", "insertion-only", ".646", ".828", ".772", ".735", "416 / 21 / 31 / 21"],
       ["C (3 seeds, 30/20 epochs)", "moderate deletion", ".693", ".842", ".806", ".771", "—"],
       ["C (3 seeds, 30/20 epochs)", "balanced", ".855", ".879", ".897", ".875", "—"]],
      "Sandbox: results/FINAL_RESEARCH_REPORT.md §4.4–4.5; STAGE_C_CONCLUSIONS.md",
      "Stage C: CLI neural training was about 96% of its update wall time; backends and split kernels differed, so the "
      "S − IVF gap cannot be credited to the statistical score alone.")
table(S6, "Stage D and E: matched dynamic systems (300K, 3 seeds, 400 fresh queries), final Recall@30 at nominal 2K",
      ["Stream", "I-L", "I-R", "P-L", "P-R", "S-L", "S-R"],
      [["D: insertion-only", "—", "—", ".7153", ".7685", ".7401", ".7936"],
       ["E: insertion only, 300K active", ".7653", ".7988", ".7330", ".7737", ".7603", ".8063"],
       ["E: moderate deletion, 165K active", ".8007", ".8174", ".7671", ".7887", ".7988", ".8191"],
       ["E: balanced, 30K active", ".8911", ".8915", ".8636", ".8632", ".8632", ".8619"]],
      "Sandbox: results/FINAL_RESEARCH_REPORT.md §4.6, §5 (Stage E table)",
      "I = full-dimensional empirical IVF-768, P = PCA-256 nearest centroid, S = PCA-256 statistical head; L/R = local / "
      "global post-split redistribution. E primary contrast S-R − I-R = +0.76 points (seeds +1.78, +.38, +.10); at 5,000 "
      "actual candidates −0.0063. On identical postings S − I = −.0137 (insertion-only). Update wall time 37.45 s I-R, "
      "18.99 s P-R, 17.60 s S-R.")
table(S6, "Stage F: arrival-order shift (F.1, 300K) and cross-modal query shift (F.2, VIBE CLIP-512, 100K), Recall@30 at nominal 2K",
      ["Test", "I-R", "P-R", "S-R"],
      [["F.1 spatial-block arrivals (mean of two seeds)", ".7898", ".7584", ".7995"],
       ["F.1 shuffled arrivals", ".7958", ".7648", ".8004"],
       ["F.1 ordered minus shuffled", "−.0060", "−.0064", "−.0009"],
       ["F.2 text queries (out of distribution)", ".6462", ".1102", ".5023"],
       ["F.2 held-out image control", ".8422", ".8428", ".8379"]],
      "Sandbox: results/FINAL_RESEARCH_REPORT.md §6",
      "F.2: S − I = −14.39 points on text queries [about −17.00, −11.71]; at 5K, I/P/S text recall .7884/.2099/.6571. "
      "Verdict of the campaign: statistical routing is a viable, conditional alternative to neural retraining, not a "
      "robust general advantage over full-dimensional IVF.")

PENDING = [
    ("DLI-best latency in A11, A10.3, A14.1 and A14.3", "being rerun since 22 Dec (20 jobs): the released runs built a hit for every scored vector (materialize_topk off), so DLI-best was timed slower than it is. Work and recall stand. PREREGISTRATION.md A17"),
    ("CLI and C-CLI at 100M (Family CLI-100M)", "no result (23 Dec): the CLI index covered 1,365,334 of up to 100M points, the rest was scanned uncounted. A-100M and B-100M are released. PREREGISTRATION.md A13.17"),
    ("PostgreSQL page-leak fix at 10M (26407830)", "passed in the PostgreSQL session's report (0 unreachable pages); not yet released"),
]

# --------------------------------------------------------------------------------------------------------------
# Charts (inline SVG). Values come from derived/*.json or from the tables above.
# --------------------------------------------------------------------------------------------------------------
SERIES = ["var(--s1)", "var(--s2)", "var(--s3)", "var(--s4)", "var(--s5)", "var(--s6)"]


def fmt(v):
    if v is None:
        return "—"
    a = abs(v)
    return f"{v:,.0f}" if a >= 1000 else (f"{v:.1f}" if a >= 100 else (f"{v:.2f}" if a >= 1 else f"{v:.4f}"))


def scale(vmin, vmax, log, a, b):
    if log:
        lo, hi = math.log10(vmin), math.log10(vmax)
        return lambda v: a + (math.log10(v) - lo) / (hi - lo) * (b - a)
    return lambda v: a + (v - vmin) / (vmax - vmin) * (b - a)


def ticks(vmin, vmax, log):
    if log:
        return [10 ** e for e in range(math.floor(math.log10(vmin)), math.ceil(math.log10(vmax)) + 1)
                if vmin <= 10 ** e <= vmax * 1.0001]
    step = 10 ** math.floor(math.log10((vmax - vmin) / 4 or 1))
    for m in (1, 2, 2.5, 5, 10):
        if (vmax - vmin) / (step * m) <= 6:
            step *= m
            break
    t, out = math.ceil(vmin / step) * step, []
    while t <= vmax + 1e-12:
        out.append(round(t, 10))
        t += step
    return out


def legend(names):
    items = "".join(f'<span class="lg"><i style="background:{SERIES[i]}"></i>{html.escape(n)}</span>'
                    for i, n in enumerate(names))
    return f'<div class="legend">{items}</div>' if len(names) > 1 else ""


def dot_ci_chart(cid, title, rows, series_names, xlabel, ref=None, log=False):
    """rows: (label, [(value, lo, hi) or None per series]). Horizontal dot + 95% CI whisker."""
    vals = [x for _, s in rows for t in s if t for x in t if x is not None]
    if ref is not None:
        vals.append(ref)
    vmin, vmax = min(vals), max(vals)
    pad = (vmax - vmin) * 0.08 if not log else 0
    vmin, vmax = (vmin / 1.3, vmax * 1.3) if log else (vmin - pad, vmax + pad)
    W, L, R, rowh = 720, 210, 24, 28
    nser = len(series_names)
    H = 40 + rowh * len(rows) + 30
    x = scale(vmin, vmax, log, L, W - R)
    g = []
    for t in ticks(vmin, vmax, log):
        g.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="30" y2="{H-30}" class="grid"/>'
                 f'<text x="{x(t):.1f}" y="{H-14}" class="tick" text-anchor="middle">{fmt(t)}</text>')
    if ref is not None:
        g.append(f'<line x1="{x(ref):.1f}" x2="{x(ref):.1f}" y1="30" y2="{H-30}" class="ref"/>'
                 f'<text x="{x(ref)+4:.1f}" y="26" class="tick">{fmt(ref)}</text>')
    for i, (label, s) in enumerate(rows):
        yc = 40 + rowh * i + rowh / 2
        g.append(f'<text x="{L-10}" y="{yc+4:.1f}" class="lab" text-anchor="end">{html.escape(label)}</text>')
        for k, t in enumerate(s):
            if not t:
                continue
            v, lo, hi = t
            y = yc + (k - (nser - 1) / 2) * 8
            tip = f"{label} · {series_names[k]}: {fmt(v)}" + (f" [{fmt(lo)}, {fmt(hi)}]" if lo is not None else "")
            if lo is not None:
                g.append(f'<line x1="{x(lo):.1f}" x2="{x(hi):.1f}" y1="{y:.1f}" y2="{y:.1f}" stroke="{SERIES[k]}" stroke-width="2"/>')
            g.append(f'<circle cx="{x(v):.1f}" cy="{y:.1f}" r="4.5" fill="{SERIES[k]}" class="mk"><title>{html.escape(tip)}</title></circle>')
    svg = (f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(title)}">{"".join(g)}'
           f'<text x="{(L+W-R)/2}" y="{H-1}" class="axis" text-anchor="middle">{html.escape(xlabel)}</text></svg>')
    trows = [[lab] + [("—" if not t else fmt(t[0]) + (f" [{fmt(t[1])}, {fmt(t[2])}]" if t[1] is not None else "")) for t in s]
             for lab, s in rows]
    return chart_block(cid, title, svg, legend(series_names), ["", *series_names], trows)


def bars_chart(cid, title, categories, series, ylabel, log=False):
    """Grouped vertical bars; series: {name: [value or None per category]}."""
    names = list(series)
    vals = [v for vs in series.values() for v in vs if v is not None]
    vmin = min(vals) / 2 if log else 0
    vmax = max(vals) * (1.6 if log else 1.12)
    W, L, R, T, B = 720, 64, 16, 16, 64
    H = 320
    y = scale(vmin, vmax, log, H - B, T)
    groupw = (W - L - R) / len(categories)
    bw = min(26, (groupw - 12) / len(names) - 2)
    g = []
    for t in ticks(vmin if not log else vmin, vmax, log):
        if log and t < vmin:
            continue
        g.append(f'<line x1="{L}" x2="{W-R}" y1="{y(t):.1f}" y2="{y(t):.1f}" class="grid"/>'
                 f'<text x="{L-6}" y="{y(t)+4:.1f}" class="tick" text-anchor="end">{fmt(t)}</text>')
    for i, c in enumerate(categories):
        x0 = L + groupw * i + (groupw - (bw + 2) * len(names)) / 2
        for k, n in enumerate(names):
            v = series[n][i]
            if v is None:
                continue
            top = y(v)
            base = y(vmin) if log else y(0)
            g.append(f'<rect x="{x0 + k*(bw+2):.1f}" y="{top:.1f}" width="{bw:.1f}" height="{max(base-top,1):.1f}" rx="3" '
                     f'fill="{SERIES[k]}" class="mk"><title>{html.escape(f"{c} · {n}: {fmt(v)}")}</title></rect>')
        g.append(f'<text x="{L + groupw*i + groupw/2:.1f}" y="{H-B+16}" class="lab" text-anchor="middle">{html.escape(c)}</text>')
    svg = (f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(title)}">{"".join(g)}'
           f'<text x="14" y="{(T+H-B)/2}" class="axis" transform="rotate(-90 14 {(T+H-B)/2})" text-anchor="middle">{html.escape(ylabel)}</text></svg>')
    trows = [[c] + [fmt(series[n][i]) for n in names] for i, c in enumerate(categories)]
    return chart_block(cid, title, svg, legend(names), ["", *names], trows)


def lines_chart(cid, title, xs, series, xlabel, ylabel, log=True):
    names = list(series)
    vals = [v for vs in series.values() for v in vs if v is not None]
    vmin, vmax = (min(vals) / 1.5, max(vals) * 1.5) if log else (0, max(vals) * 1.1)
    W, L, R, T, B = 720, 64, 110, 16, 48
    H = 320
    x = lambda i: L + i * (W - L - R) / (len(xs) - 1)
    y = scale(vmin, vmax, log, H - B, T)
    g = []
    for t in ticks(vmin, vmax, log):
        g.append(f'<line x1="{L}" x2="{W-R}" y1="{y(t):.1f}" y2="{y(t):.1f}" class="grid"/>'
                 f'<text x="{L-6}" y="{y(t)+4:.1f}" class="tick" text-anchor="end">{fmt(t)}</text>')
    for i, c in enumerate(xs):
        g.append(f'<text x="{x(i):.1f}" y="{H-B+18}" class="lab" text-anchor="middle">{html.escape(str(c))}</text>')
    for k, n in enumerate(names):
        pts = [(x(i), y(v), v) for i, v in enumerate(series[n]) if v is not None]
        g.append('<polyline fill="none" stroke="{}" stroke-width="2" points="{}"/>'.format(
            SERIES[k], " ".join(f"{a:.1f},{b:.1f}" for a, b, _ in pts)))
        for (a, b, v), c in zip(pts, [xs[i] for i, v in enumerate(series[n]) if v is not None]):
            g.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="4.5" fill="{SERIES[k]}" class="mk"><title>{html.escape(f"{n} · {c}: {fmt(v)}")}</title></circle>')
        a, b, _ = pts[-1]
        g.append(f'<text x="{a+8:.1f}" y="{b+4:.1f}" class="lab">{html.escape(n)}</text>')
    svg = (f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(title)}">{"".join(g)}'
           f'<text x="{(L+W-R)/2}" y="{H-6}" class="axis" text-anchor="middle">{html.escape(xlabel)}</text>'
           f'<text x="14" y="{(T+H-B)/2}" class="axis" transform="rotate(-90 14 {(T+H-B)/2})" text-anchor="middle">{html.escape(ylabel)}</text></svg>')
    trows = [[str(c)] + [fmt(series[n][i]) for n in names] for i, c in enumerate(xs)]
    return chart_block(cid, title, svg, legend(names), ["", *names], trows)


def chart_block(cid, title, svg, leg, header, rows):
    return {"id": cid, "title": title, "svg": svg, "legend": leg, "header": header, "rows": rows}


CHARTS = {}


def build_charts():
    d = lambda f: json.loads((FB / "derived" / f).read_text())
    w12, w345, w3r = d("primary_W1W2.json"), d("primary_W3W4W5.json"), d("primary_W3r_W4.json")
    famA = {**w12["family_A"], **w345["family_A"], **w3r["family_A"]}
    cells = [("W1 test", "W1", "test"), ("W2 test", "W2", "test"), ("W3 mq", "W3", "mq"), ("W3 ids", "W3", "ids"),
             ("W3 ood", "W3", "ood"), ("W4 test", "W4", "test"), ("W5 test", "W5", "test")]
    rows = []
    for lab, wl, p in cells:
        s = []
        for seed in (20261201, 20261205):
            r = famA.get(f"{wl}/{seed}/{p}")
            s.append((r["R"], r["ci95"][0], r["ci95"][1]) if r and "R" in r else None)
        rows.append((lab, s))
    CHARTS["famA"] = dot_ci_chart("famA", "Primary, Family A: R = W(DLI-best) / W(E1), 95% CI (supported if R ≤ 0.90 and CI < 1)",
                                  rows, ["seed 20261201", "seed 20261205"], "R (work ratio; lower = DLI-best cheaper)", ref=0.90)
    famB = {**w12["family_B"], **w345["family_B"], **w3r["family_B"]}
    cats = ["W1", "W2", "W3 mq", "W3 ids", "W3 ood", "W4", "W5"]
    keys = ["W1/20261201/test", "W2/20261201/test", "W3/20261201/mq", "W3/20261201/ids", "W3/20261201/ood",
            "W4/20261201/test", "W5/20261201/test"]
    ser = {}
    for base in ("S-LMI", "IVF", "HNSW"):
        ser[base] = [famB.get(f"{k}/{base}", {}).get("work", {}).get("R") for k in keys]
    CHARTS["famB"] = bars_chart("famB", "Primary, Family B (seed 20261201): work ratio W(DLI-best) / W(baseline), log scale",
                                cats, ser, "R (> 1: DLI-best needs more work)", log=True)
    tr = d("primary_delete_rate_trend.json")
    xs = ["0%", "10%", "50%", "100%"]
    arms = ["E1", "DLI-best", "S-LMI", "IVF", "HNSW"]
    CHARTS["deletes"] = lines_chart("deletes", "W@0.90 against the delete rate (W1, W4, W5, W2; seed 20261201)", xs,
                                    {a: [tr[x].get(a) for x in xs] for a in arms}, "deletes per batch (share of inserts)",
                                    "vectors scored at Recall@30 = 0.90")
    a9 = d("primary_A9.json")
    rows9 = []
    for c in a9["comparisons"]:
        if c.get("family") == "A9-A" and c.get("variant") == "primary" and "R" in c:
            rows9.append((f'{c["dataset"].split("-")[0]} {c["workload"]}', [(c["R"], c["ci95"][0], c["ci95"][1])]))
    CHARTS["a9"] = dot_ci_chart("a9", "A9, Family A on seven more datasets: R = W(DLI-best) / W(E1), 95% CI",
                                rows9, ["DLI-best / E1"], "R (supported if ≤ 0.90 with CI < 1)", ref=0.90)
    af = d("primary_A10_F.json")
    sels = ["1", "0.3", "0.1", "0.03", "0.01", "0.003"]
    ser10 = {}
    for wl in ("W1", "W2"):
        vals = []
        for s in sels:
            hit = [c for c in af["comparisons"] if c.get("family") == "F-A" and c.get("workload") == wl
                   and c.get("set") == f"test_ind_{s}" and "R" in c]
            vals.append(hit[0]["R"] if hit else None)
        ser10[wl] = vals
    CHARTS["a10f"] = lines_chart("a10f", "A10.1 filtering: R = W(DLI-best) / W(E1) against filter selectivity", sels, ser10,
                                 "selectivity s (share of points that match)", "R (work ratio)", log=False)
    CHARTS["mem"] = lines_chart("mem", "A10.2 and A14.2: warm p50 latency (ms) under a memory cap B + f·F, log scale",
                                ["1.0", "0.5", "0.25"],
                                {"HNSW": [0.68, 7.97, 9.56], "S-LMI4": [2.55, 42.4, 57.5], "DLI-best": [5.85, 731.1, 1120.1],
                                 "C-CLI": [15.96, 269.98, 542.86], "CLI": [424.11, 698.71, 1284.58]},
                                "f (share of the in-memory footprint F allowed)", "warm p50 (ms)")
    CHARTS["a103"] = bars_chart("a103", "A10.3 multi-node cluster: work at W@0.90 (all shards) by number of nodes S",
                                ["S = 1", "S = 2", "S = 4"], {"DLI-best": [16830, 36870, 43130],
                                                               "HNSW (upper bound)": [8354, 16350, 26890]},
                                "vectors scored per query")
    CHARTS["a11"] = bars_chart("a11", "A11 production path: mean latency per arm (ms, log scale); DLI-best is being rerun, do not cite it (A17)", ["W1", "W2"],
                               {"HNSW": [0.652, 0.657], "C-CLI": [10.01, 7.89], "DLI-best": [26.21, 8.75], "CLI": [30.26, 14.27]},
                               "mean latency (ms)", log=True)
    CHARTS["engines"] = dot_ci_chart("engines", "Qdrant and PostgreSQL on the same plans: values with 95% CI where reported",
                                     [("Q1 E1/static work, 10.12M", [(2.40, 2.03, 2.79), (2.35, 1.88, 3.19)]),
                                      ("Q2 retraining gain MQ (pp)", [(11.44, None, None), (10.31, 10.05, 10.57)]),
                                      ("Shift IDS gain (pp)", [(7.28, 7.09, 7.47), (7.36, 7.15, 7.56)]),
                                      ("Shift OOD gain (pp)", [(8.54, 8.32, 8.76), (7.15, 6.95, 7.36)]),
                                      ("Q5 trigger: % of E1R gain", [(21.3, None, None), (39.4, None, None)])],
                                     ["Qdrant", "PostgreSQL"], "value (each row on its own unit; read across engines, not down)",
                                     log=True)
    CHARTS["xf"] = lines_chart("xf", "Filtering across engines: R = W(DLI-best) / W(E1) against selectivity (A10.1 and F-PG-A)", sels,
                               {"Qdrant W1": ser10["W1"], "Qdrant W2": ser10["W2"],
                                "PostgreSQL W1": [0.803, 0.757, 0.735, 0.754, 0.792, 0.872],
                                "PostgreSQL W2": [0.686, 0.637, 0.635, 0.729, 0.860, None]},
                               "selectivity s (share of points that match)", "R (work ratio; 0.90 = support threshold)", log=False)
    tri = lambda c: (c["R"], c["ci95"][0], c["ci95"][1])
    CHARTS["a9x"] = dot_ci_chart("a9x", "Other datasets across engines: R = W(DLI-best) / W(E1), 95% CI (A9 and A9-PG)",
                                 [(f"{lab} {wl}", [tri(A9X[(e, ds, wl, "DLI-best", "E1", "work")]) for e in "QP"])
                                  for lab, ds, wl in A9_CELLS], ["Qdrant", "PostgreSQL"],
                                 "R (supported if ≤ 0.90 with CI < 1)", ref=0.90)
    CHARTS["bellE"] = bars_chart("bellE", "Bellitto Stage E: final Recall@30 at nominal 2K, redistributing arms (mean of 3 seeds)",
                                 ["insertion only", "moderate deletion", "balanced", "F.2 text queries", "F.2 image control"],
                                 {"I-R (IVF-768)": [0.7988, 0.8174, 0.8915, 0.6462, 0.8422],
                                  "P-R (PCA-256)": [0.7737, 0.7887, 0.8632, 0.1102, 0.8428],
                                  "S-R (statistical)": [0.8063, 0.8191, 0.8619, 0.5023, 0.8379]}, "Recall@30")
    CHARTS["tenM"] = bars_chart("tenM", "10M scale: vectors scored at Recall@30 = 0.90, dynamic against static (log scale)",
                                ["H-10M (Qdrant)", "Emma path (Qdrant)", "Q1 (PostgreSQL)"],
                                {"dynamic: DLI-slot / G0": [305000, 296000, None],
                                 "dynamic: E1 / proportional": [285000, 81580, 79889],
                                 "static LMI": [166000, 34023, None]}, "vectors scored per query", log=True)


# --------------------------------------------------------------------------------------------------------------
# HTML
# --------------------------------------------------------------------------------------------------------------
CSS = """
:root{--bg:#fafaf9;--surface:#ffffff;--text:#191919;--muted:#5f5f5f;--line:#e4e4e2;--grid:#ececea;
--accent:#257de0;--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#6a4ce2;--s5:#ec4647;--s6:#008a17;--ok:#0a7a28;--pend:#a15c00}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#121212;--surface:#1b1b1b;--text:#efefef;--muted:#a3a3a3;
--line:#2e2e2e;--grid:#262626;--accent:#338ced;--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#9887ef;--s5:#eb6263;--s6:#0aac23;--ok:#3fbf62;--pend:#e0a040}}
:root[data-theme="dark"]{--bg:#121212;--surface:#1b1b1b;--text:#efefef;--muted:#a3a3a3;--line:#2e2e2e;--grid:#262626;--accent:#338ced;
--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#9887ef;--s5:#eb6263;--s6:#0aac23;--ok:#3fbf62;--pend:#e0a040}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
header{padding:28px 16px 8px;max-width:1080px;margin:auto}h1{font-size:26px;margin:0 0 6px}h2{font-size:20px;margin:36px 0 8px;
padding-top:8px;border-top:1px solid var(--line)}h3{font-size:16px;margin:22px 0 6px}main{max-width:1080px;margin:auto;padding:0 16px 60px}
p,li{color:var(--text)}.muted{color:var(--muted);font-size:13px}nav{background:var(--surface);border:1px solid var(--line);border-radius:10px;
padding:10px 14px;margin:14px 0}nav a{color:var(--accent);text-decoration:none;margin-right:14px;display:inline-block}
.card{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin:14px 0;overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:13.5px}th,td{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}
th{color:var(--muted);font-weight:600;cursor:pointer;white-space:nowrap}td.num{text-align:right;font-variant-numeric:tabular-nums}
.src{font-size:12px;color:var(--muted);margin-top:6px}.note{font-size:13px;margin-top:6px}
svg{width:100%;height:auto;display:block}svg .grid{stroke:var(--grid);stroke-width:1}svg .ref{stroke:var(--muted);stroke-dasharray:4 3}
svg .tick,svg .lab,svg .axis{fill:var(--muted);font-size:11px}svg .lab{fill:var(--text)}svg .mk{stroke:var(--surface);stroke-width:2}
svg .mk:hover{stroke:var(--text)}.legend{display:flex;flex-wrap:wrap;gap:14px;margin:4px 0 6px;font-size:13px}
.lg i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px;vertical-align:middle}
details summary{cursor:pointer;color:var(--accent);font-size:13px;margin-top:6px}input.search{width:100%;padding:8px 10px;border-radius:8px;
border:1px solid var(--line);background:var(--surface);color:var(--text);margin:8px 0}.pend{color:var(--pend);font-weight:600}
.toggle{float:right;border:1px solid var(--line);background:var(--surface);color:var(--text);border-radius:8px;padding:4px 10px;cursor:pointer}
"""

JS = """
document.querySelectorAll('table.sortable th').forEach((th,i)=>th.addEventListener('click',()=>{const tb=th.closest('table').tBodies[0];
const rows=[...tb.rows];const num=s=>parseFloat(s.replace(/[^0-9.\\-]/g,''));const asc=th.dataset.asc!=='1';th.dataset.asc=asc?'1':'0';
rows.sort((a,b)=>{const x=a.cells[i].innerText,y=b.cells[i].innerText;const nx=num(x),ny=num(y);
const c=(!isNaN(nx)&&!isNaN(ny))?nx-ny:x.localeCompare(y);return asc?c:-c});rows.forEach(r=>tb.appendChild(r))}));
const s=document.getElementById('appsearch');if(s)s.addEventListener('input',()=>{const q=s.value.toLowerCase();
document.querySelectorAll('.apptable').forEach(t=>{t.style.display=t.innerText.toLowerCase().includes(q)?'':'none'})});
document.getElementById('theme').addEventListener('click',()=>{const r=document.documentElement;const dark=r.dataset.theme==='dark'||
(!r.dataset.theme&&matchMedia('(prefers-color-scheme: dark)').matches);r.dataset.theme=dark?'light':'dark'});
"""


def esc(x):
    return html.escape(str(x))


def html_table(header, rows, cls="sortable"):
    isnum = lambda s: bool(re.match(r"^[\s+\-−]?[\d,.]+(\s*(%|ms|pp|×))?$", str(s)))
    th = "".join(f"<th>{esc(h)}</th>" for h in header)
    body = "".join("<tr>" + "".join(f'<td class="{"num" if isnum(c) else ""}">{esc(c)}</td>' for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>'


def render_curated(section):
    out = []
    for t in CURATED:
        if t["section"] != section:
            continue
        out.append(f'<div class="card"><h3>{esc(t["caption"])}</h3>{html_table(t["header"], t["rows"])}'
                   + (f'<div class="note">{esc(t["note"])}</div>' if t["note"] else "")
                   + f'<div class="src">Source: {esc(t["source"])}</div></div>')
    return "".join(out)


def render_chart(c):
    return (f'<div class="card"><h3>{esc(c["title"])}</h3>{c["legend"]}{c["svg"]}'
            f'<details><summary>Table view</summary>{html_table(c["header"], c["rows"])}</details></div>')


def main():
    build_charts()
    appendix, all_rows, missing = [], [], []
    for study, label, kind, loc in SOURCES:
        text = read_source(kind, loc)
        if text is None:
            missing.append(source_ref(kind, loc))
            continue
        tabs = parse_tables(text)
        parts = []
        for ti, (heading, header, rows) in enumerate(tabs):
            for ri, r in enumerate(rows):
                all_rows.append([study, label, source_ref(kind, loc), heading, ti + 1, ri + 1, " | ".join(header), " | ".join(r)])
            parts.append(f'<div class="apptable"><div class="muted">{esc(heading)}</div>{html_table(header, rows, "sortable")}</div>')
        appendix.append(f'<div class="card"><h3>{esc(study)} — {esc(label)}</h3><div class="src">{esc(source_ref(kind, loc))} · '
                        f'{len(tabs)} table(s)</div>{"".join(parts) or "<p class=muted>No tables in this document.</p>"}</div>')
    with open(HERE / "all_tables.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["study", "document", "source", "section", "table", "row", "header", "cells"])
        w.writerows(all_rows)
    with open(HERE / "key_numbers.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "table", "row label", "column", "value", "source"])
        for t in CURATED:
            for r in t["rows"]:
                for h, v in zip(t["header"][1:], r[1:]):
                    w.writerow([t["section"], t["caption"], r[0], h, v, t["source"]])
    sections = [
        ("overview", "Overview"), ("static", "1. Static learned index (September – November)"),
        ("dynamic", "2. The dynamic index (November)"), ("final", "3. The final benchmark (26 Nov – 7 Dec)"),
        ("compare", "4. Comparisons across studies"), ("engines", "5. Qdrant and PostgreSQL side by side"),
        ("bellitto", "6. Statistical routing proposal (Bellitto)"), ("pending", "7. Pending (no values until agreed)"), ("appendix", "Appendix: every table, verbatim"),
    ]
    nav = "".join(f'<a href="#{k}">{esc(v)}</a>' for k, v in sections)
    c = CHARTS
    body = [
        f'<section id="overview"><h2>Overview</h2><p>Every result of the project from September to 17 December 2026, in '
        f'one place: curated tables with exact values and their sources, charts drawn from the analysis outputs, and an '
        f'appendix with every table of every results document ({len(all_rows):,} rows from {len(SOURCES) - len(missing)} '
        f'documents, also in <code>all_tables.csv</code>). Numbers are copied, never recomputed; the curated ones are '
        f'also in <code>key_numbers.csv</code>. Confidence intervals are 95% paired query bootstraps unless stated. '
        f'Released results passed the two-analyzer check where the protocol requires it; pending ones are listed in §7 '
        f'without values.</p><p class="muted">Arms: E1 = Sommerová-faithful DLI; DLI-best = E1 + vacuum + '
        f'consolidation + proportional allocation; S-LMI = Qdrant static LMI rebuilt per batch (S-LMI4: every 4); IVF = '
        f'centroid routing, 10,000 lists; HNSW m = 16; CLI = collection-level CLI (MLP routing), C-CLI = centroid-routed '
        f'CLI. W@0.90 = vectors scored to reach mean Recall@30 = 0.90 (G1 gold). Workloads: W1 insert-only, W2 constant '
        f'size with 100% deletes, W3 shift (mq / ids / ood panels), W4 10% deletes, W5 50% deletes.</p></section>',
        f'<section id="static"><h2>1. Static learned index (September – November)</h2>{render_curated("static")}</section>',
        f'<section id="dynamic"><h2>2. The dynamic index (November)</h2>{render_curated("dynamic")}{render_chart(c["tenM"])}</section>',
        f'<section id="final"><h2>3. The final benchmark (26 Nov – 7 Dec, Qdrant)</h2>{render_chart(c["famA"])}'
        f'{render_chart(c["famB"])}{render_chart(c["deletes"])}{render_chart(c["a9"])}{render_chart(c["a10f"])}'
        f'{render_chart(c["mem"])}{render_chart(c["a103"])}{render_chart(c["a11"])}{render_curated("final")}'
        f'<p class="muted">Correction C1 (exact 0.90 rule) changed one cell: the primary W1 seed-1 HNSW latency ratio is '
        f'13.986 [13.934, 14.036] (was 14.032); no work value and no decision changed (C1_CENSUS_CHECK.md). The A8 (204 '
        f'decisions), A12 (amortized cost) and A14.1/A14.4 tables are in the appendix.</p></section>',
        f'<section id="compare"><h2>4. Comparisons across studies</h2>{render_curated("compare")}</section>',
        f'<section id="engines"><h2>5. Qdrant and PostgreSQL side by side</h2>{render_curated("engines")}{render_chart(c["engines"])}{render_chart(c["xf"])}{render_chart(c["a9x"])}'
        f'<p class="muted">Latency is never compared across engines (different storage, planner and filters); only work '
        f'and recall on the same plans are.</p></section>',
        f'<section id="bellitto"><h2>6. Statistical routing proposal (Bellitto, 20–22 October)</h2><p>A separate sandbox '
        f'campaign (Python, single thread, SISAP23 LAION 300K and VIBE CLIP-512) testing the supervisor\'s proposal: replace '
        f'CLI\'s continually retrained MLP with a fixed PCA representation plus incremental bucket statistics. It measures '
        f'Recall@30 at a nominal candidate budget (full buckets visited), not W@0.90, and runs outside Qdrant, so its '
        f'numbers are compared with the thesis only in direction.</p>{render_curated("bellitto")}{render_chart(c["bellE"])}</section>',
        '<section id="pending"><h2>7. Pending (no values until agreed)</h2><div class="card">'
        + html_table(["Study", "State on 23 Dec"], [[a, b] for a, b in PENDING]) + '</div></section>',
        f'<section id="appendix"><h2>Appendix: every table, verbatim</h2><input id="appsearch" class="search" '
        f'placeholder="Filter tables by any text (e.g. W2, HNSW, 10M, PostgreSQL)…">{"".join(appendix)}'
        + (f'<p class="muted">Not found: {esc(", ".join(missing))}</p>' if missing else "") + '</section>',
    ]
    page = (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>Results Compendium</title><style>{CSS}</style></head><body><header><button id="theme" class="toggle">Theme</button>'
            f'<h1>Learned indexes in Qdrant and PostgreSQL: results compendium</h1><div class="muted">Thesis "Integration and Evaluation '
            f'of Learned Indexes in Vector Database Systems" · built from the repositories on 19 December 2026 by '
            f'<code>research/compendium/build_compendium.py</code></div><nav>{nav}</nav></header><main>{"".join(body)}</main>'
            f'<script>{JS}</script></body></html>')
    (HERE / "RESULTS_COMPENDIUM.html").write_text(page)
    for f in ("RESULTS_COMPENDIUM.html", "all_tables.csv", "key_numbers.csv"):
        text = (HERE / f).read_text()
        if without_local_paths(text) != text or Path.home().name in text:
            raise SystemExit(f"{f} contains a local path or the user name")
    print(f"{len(all_rows)} table rows from {len(SOURCES) - len(missing)} documents; missing: {missing}")


if __name__ == "__main__":
    main()
