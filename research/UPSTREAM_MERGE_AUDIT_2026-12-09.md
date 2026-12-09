# Upstream, merge and rebase audit (9 December 2026)

**Question (author):** the upstream Qdrant has moved on a lot; do we need to merge, rebase or contribute upstream, and
what about PostgreSQL? **This is an audit only:** nothing in either repository was changed. The Qdrant test merges ran
in a throwaway worktree that was removed afterwards; `git fetch upstream` updated only remote-tracking references.

## Recommendation in one table

| Action | Qdrant | PostgreSQL | When |
|---|---|---|---|
| **Rebase** | **never** | **never** | — |
| Merge upstream into the research branch | **not before the results freeze** | not applicable (no upstream branch is tracked) | — |
| Bring the research branch into the repository's main line | merge `research/final-benchmark-20261126` into `main` (no conflicts expected: `main` holds nothing unique) | the PostgreSQL session's `engineering/merge-prep-20261209` is the right path (see §2) | after the freeze (about 10 Jan 2027) |
| Update to the newest upstream release | optional demonstration branch on **v1.20.3** (13 conflicted files), regression suites only, no result rerun | stay on PostgreSQL 18.6 + pgvector 0.8.7; evaluate 18.7 and pgvector 1.0.0 separately, after the freeze | after the freeze, if time allows |
| Contribute upstream (pull request) | not for the thesis; the code is research-gated | not for the thesis | optional, after submission |

**Why no rebase, ever.** Every job of the campaign records the exact commit it ran (`native.commit`, staged
`source.bundle`, manifests, `source-head` fields, results documents). A rebase rewrites those commits' identities and
would break every provenance link. Merges keep them valid; this was already the policy for upstream syncs
(`BUILD_ENVIRONMENT.md`, "Upstream syncs").

**Why no merge before the freeze.** A13's windows run for weeks on staged commits whose binaries are cached by a hash of
`lib/`, `src/`, `Cargo.toml` and `Cargo.lock`. Merging upstream code would change that hash, rebuild the binaries, and
put measurements from different code inside one study. Every released result was measured on the v1.20.2-based branch;
the thesis states that version.

## 1. Qdrant

### State
| Reference | Position |
|---|---|
| Research branch `research/final-benchmark-20261126` | based on **v1.20.2** (16 Nov); 377 commits ahead of `main`; changes 150 files under `lib/` and `src/` (+36,806 / −72 lines) |
| `main` (GitHub default) | 24 Nov; its 2 commits not on the research branch are duplicates of content already there (`AGENTS.md` via `434333caa`; the journal's F.3/F.4 and backup sections) |
| Upstream release line | **v1.20.3** (1 Dec), 132 commits after v1.20.2 (573 files, +38,175 / −4,519) |
| Upstream `dev` | 6,659 commits past v1.20.2 (9 Dec); diverged from the release line |

Other local branches: `research/uniform-questions-20261127` (31 commits not on the research branch, to 28 Nov),
`research/a14-3-resume-b74780a54` (the A14.3 resumed part's side commit; keep for provenance), and the merged or
archived November research branches (`policy-replay`, `static-vs-dli`, `dli-best`, `dli-emma-path`,
`allocation-tiebreak`, `cli`), all on GitHub.

### Test merges (throwaway worktree, aborted)
- **v1.20.3 into the research branch: 13 conflicted files.** `Cargo.lock`, `lib/api/src/grpc/{conversions.rs,
  proto/points.proto, qdrant.rs}` (our `dli_budget` and hardware-usage fields), `lib/segment/src/types.rs`,
  `lib/segment/Cargo.toml`, `lib/segment/src/vector_storage/quantized/quantized_vectors.rs`,
  `lib/shard/src/optimize.rs`, `lib/shard/src/optimizers/config.rs`,
  `lib/collection/src/collection_manager/collection_updater.rs`,
  `lib/collection/src/collection_manager/segments_searcher/shared_filter_tests.rs`,
  `lib/collection/tests/integration/create_shard_key_test.rs`, `lib/edge/python/src/search.rs`. These are exactly
  where the learned indexes hook into the API, types and optimizer; resolvable, then the regenerated `qdrant.rs` and the
  full regression suites (`BUILD_ENVIRONMENT.md`) must pass. Notable upstream changes in 1.20.3 that touch our area:
  WAL entries borrowing the WAL (#11704), snapshot fixes (#11705, #11818), cheaper per-point filter checks (#11737),
  HNSW `indexing_algorithm`/`indexing_effort` (#11554).
- **`upstream/dev` into the research branch: 715 conflicted files** (workflows, build, API, most crates). Not a
  realistic target; follow release tags, as the policy says.

### What a post-freeze Qdrant update would show
A branch `integration/v1.20.3` (merge of the tag into a copy of the research branch, conflicts resolved, suites green)
would demonstrate that the integration is maintainable against upstream, which is a fair thesis point. It would not
re-run any measurement; results stay attributed to the v1.20.2 base.

### Upstream contribution
Not needed for the thesis. The learned indexes are behind research features and experimental JSON settings; Qdrant
would need a design discussion first. Two small, self-contained pieces could interest upstream later: the per-request
`vectors_scored` hardware counter, and the snapshot handling of index-side shard metadata (A16 found that shard-level
state outside segments needs its own snapshot path). Neither is an upstream bug report: every defect found so far was in
our code or harness.

## 2. PostgreSQL

### State (read only; the PostgreSQL repository is the record)
| Branch | Position |
|---|---|
| `research/cli-postgresql-20261128` (Task 4.3 runs) | current research line; 522 commits past `master` |
| `master` | 2 Nov, the benchmark foundations only; stale |
| `engineering/merge-prep-20261209` | **created today by the PostgreSQL session:** a copy of the research branch with `engineering/page-leak-remeasure-20261208` (DLI-best, drained-buffer reuse) and `engineering/dli-planner-20261124` (temporal cost estimator, in-server maintenance worker) merged; marked "not for Task 4.3 runs"; 32 commits beyond the research branch |
| `engineering/dli-best-20261127`, `engineering/dli-planner-20261124` | 27 and 21 unique commits, now being merged in merge-prep |
| `feature/native-dli` | 5 commits not on the research branch (to 30 Nov) |
| `feature/native-static-lmi`, `fix/mpg-eval-recovery-20261207` | fully contained in the research branch |

The merge-prep branch is the right shape: Task 4.3 keeps running on the unchanged research build, while the fixes the
thesis describes as engineering results (the page leak, passed at 10M on 9 Dec; the planner) are combined and tested
separately. After the freeze, merging merge-prep into `master` (or making it the main line) closes the PostgreSQL side.
Merge, never rebase, for the same provenance reason.

### Upstream components
| Component | Pinned | Newest | Assessment |
|---|---|---|---|
| PostgreSQL | **18.6** (`run_wsl.sh`; the cluster runtime is built from source in a pinned container) | **18.7** | a minor release (fixes only); low risk, but it changes the runtime under the study; after the freeze |
| pgvector | **0.8.7**, commit `f37c13f` (overlay applied to a clean tree) | **v1.0.0** | a major release; the `lmi`/`dli` overlay clones pgvector's IVFFlat page format and callbacks, so a port is real work and likely breaks the overlay; after submission, as future work |

## 3. Decisions for the author
1. Confirm the policy: **no rebase; no upstream merge before the freeze.**
2. After the freeze: merge the Qdrant research branch into `main`; let the PostgreSQL session finish and merge
   `engineering/merge-prep-20261209`.
3. Optional, after the freeze: an `integration/v1.20.3` demonstration branch (Qdrant); PostgreSQL 18.7 and
   pgvector 1.0.0 as future work.
4. `research/uniform-questions-20261127` (31 unique Qdrant commits): merge its documents or leave it as an archived
   branch.

## 4. Finding outside the scope of this audit
The PostgreSQL research branch records that its **independent A14.3 check agrees** with Qdrant's analysis (commit
`039325c`: 16 rows, 720 values, maximum relative difference 4.0e-14, identical decisions; its own output hashes were
committed before it opened Qdrant's, `2829d6b`). A14.3 can therefore be released.
