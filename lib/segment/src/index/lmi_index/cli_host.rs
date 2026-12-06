//! CLI Stage B (research/dli/cli/CLI_QDRANT_DESIGN.md §2–§4): Jakubík's CLI hosted inside the LMI shell
//! (`Indexes::Lmi {}`) of an appendable segment.
//!
//! * **Writes.** `VectorIndex::update_vector` writes the vector through the plain index (its storage), then routes it
//!   in the CLI core (`CliCore::upsert`, idempotent for WAL replay).
//! * **Deletes** never reach a vector index in Qdrant. Search tests visibility through the id tracker and the vector
//!   storage, and `maintain` first removes every id that is no longer visible (`sync_visibility`).
//! * **Maintenance** runs as one critical section: the caller holds the segment write lock, then flushes. That is the
//!   design note's "simplest correct option": readers see all of the old or all of the new state, and the stall is
//!   measured (`MaintenanceRecord::maintenance_seconds`).
//! * **Persistence.** At every segment flush, the CLI state is written as `cli/state-<g>.bin` (checksummed
//!   `CliSnapshot`), then `cli/CURRENT` is atomically replaced (temp, fsync, rename, directory fsync). Both are
//!   written before the id tracker's versions, the segment's "points are persisted" marker, so a reloaded state never
//!   lags what Qdrant considers durable; WAL replay re-applies later operations through `update_vector`. A torn or
//!   checksum-failing state is rejected on open.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use atomic_refcell::AtomicRefCell;
use common::generic_consts::Random;
use common::types::PointOffsetType;

use super::cli_core::{CliCore, CliParams, CliSnapshot, CliVectors, MaintenanceRecord};
use crate::common::operation_error::{OperationError, OperationResult};
use crate::data_types::named_vectors::CowVector;
use crate::id_tracker::{IdTrackerEnum, IdTrackerRead};
use crate::vector_storage::{VectorStorageEnum, VectorStorageRead};

/// A14.4 research trace (test builds only): per filtered CLI search, (exact plans taken, steps), in call order. The
/// benchmark harness drains it after each request it issues (one request at a time), to record each query's plan
/// choices as A10.8 needs them. Never compiled into a server.
#[cfg(feature = "testing")]
pub static FILTERED_TRACE: std::sync::Mutex<Vec<(usize, usize)>> = std::sync::Mutex::new(Vec::new());

/// Reads normalized rows from Qdrant's vector storage (Cosine storage holds normalized vectors).
pub struct StorageVectors {
    storage: Arc<AtomicRefCell<VectorStorageEnum>>,
}

impl CliVectors for StorageVectors {
    fn row(&self, id: u32) -> std::borrow::Cow<'_, [f32]> {
        let storage = self.storage.borrow();
        match storage.get_vector_opt::<Random>(id) {
            Some(CowVector::Dense(v)) => std::borrow::Cow::Owned(v.into_owned()),
            _ => panic!("CLI: offset {id} has no dense vector"),
        }
    }
}

pub struct CliHost {
    core: CliCore<StorageVectors>,
    dir: PathBuf,
    generation: std::sync::atomic::AtomicU64,
}

impl std::fmt::Debug for CliHost {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CliHost").field("dir", &self.dir).field("buckets", &self.core.buckets()).finish()
    }
}

const CURRENT: &str = "CURRENT";

fn visible(tracker: &IdTrackerEnum, storage: &VectorStorageEnum, id: PointOffsetType) -> bool {
    (id as usize) < tracker.deleted_point_bitslice().len()
        && !tracker.is_deleted_point(id)
        && !storage.is_deleted_vector(id)
}

fn io(what: &str) -> impl Fn(std::io::Error) -> OperationError + '_ {
    move |e| OperationError::service_error(format!("CLI state {what}: {e}"))
}

fn write_durable(path: &Path, bytes: &[u8]) -> OperationResult<()> {
    use std::io::Write;
    let tmp = path.with_extension("tmp");
    let mut f = std::fs::File::create(&tmp).map_err(io("create"))?;
    f.write_all(bytes).map_err(io("write"))?;
    f.sync_all().map_err(io("fsync"))?;
    drop(f);
    std::fs::rename(&tmp, path).map_err(io("rename"))?;
    if let Some(dir) = path.parent() {
        std::fs::File::open(dir).and_then(|d| d.sync_all()).map_err(io("dir fsync"))?;
    }
    Ok(())
}

impl CliHost {
    /// Builds CLI (spec §2) over every visible offset of the segment: the first plan batch.
    pub fn attach(
        dir: PathBuf,
        params: CliParams,
        dim: usize,
        tracker: &IdTrackerEnum,
        storage: &Arc<AtomicRefCell<VectorStorageEnum>>,
    ) -> OperationResult<(Self, MaintenanceRecord)> {
        let end = storage.borrow().total_vector_count() as PointOffsetType;
        let ids: Vec<u32> = {
            let s = storage.borrow();
            super::build::eligible_offsets(tracker, &*s, end).collect()
        };
        let vectors = StorageVectors { storage: storage.clone() };
        let (core, rec) = CliCore::build(params, dim, vectors, end as usize, &ids)?;
        std::fs::create_dir_all(&dir).map_err(io("mkdir"))?;
        Ok((Self { core, dir, generation: std::sync::atomic::AtomicU64::new(0) }, rec))
    }

    /// Loads the state named by `dir/CURRENT`, if any (segment open). A torn or inconsistent state is an error.
    pub fn open(dir: PathBuf, storage: &Arc<AtomicRefCell<VectorStorageEnum>>) -> OperationResult<Option<Self>> {
        let current = dir.join(CURRENT);
        if !current.exists() {
            return Ok(None);
        }
        let name = std::fs::read_to_string(&current).map_err(io("read CURRENT"))?;
        let generation: u64 = name
            .trim()
            .strip_prefix("state-")
            .and_then(|g| g.strip_suffix(".bin"))
            .and_then(|g| g.parse().ok())
            .ok_or_else(|| OperationError::service_error("CLI state rejected: malformed CURRENT"))?;
        let bytes = std::fs::read(dir.join(name.trim())).map_err(io("read state"))?;
        let snap = CliSnapshot::from_bytes(&bytes)?;
        let core = CliCore::restore(snap, StorageVectors { storage: storage.clone() })?;
        Ok(Some(Self { core, dir, generation: std::sync::atomic::AtomicU64::new(generation) }))
    }

    pub fn upsert(&mut self, id: PointOffsetType, present: bool) {
        self.core.upsert(id, present);
    }

    /// One maintenance step (spec §4) after visibility sync; the caller holds the segment write lock and flushes after.
    pub fn maintain(&mut self, tracker: &IdTrackerEnum, storage: &VectorStorageEnum) -> OperationResult<MaintenanceRecord> {
        self.core.sync_visibility(&|id| visible(tracker, storage, id));
        self.core.maintain()
    }

    pub fn search(
        &self,
        query: &[f32],
        budgets: &[usize],
        k: usize,
        tracker: &IdTrackerEnum,
        storage: &VectorStorageEnum,
    ) -> Vec<(usize, Vec<(u32, f32)>)> {
        self.core.search_scored(query, budgets, k, &|id| visible(tracker, storage, id))
    }

    /// A14.4 (PREREGISTRATION.md A14.4): the filtered CLI route, on the DLI filtered-route contract of A10.1.
    /// `budget` is the starting width, selected as unfiltered search selects it (filter-agnostic). The planner (the
    /// static LMI break-even rule, threshold = the candidates this width selected) chooses the exact plan (score every
    /// matching visible point; exact, independent of the width) or the routed plan (score the selected candidates
    /// that match). While fewer than `min(k, live points)` hits are found, the width doubles, up to every live point.
    /// Returns (vectors scored over all steps, top `k` by cosine with ties by lower id, the plans taken).
    #[allow(clippy::too_many_arguments)]
    pub fn filtered_search<P, C>(
        &self,
        query: &[f32],
        budget: usize,
        k: usize,
        filter: &crate::types::Filter,
        payload_index: &P,
        checker: &C,
        tracker: &IdTrackerEnum,
        storage: &VectorStorageEnum,
    ) -> OperationResult<(usize, Vec<(u32, f32)>, Vec<super::filtered::FilteredPlan>)>
    where
        P: crate::index::PayloadIndexRead,
        C: common::condition_checker::ConditionChecker<Error = OperationError>,
    {
        use super::filtered::{FilteredPlan, choose_filtered_plan_with_threshold};
        let is_visible = |id: u32| visible(tracker, storage, id);
        let needed = k.min(tracker.available_point_count());
        // A width this large selects every bucket (the visible points bound the live candidates).
        let ceiling = tracker.available_point_count().max(1);
        let mut width = budget.max(1).min(ceiling);
        let mut scored = 0usize;
        let mut plans = Vec::new();
        loop {
            let candidates = self.core.select_candidates(query, width, &is_visible);
            let decision = choose_filtered_plan_with_threshold(payload_index, filter, tracker, storage, candidates.len())?;
            plans.push(decision.plan);
            if decision.plan == FilteredPlan::ExactMatches {
                // The matching points through the payload index (as the Plain filtered path enumerates them), kept
                // when visible and live in the core; each is checked against the full filter.
                let stopped = std::sync::atomic::AtomicBool::new(false);
                let mut matching = Vec::new();
                for id in payload_index.query_points(filter, &stopped)? {
                    if is_visible(id) && self.core.is_live(id) && checker.check(id)? {
                        matching.push(id);
                    }
                }
                matching.sort_unstable();
                matching.dedup();
                scored += matching.len();
                return Ok((scored, self.core.score_top(query, &matching, k), plans));
            }
            let mut matching = Vec::with_capacity(candidates.len());
            for id in candidates {
                if checker.check(id)? {
                    matching.push(id);
                }
            }
            scored += matching.len();
            let hits = self.core.score_top(query, &matching, k);
            if hits.len() >= needed || width >= ceiling {
                return Ok((scored, hits, plans));
            }
            width = width.saturating_mul(2).min(ceiling);
        }
    }

    pub fn core(&self) -> &CliCore<StorageVectors> {
        &self.core
    }

    /// The state bytes to persist at a flush, captured now (with the rest of the flush's state), and the directory.
    pub fn flush_payload(&self) -> (PathBuf, u64, Vec<u8>) {
        let g = self.generation.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
        (self.dir.clone(), g, self.core.snapshot().to_bytes().expect("CLI state encodes"))
    }

    /// Writes generation `g`, then makes it CURRENT; older generations are removed only after CURRENT moves.
    pub fn persist(dir: &Path, generation: u64, bytes: &[u8]) -> OperationResult<()> {
        let name = format!("state-{generation}.bin");
        write_durable(&dir.join(&name), bytes)?;
        write_durable(&dir.join(CURRENT), name.as_bytes())?;
        for entry in std::fs::read_dir(dir).map_err(io("list"))?.flatten() {
            let f = entry.file_name().to_string_lossy().into_owned();
            if f.starts_with("state-") && f != name && f.ends_with(".bin") {
                let _ = std::fs::remove_file(entry.path());
            }
        }
        Ok(())
    }

    pub fn files(&self) -> Vec<PathBuf> {
        let mut out = vec![self.dir.join(CURRENT)];
        out.push(self.dir.join(format!("state-{}.bin", self.generation.load(std::sync::atomic::Ordering::SeqCst))));
        out
    }
}
