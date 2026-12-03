//! Collection-level CLI (Stage C; research/dli/cli/CLI_QDRANT_DESIGN.md §2–§4, raised from one segment to a shard).
//!
//! Every shard of a CLI collection keeps **one appendable segment whose vector index is an LMI shell**
//! (`Indexes::Lmi {}`); Jakubík's CLI lives in that shell (Stage B, `lmi_index::cli_host`). Writes reach it through
//! the ordinary update path (`update_vector`, idempotent under WAL replay), searches through the ordinary segment
//! search, and its state is persisted by the segment flusher before the "persisted" marker.
//!
//! `CliMaintenance` is the shard's owner of the CLI's maintenance step:
//! * **step** — under the segment **write lock**, as Stage B's one critical section: attach (build the CLI over the
//!   points already written) when the shell has no CLI yet, otherwise `cli_maintain` (triggers, split, DEDRIFT,
//!   fine-tune). Then the segment is flushed, so the new generation is durable before any later write; a crash
//!   before the flush reloads the previous generation and replays the WAL, which is a valid CLI state (§4).
//! * **observe** — after every successful update (`CollectionUpdater`): when `maintain_every_points` is set and the
//!   segment's live count has changed by at least that much since the last step, run a step. Readers and writers
//!   wait for the step (the stall is measured in its `MaintenanceRecord`).
//! * The benchmark harness calls `step` explicitly once per plan batch, the thesis cadence of Stage B.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use segment::common::operation_error::{OperationError, OperationResult};
use segment::data_types::vectors::DEFAULT_VECTOR_NAME;
use segment::entry::ReadSegmentEntry;
use segment::entry::entry_point::StorageSegmentEntry;
use segment::index::VectorIndexEnum;
use segment::index::lmi_index::cli_core::MaintenanceRecord;
use segment::types::Indexes;
use shard::segment_holder::locked::LockedSegmentHolder;

use crate::config::CliExperimentalConfig;

#[derive(Debug)]
pub struct CliMaintenance {
    config: CliExperimentalConfig,
    running: AtomicBool,
    live_at_last_step: AtomicUsize,
    steps: AtomicUsize,
    last_record: parking_lot::Mutex<Option<MaintenanceRecord>>,
    errors: parking_lot::Mutex<Vec<String>>,
}

/// What the shard telemetry reports (A10/Stage C driver checks).
#[derive(Debug, Clone, serde::Serialize)]
pub struct CliDiagnostics {
    pub attached: bool,
    pub steps: usize,
    pub running: bool,
    pub buckets: Option<usize>,
    pub last_record: Option<MaintenanceRecord>,
    pub errors: Vec<String>,
}

fn fail(message: impl Into<String>) -> OperationError {
    OperationError::service_error(message.into())
}

impl CliMaintenance {
    pub fn new(config: CliExperimentalConfig) -> Self {
        Self {
            config,
            running: AtomicBool::new(false),
            live_at_last_step: AtomicUsize::new(0),
            steps: AtomicUsize::new(0),
            last_record: Default::default(),
            errors: Default::default(),
        }
    }

    /// The shard's single CLI shell segment.
    fn shell(holder: &LockedSegmentHolder) -> OperationResult<Arc<parking_lot::RwLock<segment::segment::Segment>>> {
        let guard = holder.read();
        let shells: Vec<_> = guard
            .iter_original()
            .filter(|(_, s)| {
                s.read()
                    .config()
                    .vector_data
                    .get(DEFAULT_VECTOR_NAME)
                    .is_some_and(|v| matches!(v.index, Indexes::Lmi {}))
            })
            .map(|(_, s)| s.clone())
            .collect();
        match shells.as_slice() {
            [one] => Ok(one.clone()),
            _ => Err(fail(format!("a CLI shard must hold exactly one LMI shell segment, found {}", shells.len()))),
        }
    }

    /// One maintenance step (attach or maintain) under the segment write lock, then a flush.
    pub fn step(&self, holder: &LockedSegmentHolder) -> OperationResult<Option<MaintenanceRecord>> {
        if self
            .running
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
        {
            return Ok(None);
        }
        struct Release<'a>(&'a AtomicBool);
        impl Drop for Release<'_> {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }
        let _release = Release(&self.running);
        let result = (|| {
            let shell = Self::shell(holder)?;
            let segment = shell.write();
            let live = segment.available_point_count();
            if live == 0 {
                return Ok(None);
            }
            let record = {
                let data = &segment.vector_data[DEFAULT_VECTOR_NAME];
                let dim = segment.config().vector_data[DEFAULT_VECTOR_NAME].size;
                let mut index = data.vector_index.borrow_mut();
                let VectorIndexEnum::Lmi(lmi) = &mut *index else {
                    return Err(fail("CLI shell is not an LMI index"));
                };
                if lmi.cli_host().is_none() {
                    let dir = segment::segment_constructor::get_vector_index_path(&segment.segment_path, DEFAULT_VECTOR_NAME)
                        .join("cli");
                    lmi.cli_attach(dir, self.config.params.clone(), dim)?
                } else {
                    lmi.cli_maintain()?
                }
            };
            // Durable before any later write is applied (the caller holds no update in flight while it waits on
            // this write lock).
            segment.flush(true)?;
            self.live_at_last_step.store(live, Ordering::Release);
            self.steps.fetch_add(1, Ordering::AcqRel);
            *self.last_record.lock() = Some(record.clone());
            Ok(Some(record))
        })();
        if let Err(error) = &result {
            self.errors.lock().push(error.to_string());
        }
        result
    }

    /// After a successful update: run a step when the automatic cadence is due.
    pub fn observe(&self, holder: &LockedSegmentHolder) {
        let Some(every) = self.config.maintain_every_points else {
            return;
        };
        let Ok(shell) = Self::shell(holder) else {
            return;
        };
        let live = shell.read().available_point_count();
        if live.abs_diff(self.live_at_last_step.load(Ordering::Acquire)) >= every {
            let _ = self.step(holder);
        }
    }

    pub fn diagnostics(&self, holder: &LockedSegmentHolder) -> CliDiagnostics {
        let (attached, buckets) = Self::shell(holder)
            .ok()
            .and_then(|shell| {
                let segment = shell.read();
                let index = segment.vector_data[DEFAULT_VECTOR_NAME].vector_index.borrow();
                match &*index {
                    VectorIndexEnum::Lmi(lmi) => Some((lmi.cli_host().is_some(), lmi.cli_host().map(|h| h.core().buckets()))),
                    _ => None,
                }
            })
            .unwrap_or((false, None));
        CliDiagnostics {
            attached,
            steps: self.steps.load(Ordering::Acquire),
            running: self.running.load(Ordering::Acquire),
            buckets,
            last_record: self.last_record.lock().clone(),
            errors: self.errors.lock().clone(),
        }
    }
}
