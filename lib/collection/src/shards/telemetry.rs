use std::collections::HashMap;

use schemars::JsonSchema;
use segment::common::anonymize::{Anonymize, anonymize_collection_values};
use segment::common::operation_time_statistics::OperationDurationStatistics;
use segment::telemetry::SegmentTelemetry;
use segment::types::ShardKey;
use serde::Serialize;

use crate::collection_manager::optimizers::TrackerTelemetry;
use crate::operations::types::{OptimizersStatus, ShardStatus, ShardUpdateQueueInfo};
use crate::shards::replica_set::replica_set_state::ReplicaState;
use crate::shards::shard::{PeerId, ShardId};

#[derive(Serialize, Clone, Debug, JsonSchema, Anonymize)]
pub struct ReplicaSetTelemetry {
    #[anonymize(false)]
    pub id: ShardId,
    pub key: Option<ShardKey>,
    pub local: Option<LocalShardTelemetry>,
    pub remote: Vec<RemoteShardTelemetry>,
    #[anonymize(with = anonymize_collection_values)]
    pub replicate_states: HashMap<PeerId, ReplicaState>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub partial_snapshot: Option<PartialSnapshotTelemetry>,
}

#[derive(Serialize, Clone, Debug, JsonSchema, Anonymize)]
pub struct RemoteShardTelemetry {
    #[anonymize(false)]
    pub shard_id: ShardId,
    #[anonymize(false)]
    pub peer_id: PeerId,
    pub searches: Option<OperationDurationStatistics>,
    pub updates: Option<OperationDurationStatistics>,
}

#[derive(Serialize, Clone, Debug, JsonSchema, Anonymize, Default)]
pub struct LocalShardTelemetry {
    #[anonymize(false)]
    pub variant_name: Option<String>,
    pub status: Option<ShardStatus>,
    /// Total number of optimized points since the last start.
    pub total_optimized_points: usize,
    /// An ESTIMATION of effective amount of bytes used for vectors
    /// Do NOT rely on this number unless you know what you are doing
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vectors_size_bytes: Option<usize>,
    /// An estimation of the effective amount of bytes used for payloads
    /// Do NOT rely on this number unless you know what you are doing
    #[serde(skip_serializing_if = "Option::is_none")]
    pub payloads_size_bytes: Option<usize>,
    /// Sum of segment points
    /// This is an approximate number
    /// Do NOT rely on this number unless you know what you are doing
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_points: Option<usize>,
    /// Sum of number of vectors in all segments
    /// This is an approximate number
    /// Do NOT rely on this number unless you know what you are doing
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_vectors: Option<usize>,
    /// Sum of number of vectors across all segments, grouped by their name.
    /// This is an approximate number.
    /// Do NOT rely on this number unless you know what you are doing
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_vectors_by_name: Option<HashMap<String, usize>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub segments: Option<Vec<SegmentTelemetry>>,
    pub optimizations: Option<OptimizerTelemetry>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub async_scorer: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub indexed_only_excluded_vectors: Option<HashMap<String, usize>>,
    /// Update queue status
    #[serde(skip_serializing_if = "Option::is_none")]
    pub update_queue: Option<ShardUpdateQueueInfo>,
    /// Research builds only (A10.3): the temporal DLI's maintenance and search state.
    #[cfg(feature = "dli-research")]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dli: Option<DliShardTelemetry>,
    /// Research builds only (Stage C): the collection-level CLI's maintenance state (`CliDiagnostics`).
    #[cfg(feature = "cli-research")]
    #[serde(skip_serializing_if = "Option::is_none")]
    #[anonymize(false)]
    pub cli: Option<serde_json::Value>,
}

/// Research builds only (PREREGISTRATION.md A10.3): what a client driver needs to wait for DLI maintenance and to
/// check that every query took the learned route.
#[cfg(feature = "dli-research")]
#[derive(Serialize, Clone, Debug, JsonSchema, Anonymize, Default)]
pub struct DliShardTelemetry {
    #[anonymize(false)]
    pub scheduled: usize,
    #[anonymize(false)]
    pub published: usize,
    #[anonymize(false)]
    pub generation: usize,
    #[anonymize(false)]
    pub running: bool,
    #[anonymize(false)]
    pub errors: Vec<String>,
    #[anonymize(false)]
    pub learned_queries: u64,
    #[anonymize(false)]
    pub exact_fallbacks: u64,
    #[anonymize(false)]
    pub fallback_reasons: HashMap<String, u64>,
}

#[derive(Serialize, Clone, Debug, JsonSchema, Anonymize, Default)]
pub struct OptimizerTelemetry {
    pub status: OptimizersStatus,
    pub optimizations: OperationDurationStatistics,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub log: Option<Vec<TrackerTelemetry>>,
}

#[derive(Copy, Clone, PartialEq, Debug, Serialize, JsonSchema, Anonymize)]
pub struct PartialSnapshotTelemetry {
    #[anonymize(false)]
    pub ongoing_create_snapshot_requests: usize,
    #[anonymize(false)]
    pub is_recovering: bool,
    #[anonymize(false)]
    pub recovery_timestamp: u64,
}

impl PartialSnapshotTelemetry {
    pub fn is_empty(&self) -> bool {
        self == &Self {
            ongoing_create_snapshot_requests: 0,
            is_recovering: false,
            recovery_timestamp: 0,
        }
    }
}
