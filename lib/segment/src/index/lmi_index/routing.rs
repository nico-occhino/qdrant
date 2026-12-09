//! Native serving-only MLP routing copied from the final frozen implementation.
use std::sync::atomic::AtomicBool;

use common::types::PointOffsetType;

use super::CompactPostings;
use crate::common::operation_error::{OperationError, OperationResult, check_process_stopped};
use crate::data_types::vectors::{QueryVector, VectorInternal};
use crate::spaces::metric::Metric;
use crate::spaces::simple::DotProductMetric;

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LinearLayer {
    pub in_features: usize,
    pub out_features: usize,

    /// Row-major matrix:
    ///
    /// [out_features, in_features]
    pub weights: Vec<f32>,

    pub bias: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum RouterLayer {
    Linear(LinearLayer),

    ReLU,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MlpRouter {
    pub layers: Vec<RouterLayer>,
}

impl MlpRouter {
    /// Stable content identity (FNV-1a over layer kinds, shapes and exact f32 bits).
    /// Used only to name a source router for reuse; never a security property.
    pub fn fingerprint(&self) -> u64 {
        const PRIME: u64 = 0x0000_0100_0000_01b3;
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        let mut feed = |bytes: &[u8]| {
            for &byte in bytes {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(PRIME);
            }
        };
        for layer in &self.layers {
            match layer {
                RouterLayer::ReLU => feed(&[0]),
                RouterLayer::Linear(linear) => {
                    feed(&[1]);
                    feed(&(linear.in_features as u64).to_le_bytes());
                    feed(&(linear.out_features as u64).to_le_bytes());
                    for value in linear.weights.iter().chain(&linear.bias) {
                        feed(&value.to_bits().to_le_bytes());
                    }
                }
            }
        }
        hash
    }

    /// Validate ordered layers before any indexing/allocation based on shapes.
    /// The public draft representation stays easy to construct in tiny tests.
    pub fn validate(&self) -> OperationResult<(usize, usize)> {
        let Some(RouterLayer::Linear(first)) = self.layers.first() else {
            return Err(OperationError::service_error(
                "LMI router must start with Linear",
            ));
        };
        if !matches!(self.layers.last(), Some(RouterLayer::Linear(_))) {
            return Err(OperationError::service_error(
                "LMI router must end with Linear logits",
            ));
        }
        let mut dim = first.in_features;
        for layer in &self.layers {
            if let RouterLayer::Linear(linear) = layer {
                if linear.in_features == 0 || linear.out_features == 0 || linear.in_features != dim
                {
                    return Err(OperationError::service_error(
                        "LMI router has zero or incompatible layer dimensions",
                    ));
                }
                let count = linear
                    .in_features
                    .checked_mul(linear.out_features)
                    .ok_or_else(|| {
                        OperationError::service_error("LMI router weight dimensions overflow")
                    })?;
                if linear.weights.len() != count || linear.bias.len() != linear.out_features {
                    return Err(OperationError::service_error(
                        "LMI router malformed weight or bias count",
                    ));
                }
                if linear
                    .weights
                    .iter()
                    .chain(&linear.bias)
                    .any(|v| !v.is_finite())
                {
                    return Err(OperationError::service_error(
                        "LMI router parameters must be finite",
                    ));
                }
                dim = linear.out_features;
            }
        }
        Ok((first.in_features, dim))
    }

    /// Dimension-only check for the per-query path. The full `validate` (including the
    /// finite-parameter scan) runs when a router is built or loaded. Per query, a non-finite
    /// parameter still surfaces through the per-output finiteness check in
    /// `forward_validated`: NaN or infinity always propagates into that output's sum.
    fn shapes(&self) -> OperationResult<(usize, usize)> {
        let Some(RouterLayer::Linear(first)) = self.layers.first() else {
            return Err(OperationError::service_error(
                "LMI router must start with Linear",
            ));
        };
        if !matches!(self.layers.last(), Some(RouterLayer::Linear(_))) {
            return Err(OperationError::service_error(
                "LMI router must end with Linear logits",
            ));
        }
        let mut dim = first.in_features;
        for layer in &self.layers {
            if let RouterLayer::Linear(linear) = layer {
                if linear.in_features == 0
                    || linear.out_features == 0
                    || linear.in_features != dim
                    || Some(linear.weights.len())
                        != linear.in_features.checked_mul(linear.out_features)
                    || linear.bias.len() != linear.out_features
                {
                    return Err(OperationError::service_error(
                        "LMI router has zero or incompatible layer dimensions",
                    ));
                }
                dim = linear.out_features;
            }
        }
        Ok((first.in_features, dim))
    }

    pub fn output_dim(&self) -> OperationResult<usize> {
        self.validate().map(|(_, output)| output)
    }

    pub fn forward(&self, query: &[f32]) -> OperationResult<Vec<f32>> {
        self.forward_with_stop(query, &AtomicBool::new(false))
    }

    fn forward_with_stop(&self, query: &[f32], stopped: &AtomicBool) -> OperationResult<Vec<f32>> {
        check_process_stopped(stopped)?;
        let (input_dim, _) = self.shapes()?;
        self.forward_validated(query, input_dim, stopped)
    }

    fn forward_validated(
        &self,
        query: &[f32],
        input_dim: usize,
        stopped: &AtomicBool,
    ) -> OperationResult<Vec<f32>> {
        if query.len() != input_dim || query.iter().any(|v| !v.is_finite()) {
            return Err(OperationError::service_error(
                "LMI router input has wrong dimension or non-finite values",
            ));
        }
        let mut values = query.to_vec();
        for layer in &self.layers {
            check_process_stopped(stopped)?;
            match layer {
                RouterLayer::Linear(linear) => {
                    let mut output = Vec::with_capacity(linear.out_features);
                    for (row, &bias) in linear
                        .weights
                        .chunks_exact(linear.in_features)
                        .zip(&linear.bias)
                    {
                        check_process_stopped(stopped)?;
                        // SIMD dot product (the kernel the spherical teacher assignment uses).
                        let sum = bias + DotProductMetric::similarity(row, &values);
                        // Check before ReLU so it cannot hide NaNs or -infinity.
                        if !sum.is_finite() {
                            return Err(OperationError::service_error(
                                "LMI router produced non-finite activations/logits",
                            ));
                        }
                        output.push(sum);
                    }
                    values = output;
                }
                RouterLayer::ReLU => values.iter_mut().for_each(|v| *v = v.max(0.0)),
            }
        }
        Ok(values)
    }

    /// `forward` for a batch of queries (CLI placement, 2026-12-08). Every output is the same expression as in
    /// `forward_validated` (bias plus the same SIMD dot product of the same row and input), so each query's result is
    /// bit-identical to `forward`. Rows are taken in blocks of 256 (which stay in cache while every query of the batch
    /// uses them), blocks in parallel on `pool`. Errors as `forward` (wrong input, a non-finite activation).
    pub fn forward_batch(&self, queries: &[Vec<f32>], pool: &rayon::ThreadPool) -> OperationResult<Vec<Vec<f32>>> {
        use rayon::prelude::*;
        const BLOCK: usize = 256;
        let (input_dim, _) = self.shapes()?;
        if queries.iter().any(|q| q.len() != input_dim || q.iter().any(|v| !v.is_finite())) {
            return Err(OperationError::service_error(
                "LMI router input has wrong dimension or non-finite values",
            ));
        }
        let mut values: Vec<Vec<f32>> = queries.to_vec();
        for layer in &self.layers {
            match layer {
                RouterLayer::Linear(linear) => {
                    let rows: Vec<&[f32]> = linear.weights.chunks_exact(linear.in_features).collect();
                    let input = &values;
                    let parts: Vec<Vec<f32>> = pool.install(|| {
                        rows.par_chunks(BLOCK)
                            .zip(linear.bias.par_chunks(BLOCK))
                            .map(|(rs, bs)| {
                                let w = rs.len();
                                let mut m = vec![0.0f32; input.len() * w];
                                for (p, v) in input.iter().enumerate() {
                                    for (i, (row, &bias)) in rs.iter().zip(bs).enumerate() {
                                        m[p * w + i] = bias + DotProductMetric::similarity(row, v);
                                    }
                                }
                                m
                            })
                            .collect()
                    });
                    let mut next: Vec<Vec<f32>> = input.iter().map(|_| Vec::with_capacity(linear.out_features)).collect();
                    for (bi, part) in parts.iter().enumerate() {
                        let w = (linear.out_features - bi * BLOCK).min(BLOCK);
                        for (p, row) in next.iter_mut().enumerate() {
                            row.extend_from_slice(&part[p * w..(p + 1) * w]);
                        }
                    }
                    if next.iter().flatten().any(|v| !v.is_finite()) {
                        return Err(OperationError::service_error(
                            "LMI router produced non-finite activations/logits",
                        ));
                    }
                    values = next;
                }
                RouterLayer::ReLU => values.iter_mut().flatten().for_each(|v| *v = v.max(0.0)),
            }
        }
        Ok(values)
    }

    pub fn top_buckets(&self, query: &[f32], nprobe: usize) -> OperationResult<Vec<usize>> {
        self.top_buckets_with_stop(query, nprobe, &AtomicBool::new(false))
    }

    pub fn top_buckets_with_stop(
        &self,
        query: &[f32],
        nprobe: usize,
        stopped: &AtomicBool,
    ) -> OperationResult<Vec<usize>> {
        check_process_stopped(stopped)?;
        let (_, count) = self.shapes()?;
        if nprobe == 0 || nprobe > count {
            return Err(OperationError::service_error(format!(
                "LMI nprobe must be in 1..={count}, got {nprobe}"
            )));
        }
        let logits = self.forward_with_stop(query, stopped)?;
        let bucket_ids = top_ids(&logits, nprobe);
        check_process_stopped(stopped)?;
        Ok(bucket_ids)
    }

    #[cfg(feature = "lmi-research")]
    fn top_buckets_profiled(
        &self,
        query: &[f32],
        nprobe: usize,
        stopped: &AtomicBool,
    ) -> OperationResult<(Vec<usize>, u64, u64, u64)> {
        use std::time::Instant;
        check_process_stopped(stopped)?;
        let tick = Instant::now();
        let (input_dim, count) = self.validate()?;
        let mut validation_ns = tick.elapsed().as_nanos() as u64;
        if nprobe == 0 || nprobe > count {
            return Err(OperationError::service_error(
                "LMI nprobe outside router output range",
            ));
        }
        check_process_stopped(stopped)?;
        let tick = Instant::now();
        let (forward_input_dim, _) = self.validate()?;
        validation_ns = validation_ns.saturating_add(tick.elapsed().as_nanos() as u64);
        debug_assert_eq!(input_dim, forward_input_dim);
        let tick = Instant::now();
        let logits = self.forward_validated(query, forward_input_dim, stopped)?;
        let inference_ns = tick.elapsed().as_nanos() as u64;
        let tick = Instant::now();
        let ids = top_ids(&logits, nprobe);
        check_process_stopped(stopped)?;
        Ok((
            ids,
            validation_ns,
            inference_ns,
            tick.elapsed().as_nanos() as u64,
        ))
    }
}

/// The `nprobe` best bucket IDs in rank order: descending logit; equal logits (including
/// signed zero) prefer the smaller ID. The comparator is a total order, so the result equals
/// a full sort truncated to `nprobe`, in O(B + nprobe log nprobe) instead of O(B log B).
fn top_ids(logits: &[f32], nprobe: usize) -> Vec<usize> {
    let cmp = |a: &usize, b: &usize| {
        if logits[*a] == logits[*b] {
            a.cmp(b)
        } else {
            logits[*b].total_cmp(&logits[*a])
        }
    };
    let mut ids: Vec<usize> = (0..logits.len()).collect();
    if nprobe < ids.len() {
        ids.select_nth_unstable_by(nprobe - 1, cmp);
        ids.truncate(nprobe);
    }
    ids.sort_unstable_by(cmp);
    ids
}

// ============================================================
// Static learned routing state
// ============================================================

#[derive(Debug, Clone, PartialEq)]
pub struct LmiRoutingState {
    router: MlpRouter,

    /// postings[bucket]
    ///     = internal Qdrant point offsets assigned to that bucket.
    ///
    /// Crucially, these are router-predicted assignments.
    postings: CompactPostings,

    nprobe: usize,
}

impl LmiRoutingState {
    pub(crate) fn heap_bytes(&self) -> usize {
        let layers = self
            .router
            .layers
            .capacity()
            .saturating_mul(std::mem::size_of::<RouterLayer>());
        let params = self.router.layers.iter().fold(0usize, |total, layer| {
            if let RouterLayer::Linear(linear) = layer {
                total
                    .saturating_add(
                        linear
                            .weights
                            .capacity()
                            .saturating_mul(std::mem::size_of::<f32>()),
                    )
                    .saturating_add(
                        linear
                            .bias
                            .capacity()
                            .saturating_mul(std::mem::size_of::<f32>()),
                    )
            } else {
                total
            }
        });
        std::mem::size_of::<Self>()
            .saturating_add(layers)
            .saturating_add(params)
            .saturating_add(self.postings.heap_bytes())
    }

    pub fn router(&self) -> &MlpRouter {
        &self.router
    }

    pub fn postings(&self) -> &CompactPostings {
        &self.postings
    }

    pub fn nprobe(&self) -> usize {
        self.nprobe
    }
    #[cfg(test)]
    pub(super) fn top_buckets_for_test(
        &self,
        normalized_query: &[f32],
        nprobe: usize,
        stopped: &AtomicBool,
    ) -> OperationResult<Vec<usize>> {
        self.router
            .top_buckets_with_stop(normalized_query, nprobe, stopped)
    }

    pub fn new(
        router: MlpRouter,
        postings: Vec<Vec<PointOffsetType>>,
        nprobe: usize,
    ) -> OperationResult<Self> {
        Self::from_compact(router, CompactPostings::from_buckets(postings)?, nprobe)
    }

    pub fn from_compact(
        router: MlpRouter,
        postings: CompactPostings,
        nprobe: usize,
    ) -> OperationResult<Self> {
        postings.validate()?;
        let bucket_count = router.output_dim()?;

        if postings.len() != bucket_count {
            return Err(OperationError::service_error(format!(
                concat!(
                    "LMI postings/router mismatch: ",
                    "{} postings buckets, ",
                    "{} router outputs"
                ),
                postings.len(),
                bucket_count,
            )));
        }

        if nprobe == 0 || nprobe > bucket_count {
            return Err(OperationError::service_error(format!(
                concat!("LMI nprobe must be in ", "1..={}, got {}"),
                bucket_count, nprobe,
            )));
        }

        Ok(Self {
            router,
            postings,
            nprobe,
        })
    }

    /// Route a dense nearest-neighbor query to top-nprobe
    /// buckets and produce the union of their postings.
    ///
    /// Returns None for unsupported query types so the caller
    /// can fall back to Plain.
    pub fn candidates_for_query(
        &self,
        query: &QueryVector,
        stopped: &AtomicBool,
    ) -> OperationResult<Option<Vec<PointOffsetType>>> {
        self.candidates_for_query_with_nprobe(query, self.nprobe, stopped)
    }

    /// Same as [`Self::candidates_for_query`] with an explicit probe count
    /// (`1..=bucket count`). Used to widen an underfilled learned search.
    pub fn candidates_for_query_with_nprobe(
        &self,
        query: &QueryVector,
        nprobe: usize,
        stopped: &AtomicBool,
    ) -> OperationResult<Option<Vec<PointOffsetType>>> {
        Ok(self
            .candidates_with_raw_count(query, nprobe, stopped)?
            .map(|(candidates, _)| candidates))
    }

    /// [`Self::candidates_for_query_with_nprobe`] together with the number of
    /// raw posting offsets visited before de-duplication.
    pub fn candidates_with_raw_count(
        &self,
        query: &QueryVector,
        nprobe: usize,
        stopped: &AtomicBool,
    ) -> OperationResult<Option<(Vec<PointOffsetType>, usize)>> {
        check_process_stopped(stopped)?;
        let QueryVector::Nearest(VectorInternal::Dense(vector)) = query else {
            return Ok(None);
        };

        let buckets = self
            .router
            .top_buckets_with_stop(vector.as_slice(), nprobe, stopped)?;

        let mut candidates = Vec::new();

        for bucket in buckets {
            let Some(posting) = self.postings.get(bucket) else {
                return Err(OperationError::service_error(format!(
                    concat!("LMI router selected ", "missing bucket {}"),
                    bucket,
                )));
            };

            for &point_offset in posting {
                check_process_stopped(stopped)?;
                candidates.push(point_offset);
            }
        }

        let raw_offsets = candidates.len();
        // Native top-k can keep a different equal-score boundary point when
        // arrival order differs. Ascending offsets match Plain full-scan order.
        candidates.sort_unstable();
        candidates.dedup();
        check_process_stopped(stopped)?;
        Ok(Some((candidates, raw_offsets)))
    }

    #[cfg(feature = "lmi-research")]
    pub fn candidates_for_query_profiled(
        &self,
        query: &QueryVector,
        stopped: &AtomicBool,
    ) -> OperationResult<Option<(Vec<PointOffsetType>, RouteProfile)>> {
        use std::time::Instant;
        let QueryVector::Nearest(VectorInternal::Dense(vector)) = query else {
            return Ok(None);
        };
        let (buckets, model_validation_ns, inference_ns, bucket_rank_ns) = self
            .router
            .top_buckets_profiled(vector.as_slice(), self.nprobe, stopped)?;
        let tick = Instant::now();
        let mut candidates = Vec::new();
        for &bucket in &buckets {
            let posting = self.postings.get(bucket).ok_or_else(|| {
                OperationError::service_error("LMI router selected missing bucket")
            })?;
            for &id in posting {
                check_process_stopped(stopped)?;
                candidates.push(id);
            }
        }
        let raw_posting_entries = candidates.len();
        let posting_ns = tick.elapsed().as_nanos() as u64;
        let tick = Instant::now();
        candidates.sort_unstable();
        candidates.dedup();
        check_process_stopped(stopped)?;
        let dedup_ns = tick.elapsed().as_nanos() as u64;
        Ok(Some((
            candidates,
            RouteProfile {
                selected_buckets: buckets,
                raw_posting_entries,
                model_validation_ns,
                inference_ns,
                bucket_rank_ns,
                posting_ns,
                dedup_ns,
            },
        )))
    }
}

#[cfg(feature = "lmi-research")]
#[derive(Debug, serde::Serialize)]
pub struct RouteProfile {
    pub selected_buckets: Vec<usize>,
    pub raw_posting_entries: usize,
    pub model_validation_ns: u64,
    pub inference_ns: u64,
    pub bucket_rank_ns: u64,
    pub posting_ns: u64,
    pub dedup_ns: u64,
}

/// A build-local immutable model borrow and reusable inference workspace.
/// Construction validates all weights/shapes once; the borrow prevents mutation.
#[cfg(any(feature = "lmi-training", test))]
#[allow(dead_code)] // Retained as the S.3B1 scalar correctness/performance reference.
pub(super) struct BuildRouter<'a> {
    router: &'a MlpRouter,
    input_dim: usize,
    values: Vec<f32>,
    output: Vec<f32>,
}

#[cfg(any(feature = "lmi-training", test))]
#[allow(dead_code)] // Its methods are exercised by focused parity tests.
impl<'a> BuildRouter<'a> {
    pub(super) fn new(router: &'a MlpRouter, stopped: &AtomicBool) -> OperationResult<Self> {
        check_process_stopped(stopped)?;
        let (input_dim, _) = router.validate()?;
        let width = router
            .layers
            .iter()
            .fold(input_dim, |width, layer| match layer {
                RouterLayer::Linear(layer) => width.max(layer.out_features),
                RouterLayer::ReLU => width,
            });
        let allocate = || {
            let mut buffer = Vec::new();
            buffer.try_reserve_exact(width).map_err(|e| {
                OperationError::service_error(format!("LMI inference workspace allocation: {e}"))
            })?;
            Ok::<_, OperationError>(buffer)
        };
        let result = Self {
            router,
            input_dim,
            values: allocate()?,
            output: allocate()?,
        };
        check_process_stopped(stopped)?;
        Ok(result)
    }

    pub(super) fn top_bucket(
        &mut self,
        query: &[f32],
        stopped: &AtomicBool,
    ) -> OperationResult<usize> {
        check_process_stopped(stopped)?;
        if query.len() != self.input_dim || query.iter().any(|v| !v.is_finite()) {
            return Err(OperationError::service_error(
                "LMI router input has wrong dimension or non-finite values",
            ));
        }
        self.values.clear();
        self.values.extend_from_slice(query);
        for layer in &self.router.layers {
            check_process_stopped(stopped)?;
            match layer {
                RouterLayer::Linear(linear) => {
                    self.output.clear();
                    for (row, &bias) in linear
                        .weights
                        .chunks_exact(linear.in_features)
                        .zip(&linear.bias)
                    {
                        check_process_stopped(stopped)?;
                        let mut sum = bias;
                        for (&weight, &value) in row.iter().zip(&self.values) {
                            sum += weight * value;
                        }
                        if !sum.is_finite() {
                            return Err(OperationError::service_error(
                                "LMI router produced non-finite activations/logits",
                            ));
                        }
                        self.output.push(sum);
                    }
                    std::mem::swap(&mut self.values, &mut self.output);
                }
                RouterLayer::ReLU => self.values.iter_mut().for_each(|v| *v = v.max(0.0)),
            }
        }
        // Strict comparison preserves smaller-ID preference, including signed zero.
        let mut best = 0;
        for bucket in 1..self.values.len() {
            if self.values[bucket] > self.values[best] {
                best = bucket;
            }
        }
        check_process_stopped(stopped)?;
        Ok(best)
    }
}

/// A build-only, single-threaded batch router. It retains the scalar
/// multiply/add order for each row, but reuses contiguous K-row workspaces.
/// Therefore every top-1 assignment is bit/partition-equivalent to
/// [`BuildRouter`] for the same model and inputs.
#[cfg(test)]
pub(super) struct BuildBatchRouter<'a> {
    router: &'a MlpRouter,
    input_dim: usize,
    batch_capacity: usize,
    values: Vec<f32>,
    output: Vec<f32>,
    buckets: Vec<usize>,
}

#[cfg(test)]
impl<'a> BuildBatchRouter<'a> {
    pub(super) fn new(
        router: &'a MlpRouter,
        batch_capacity: usize,
        stopped: &AtomicBool,
    ) -> OperationResult<Self> {
        check_process_stopped(stopped)?;
        if batch_capacity == 0 {
            return Err(OperationError::service_error(
                "LMI build routing batch capacity must be nonzero",
            ));
        }
        let (input_dim, _) = router.validate()?;
        let width = router
            .layers
            .iter()
            .fold(input_dim, |width, layer| match layer {
                RouterLayer::Linear(layer) => width.max(layer.out_features),
                RouterLayer::ReLU => width,
            });
        let allocate_f32 = |rows: usize, columns: usize| -> OperationResult<Vec<f32>> {
            let capacity = rows.checked_mul(columns).ok_or_else(|| {
                OperationError::service_error("LMI build routing workspace size overflow")
            })?;
            let mut buffer = Vec::new();
            buffer.try_reserve_exact(capacity).map_err(|e| {
                OperationError::service_error(format!("LMI inference workspace allocation: {e}"))
            })?;
            Ok(buffer)
        };
        let mut buckets = Vec::new();
        buckets.try_reserve_exact(batch_capacity).map_err(|e| {
            OperationError::service_error(format!("LMI inference workspace allocation: {e}"))
        })?;
        let result = Self {
            router,
            input_dim,
            batch_capacity,
            values: allocate_f32(batch_capacity, width)?,
            output: allocate_f32(batch_capacity, width)?,
            buckets,
        };
        check_process_stopped(stopped)?;
        Ok(result)
    }

    /// Actual reusable workspace: two K×max(d,H,B) activation buffers plus
    /// K bucket identifiers. The caller owns the K×d gathered input buffer.
    pub(super) fn workspace_bytes(&self) -> usize {
        (self.values.capacity() + self.output.capacity()) * std::mem::size_of::<f32>()
            + self.buckets.capacity() * std::mem::size_of::<usize>()
    }

    pub(super) fn top_buckets(
        &mut self,
        inputs: &[f32],
        stopped: &AtomicBool,
    ) -> OperationResult<&[usize]> {
        check_process_stopped(stopped)?;
        if inputs.len() % self.input_dim != 0 {
            return Err(OperationError::service_error(
                "LMI batch router input has wrong dimension",
            ));
        }
        let rows = inputs.len() / self.input_dim;
        if rows > self.batch_capacity {
            return Err(OperationError::service_error(
                "LMI batch router input exceeds configured batch capacity",
            ));
        }
        if inputs.iter().any(|value| !value.is_finite()) {
            return Err(OperationError::service_error(
                "LMI router input has non-finite values",
            ));
        }
        self.values.clear();
        self.values.extend_from_slice(inputs);
        let mut columns = self.input_dim;
        for layer in &self.router.layers {
            check_process_stopped(stopped)?;
            match layer {
                RouterLayer::Linear(linear) => {
                    self.output.clear();
                    for input in self.values.chunks_exact(columns) {
                        check_process_stopped(stopped)?;
                        for (weights, &bias) in linear
                            .weights
                            .chunks_exact(linear.in_features)
                            .zip(&linear.bias)
                        {
                            // Preserve BuildRouter's ordered f32 reduction exactly.
                            let mut sum = bias;
                            for (&weight, &value) in weights.iter().zip(input) {
                                sum += weight * value;
                            }
                            if !sum.is_finite() {
                                return Err(OperationError::service_error(
                                    "LMI router produced non-finite activations/logits",
                                ));
                            }
                            self.output.push(sum);
                        }
                    }
                    columns = linear.out_features;
                    std::mem::swap(&mut self.values, &mut self.output);
                }
                RouterLayer::ReLU => self
                    .values
                    .iter_mut()
                    .for_each(|value| *value = value.max(0.0)),
            }
        }
        self.buckets.clear();
        for logits in self.values.chunks_exact(columns) {
            // Strict comparison preserves smaller-ID preference, including signed zero.
            let mut best = 0;
            for bucket in 1..logits.len() {
                if logits[bucket] > logits[best] {
                    best = bucket;
                }
            }
            self.buckets.push(best);
        }
        check_process_stopped(stopped)?;
        Ok(&self.buckets)
    }
}

#[cfg(test)]
mod build_router_tests {
    use rand::{RngExt, SeedableRng};

    use super::*;
    use crate::types::Distance;

    /// The pre-optimization query path: full finite validation, scalar forward, full sort.
    fn reference_top_buckets(router: &MlpRouter, query: &[f32], nprobe: usize) -> (Vec<usize>, Vec<f32>) {
        router.validate().unwrap();
        let mut values = query.to_vec();
        for layer in &router.layers {
            match layer {
                RouterLayer::Linear(l) => {
                    values = l
                        .weights
                        .chunks_exact(l.in_features)
                        .zip(&l.bias)
                        .map(|(row, &b)| {
                            let mut s = b;
                            for (&w, &v) in row.iter().zip(&values) {
                                s += w * v;
                            }
                            s
                        })
                        .collect();
                }
                RouterLayer::ReLU => values.iter_mut().for_each(|v| *v = v.max(0.0)),
            }
        }
        let mut ids: Vec<usize> = (0..values.len()).collect();
        ids.sort_by(|&a, &b| {
            if values[a] == values[b] {
                a.cmp(&b)
            } else {
                values[b].total_cmp(&values[a])
            }
        });
        ids.truncate(nprobe);
        (ids, values)
    }

    #[test]
    fn top_ids_equals_full_sort_including_ties_and_signed_zero() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        for len in [1usize, 2, 3, 17, 548, 3162] {
            for _ in 0..20 {
                // Coarse values force many exact ties; include +0.0 and -0.0.
                let logits: Vec<f32> = (0..len)
                    .map(|_| match rng.random_range(0..10) {
                        0 => 0.0,
                        1 => -0.0,
                        _ => rng.random_range(-4i32..4) as f32 * 0.5,
                    })
                    .collect();
                for nprobe in [1, len.div_ceil(3), len] {
                    let mut full: Vec<usize> = (0..len).collect();
                    full.sort_by(|&a, &b| {
                        if logits[a] == logits[b] {
                            a.cmp(&b)
                        } else {
                            logits[b].total_cmp(&logits[a])
                        }
                    });
                    full.truncate(nprobe);
                    assert_eq!(top_ids(&logits, nprobe), full, "len={len} nprobe={nprobe}");
                }
            }
        }
    }

    #[test]
    fn optimized_query_routing_matches_reference_up_to_summation_order() {
        // MLP (768 -> 64 -> 548) and single-layer centroid routers (768 -> 1024).
        let mut rng = rand::rngs::StdRng::seed_from_u64(11);
        let linear = |i: usize, o: usize, rng: &mut rand::rngs::StdRng| {
            RouterLayer::Linear(LinearLayer {
                in_features: i,
                out_features: o,
                weights: (0..i * o).map(|_| rng.random_range(-0.05f32..0.05)).collect(),
                bias: (0..o).map(|_| rng.random_range(-0.05f32..0.05)).collect(),
            })
        };
        let routers = [
            MlpRouter { layers: vec![linear(768, 64, &mut rng), RouterLayer::ReLU, linear(64, 548, &mut rng)] },
            MlpRouter { layers: vec![linear(768, 1024, &mut rng)] },
        ];
        for router in &routers {
            let buckets = router.output_dim().unwrap();
            for _ in 0..50 {
                let query: Vec<f32> = (0..768).map(|_| rng.random_range(-1f32..1.0)).collect();
                for nprobe in [1, 8, 64, buckets] {
                    let actual = router.top_buckets(&query, nprobe).unwrap();
                    let (expected, logits) = reference_top_buckets(router, &query, nprobe);
                    assert_eq!(actual.len(), expected.len());
                    for (a, e) in actual.iter().zip(&expected) {
                        // Identical except where float summation order swaps a near-tie.
                        assert!(
                            a == e || (logits[*a] - logits[*e]).abs() <= 1e-5 * (1.0 + logits[*e].abs()),
                            "rank differs beyond rounding: {a} vs {e}"
                        );
                    }
                }
            }
        }
        // Per-query errors are unchanged: bad dimensions, nprobe range, non-finite input.
        assert!(routers[1].top_buckets(&[0.0; 3], 1).is_err());
        assert!(routers[1].top_buckets(&vec![0.0; 768], 0).is_err());
        assert!(routers[1].top_buckets(&vec![f32::NAN; 768], 1).is_err());
        // A non-finite weight still fails the query through the per-output check.
        let mut bad = routers[1].clone();
        if let RouterLayer::Linear(l) = &mut bad.layers[0] {
            l.weights[5] = f32::INFINITY;
        }
        assert!(bad.top_buckets(&vec![0.1; 768], 1).is_err());
    }

    #[cfg(feature = "lmi-research")]
    #[test]
    fn profiled_bucket_selection_preserves_ties_and_order() {
        let router = MlpRouter {
            layers: vec![RouterLayer::Linear(LinearLayer {
                in_features: 2,
                out_features: 4,
                weights: vec![0.0; 8],
                bias: vec![1.0, 1.0, 0.5, 0.0],
            })],
        };
        let stopped = AtomicBool::new(false);
        let expected = router.top_buckets(&[1.0, 0.0], 3).unwrap();
        let (actual, _, _, _) = router
            .top_buckets_profiled(&[1.0, 0.0], 3, &stopped)
            .unwrap();
        assert_eq!(actual, expected);
        assert_eq!(actual, vec![0, 1, 2]);
        assert!(
            router
                .top_buckets_profiled(&[1.0, 0.0], 0, &stopped)
                .is_err()
        );
        assert!(
            router
                .top_buckets_profiled(&[1.0, 0.0], 3, &AtomicBool::new(true))
                .is_err()
        );
    }

    #[test]
    fn build_top1_matches_query_order_and_reuses_scratch() {
        let stopped = AtomicBool::new(false);
        let mut rng = rand::rngs::StdRng::seed_from_u64(43);
        for buckets in [1, 2, 64, 316] {
            let router = MlpRouter {
                layers: vec![
                    RouterLayer::Linear(LinearLayer {
                        in_features: 7,
                        out_features: 11,
                        weights: (0..77).map(|_| rng.random_range(-1.0..1.0)).collect(),
                        bias: vec![0.0; 11],
                    }),
                    RouterLayer::ReLU,
                    RouterLayer::Linear(LinearLayer {
                        in_features: 11,
                        out_features: buckets,
                        weights: (0..11 * buckets)
                            .map(|_| rng.random_range(-1.0..1.0))
                            .collect(),
                        bias: vec![0.0; buckets],
                    }),
                ],
            };
            let mut build = BuildRouter::new(&router, &stopped).unwrap();
            let capacities = (build.values.capacity(), build.output.capacity());
            for distance in [
                Distance::Cosine,
                Distance::Dot,
                Distance::Euclid,
                Distance::Manhattan,
            ] {
                for _ in 0..20 {
                    let row = distance.preprocess_vector::<f32>(
                        (0..7).map(|_| rng.random_range(-2.0..2.0)).collect(),
                    );
                    assert_eq!(
                        build.top_bucket(&row, &stopped).unwrap(),
                        router.top_buckets(&row, 1).unwrap()[0]
                    );
                }
            }
            assert_eq!(
                capacities,
                (build.values.capacity(), build.output.capacity())
            );
            assert!(build.top_bucket(&[], &stopped).is_err());
            assert!(build.top_bucket(&[f32::NAN; 7], &stopped).is_err());
        }
    }

    #[test]
    fn build_top1_ties_invalid_models_overflow_and_cancellation() {
        let stopped = AtomicBool::new(false);
        for bias in [vec![0.0, -0.0, 0.0], vec![1.0, 1.0, 0.0]] {
            let router = MlpRouter {
                layers: vec![RouterLayer::Linear(LinearLayer {
                    in_features: 1,
                    out_features: 3,
                    weights: vec![0.0; 3],
                    bias,
                })],
            };
            let mut build = BuildRouter::new(&router, &stopped).unwrap();
            assert_eq!(build.top_bucket(&[0.0], &stopped).unwrap(), 0);
            assert_eq!(
                build.top_bucket(&[0.0], &stopped).unwrap(),
                router.top_buckets(&[0.0], 1).unwrap()[0]
            );
            assert!(build.top_bucket(&[0.0], &AtomicBool::new(true)).is_err());
        }
        for router in [
            MlpRouter { layers: vec![] },
            MlpRouter {
                layers: vec![RouterLayer::ReLU],
            },
            MlpRouter {
                layers: vec![RouterLayer::Linear(LinearLayer {
                    in_features: 1,
                    out_features: 0,
                    weights: vec![],
                    bias: vec![],
                })],
            },
            MlpRouter {
                layers: vec![RouterLayer::Linear(LinearLayer {
                    in_features: 1,
                    out_features: 1,
                    weights: vec![f32::NAN],
                    bias: vec![0.0],
                })],
            },
        ] {
            assert!(BuildRouter::new(&router, &stopped).is_err());
        }
        let router = MlpRouter {
            layers: vec![RouterLayer::Linear(LinearLayer {
                in_features: 1,
                out_features: 1,
                weights: vec![f32::MAX],
                bias: vec![0.0],
            })],
        };
        assert!(BuildRouter::new(&router, &AtomicBool::new(true)).is_err());
        assert!(
            BuildRouter::new(&router, &stopped)
                .unwrap()
                .top_bucket(&[2.0], &stopped)
                .is_err()
        );
    }
}

#[cfg(test)]
mod build_batch_router_tests {
    use rand::{RngExt, SeedableRng};

    use super::*;

    fn router(buckets: usize) -> MlpRouter {
        let mut rng = rand::rngs::StdRng::seed_from_u64(91 + buckets as u64);
        MlpRouter {
            layers: vec![
                RouterLayer::Linear(LinearLayer {
                    in_features: 3,
                    out_features: 5,
                    weights: (0..15).map(|_| rng.random_range(-1.0..1.0)).collect(),
                    bias: (0..5).map(|_| rng.random_range(-1.0..1.0)).collect(),
                }),
                RouterLayer::ReLU,
                RouterLayer::Linear(LinearLayer {
                    in_features: 5,
                    out_features: buckets,
                    weights: (0..5 * buckets)
                        .map(|_| rng.random_range(-1.0..1.0))
                        .collect(),
                    bias: (0..buckets).map(|_| rng.random_range(-1.0..1.0)).collect(),
                }),
            ],
        }
    }

    #[test]
    fn batch_top1_is_scalar_identical_for_full_partial_and_empty_batches() {
        let stopped = AtomicBool::new(false);
        for buckets in [1, 2, 7, 64] {
            let router = router(buckets);
            let mut rng = rand::rngs::StdRng::seed_from_u64(103 + buckets as u64);
            let rows: Vec<Vec<f32>> = (0..5)
                .map(|_| (0..3).map(|_| rng.random_range(-2.0..2.0)).collect())
                .collect();
            let expected: Vec<usize> = rows
                .iter()
                .map(|row| {
                    BuildRouter::new(&router, &stopped)
                        .unwrap()
                        .top_bucket(row, &stopped)
                        .unwrap()
                })
                .collect();
            for capacity in [1, 2, 3, 8] {
                let mut batch = BuildBatchRouter::new(&router, capacity, &stopped).unwrap();
                assert!(batch.top_buckets(&[], &stopped).unwrap().is_empty());
                let mut actual = Vec::new();
                for chunk in rows.chunks(capacity) {
                    let inputs: Vec<f32> = chunk.iter().flatten().copied().collect();
                    actual.extend_from_slice(batch.top_buckets(&inputs, &stopped).unwrap());
                }
                assert_eq!(actual, expected, "buckets={buckets} capacity={capacity}");
            }
        }
    }

    #[test]
    fn batch_router_rejects_bad_inputs_and_observes_cancellation() {
        let router = router(3);
        let stopped = AtomicBool::new(false);
        assert!(BuildBatchRouter::new(&router, 0, &stopped).is_err());
        let mut batch = BuildBatchRouter::new(&router, 2, &stopped).unwrap();
        assert!(batch.top_buckets(&[1.0, 2.0], &stopped).is_err());
        assert!(batch.top_buckets(&[f32::NAN, 0.0, 0.0], &stopped).is_err());
        assert!(batch.top_buckets(&[0.0; 9], &stopped).is_err());
        assert!(
            batch
                .top_buckets(&[0.0; 3], &AtomicBool::new(true))
                .is_err()
        );
        assert!(batch.workspace_bytes() > 0);
    }
}
