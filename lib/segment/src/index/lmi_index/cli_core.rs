//! CLI Stage A (research/dli/cli/CLI_QDRANT_DESIGN.md §6b): the whole algorithm of CLI_SHARED_SPEC.md v2 on an
//! in-memory, frozen corpus. No segment, persistence or concurrency; maintenance rewrites this core's state
//! wholesale, which is never reported as an incremental-maintenance cost.
//!
//! Two routings share every maintenance rule:
//! * `Routing::Mlp`: the CLI router (d → hidden → |B|), fine-tuned with stored-label replay (spec §4.2–§4.3);
//! * `Routing::Centroid`: the diagnostic control of spec §8. Buckets route by cosine to their spherical k-means
//!   centroid; a split or recluster replaces centroids instead of fine-tuning. Entropy is not defined for this
//!   router, so its reclustering trigger is growth only (declared).

use std::sync::atomic::AtomicBool;
use std::time::Instant;

use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;

use super::cli::{
    DriftSignal, Trigger, dedrift_select, entropy_bits, grow_output, initial_buckets, recluster_k, routing_accuracy_loss,
    shrink_output, split_k, split_sample, training_sample, trigger,
};
use super::{LmiConfig, MlpRouter};
use crate::common::operation_error::{OperationError, OperationResult};

const KMEANS_ITERATIONS: usize = 20;
const LROUTE_SAMPLE: usize = 20_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum RoutingKind {
    Mlp,
    Centroid,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CliParams {
    pub b_max: usize,
    pub hidden: usize,
    pub build_epochs: usize,
    pub finetune_epochs: usize,
    pub batch_size: usize,
    pub seed: u64,
    pub signal: DriftSignal,
    pub routing: RoutingKind,
    /// k-means assignment threads (labels are bit-identical for every thread count).
    pub threads: usize,
    /// Replay size (spec §0): `Some(20)` = v3's ⌊0.02 · live_t⌋; `None` = v2's ⌊n_init / 20⌋.
    pub replay_permille: Option<usize>,
}

impl CliParams {
    /// Spec §2 and Table 3.2 defaults at a given b_max.
    pub fn thesis(b_max: usize, routing: RoutingKind, signal: DriftSignal) -> Self {
        Self { b_max, hidden: 128, build_epochs: 30, finetune_epochs: 20, batch_size: 256, seed: 42, signal, routing, threads: 8, replay_permille: Some(20) }
    }
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
enum Routing {
    Mlp(MlpRouter),
    /// One unit centroid per bucket.
    Centroid(Vec<Vec<f32>>),
}

/// What one maintenance step did (spec §7).
#[derive(Debug, Clone, serde::Serialize)]
pub struct MaintenanceRecord {
    pub buckets_before: usize,
    pub buckets_after: usize,
    pub live: usize,
    pub max_before: usize,
    pub max_after: usize,
    pub max_over_mean_before: f64,
    pub trigger: String,
    pub path: String,
    pub h_batch: Option<f64>,
    pub h_init: f64,
    pub split_buckets: usize,
    pub reclustered_buckets: usize,
    pub created: usize,
    pub removed: usize,
    pub reassigned: usize,
    pub replay: usize,
    pub train_rows: usize,
    pub train_seconds: f64,
    pub maintenance_seconds: f64,
    pub l_route: Option<f64>,
    pub residual_overflow: usize,
}

/// Where the core reads point vectors (normalized, as stored). Stage A uses a slice; Stage B (the LMI shell inside an
/// appendable segment) reads Qdrant's vector storage.
pub trait CliVectors {
    fn row(&self, id: u32) -> std::borrow::Cow<'_, [f32]>;
}

/// Stage A: row-major normalized vectors of every id that can ever be inserted (id = row).
pub struct SliceVectors<'a> {
    pub data: &'a [f32],
    pub dim: usize,
}

impl CliVectors for SliceVectors<'_> {
    fn row(&self, id: u32) -> std::borrow::Cow<'_, [f32]> {
        std::borrow::Cow::Borrowed(&self.data[id as usize * self.dim..(id as usize + 1) * self.dim])
    }
}

/// The persisted state of a core (Stage B; CLI_QDRANT_DESIGN.md §3). Bucket member lists are derived from `assign`
/// and `live` on load, so their order never affects behaviour: sampling sorts its input first.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct CliSnapshot {
    params: CliParams,
    dim: usize,
    routing: Routing,
    assign: Vec<u32>,
    live: Vec<bool>,
    buckets: usize,
    h_init: f64,
    buckets_last: usize,
    replay_fixed: usize,
    maintenances: u64,
    batch_entropy: Vec<f64>,
}

const SNAPSHOT_MAGIC: &[u8; 8] = b"QCLISTA1";

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

impl CliSnapshot {
    /// `QCLISTA1` · u64 payload length · u64 FNV-1a of the payload · bincode payload.
    pub fn to_bytes(&self) -> OperationResult<Vec<u8>> {
        let payload = bincode::serialize(self)
            .map_err(|e| OperationError::service_error(format!("CLI state encode: {e}")))?;
        let mut out = SNAPSHOT_MAGIC.to_vec();
        out.extend((payload.len() as u64).to_le_bytes());
        out.extend(fnv1a(&payload).to_le_bytes());
        out.extend(payload);
        Ok(out)
    }

    /// Rejects a wrong magic, a truncated or extended file, or a checksum mismatch (a torn write).
    pub fn from_bytes(bytes: &[u8]) -> OperationResult<Self> {
        let bad = |w: &str| OperationError::service_error(format!("CLI state rejected: {w}"));
        if bytes.len() < 24 || &bytes[..8] != SNAPSHOT_MAGIC {
            return Err(bad("magic"));
        }
        let len = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
        let sum = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
        let payload = &bytes[24..];
        if payload.len() != len {
            return Err(bad("length"));
        }
        if fnv1a(payload) != sum {
            return Err(bad("checksum"));
        }
        bincode::deserialize(payload).map_err(|e| bad(&format!("decode: {e}")))
    }
}

pub struct CliCore<V: CliVectors> {
    params: CliParams,
    dim: usize,
    vectors: V,
    routing: Routing,
    /// Bucket of each id (`u32::MAX` = not indexed).
    assign: Vec<u32>,
    live: Vec<bool>,
    /// Member ids per bucket; may hold dead ids until maintenance (lazy removal, spec §3).
    buckets: Vec<Vec<u32>>,
    h_init: f64,
    buckets_last: usize,
    /// v2 replay size, ⌊n_init / 20⌋, used when `params.replay_permille` is `None`.
    replay_fixed: usize,
    rng: StdRng,
    /// Completed maintenance steps. Each step reseeds `rng` from (seed, this count), so a reloaded core continues
    /// deterministically (G3).
    maintenances: u64,
    /// Entropies of the current batch's inserts (MLP only).
    batch_entropy: Vec<f64>,
    stopped: AtomicBool,
}


fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `dot(x, c)` for every centroid of `cs`, written to `out` (2026-12-08, insert speed). Eight centroids are summed
/// side by side, so the eight dependency chains overlap instead of each waiting on its own additions. Every sum
/// starts where `Iterator::sum` starts and adds the same rounded products in the same order (Rust never fuses a
/// multiply and an add), so each value is bit-identical to `dot`; the test `dots_match_dot_bitwise` checks it.
fn dots_into(x: &[f32], cs: &[Vec<f32>], out: &mut [f32]) {
    debug_assert_eq!(cs.len(), out.len());
    let init: f32 = std::iter::empty::<f32>().sum();
    let d = x.len();
    for (block, o) in cs.chunks(8).zip(out.chunks_mut(8)) {
        if block.len() == 8 && block.iter().all(|c| c.len() == d) {
            let r: [&[f32]; 8] = std::array::from_fn(|k| &block[k][..d]);
            let mut acc = [init; 8];
            for j in 0..d {
                let xj = x[j];
                for k in 0..8 {
                    acc[k] = acc[k] + xj * r[k][j];
                }
            }
            o.copy_from_slice(&acc);
        } else {
            for (c, v) in block.iter().zip(o.iter_mut()) {
                *v = dot(x, c);
            }
        }
    }
}

/// Bucket count from which the CLI write path scores buckets in parallel (`set_parallel_routing_min` lowers it in
/// tests and parity checks). Below it the per-insert work is too small to pay for the thread hand-off.
/// The default is set from `insert_routing_timing` (2026-12-08, 16 threads): centroid scoring in parallel is slower
/// than the sequential kernel at 3,409 buckets and 2.3x faster at 34,000; parallel MLP scoring is slower up to 34,000
/// outputs and 10x faster at 340,000. So centroids switch at 16,384 buckets and the MLP at 4x that.
static PAR_ROUTING_MIN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(16_384);
/// The MLP's threshold is this multiple of `PAR_ROUTING_MIN`.
const MLP_PAR_FACTOR: usize = 4;

/// Overrides the bucket count from which inserts score buckets in parallel (results never depend on it).
pub fn set_parallel_routing_min(buckets: usize) {
    PAR_ROUTING_MIN.store(buckets.max(1), std::sync::atomic::Ordering::Relaxed);
}

/// The CLI write path's thread pool, sized once from the first core's `params.threads` (CLI_THREADS in the harness).
fn routing_pool(threads: usize) -> &'static rayon::ThreadPool {
    static POOL: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads.max(1))
            .thread_name(|i| format!("cli-route-{i}"))
            .build()
            .expect("CLI routing thread pool")
    })
}

fn argmax(logits: &[f32]) -> usize {
    let mut best = 0;
    for (i, &z) in logits.iter().enumerate() {
        if z > logits[best] {
            best = i;
        }
    }
    best
}

impl<V: CliVectors> CliCore<V> {
    fn logits(&self, x: &[f32]) -> Vec<f32> {
        match &self.routing {
            Routing::Mlp(r) => r.forward(x).expect("router forward"),
            Routing::Centroid(c) => {
                let mut out = vec![0.0; c.len()];
                dots_into(x, c, &mut out);
                out
            }
        }
    }

    /// `logits` for the write path (inserts and maintenance re-placement): bit-identical values, with the buckets
    /// scored in parallel once there are at least `PAR_ROUTING_MIN` of them and `params.threads > 1`. Searches keep
    /// `logits`, since the evaluation already runs queries in parallel.
    fn logits_write(&self, x: &[f32]) -> Vec<f32> {
        use rayon::prelude::*;
        let base = PAR_ROUTING_MIN.load(std::sync::atomic::Ordering::Relaxed);
        let min = if matches!(self.routing, Routing::Mlp(_)) { base.saturating_mul(MLP_PAR_FACTOR) } else { base };
        if self.params.threads <= 1 || self.n_buckets() < min {
            return self.logits(x);
        }
        let pool = routing_pool(self.params.threads);
        match &self.routing {
            Routing::Mlp(r) => r.forward_parallel(x, min, pool).expect("router forward"),
            Routing::Centroid(c) => {
                let mut out = vec![0.0; c.len()];
                pool.install(|| {
                    out.par_chunks_mut(256).zip(c.par_chunks(256)).for_each(|(o, cs)| dots_into(x, cs, o));
                });
                out
            }
        }
    }

    fn n_buckets(&self) -> usize {
        self.buckets.len()
    }

    fn kmeans(&self, ids: &[u32], k: usize) -> OperationResult<(Vec<i64>, Vec<Vec<f32>>)> {
        let mut data = Vec::with_capacity(ids.len() * self.dim);
        for &id in ids {
            data.extend_from_slice(&*self.vectors.row(id));
        }
        let config = LmiConfig {
            n_buckets: k,
            sample_size: ids.len().max(k),
            kmeans_iterations: KMEANS_ITERATIONS,
            seed: self.params.seed,
            ..Default::default()
        };
        let (labels, centers, _) =
            super::spherical_kmeans::cluster_with_centers_qdrant(&data, self.dim, &config, self.params.threads, &self.stopped)?;
        let centers = centers.into_iter().map(|c| c.into_iter().map(|v| v as f32).collect()).collect();
        Ok((labels, centers))
    }

    fn train(&self, ids: &[u32], labels: &[i64], buckets: usize, epochs: usize, init: Option<&MlpRouter>) -> OperationResult<MlpRouter> {
        let mut data = Vec::with_capacity(ids.len() * self.dim);
        for &id in ids {
            data.extend_from_slice(&*self.vectors.row(id));
        }
        let config = LmiConfig {
            n_buckets: buckets,
            sample_size: ids.len().max(buckets),
            hidden_dim: self.params.hidden,
            epochs,
            batch_size: self.params.batch_size,
            seed: self.params.seed,
            ..Default::default()
        };
        let trained = super::training::train_labeled_from(&data, labels, self.dim, &config, init, &self.stopped, None)?;
        Ok(trained.native)
    }

    /// Spec §2 / v2 §0: build on `init_ids` (the first plan batch). Returns the build record.
    pub fn build(params: CliParams, dim: usize, vectors: V, capacity: usize, init_ids: &[u32]) -> OperationResult<(Self, MaintenanceRecord)> {
        let started = Instant::now();
        let n = init_ids.len();
        let b = initial_buckets(n, params.b_max);
        let s = training_sample(b, params.b_max, n);
        if s < b || s == n {
            return Err(OperationError::service_error(format!("CLI build rejected: S = {s}, B = {b}, n = {n} (v2 §0)")));
        }
        let mut rng = StdRng::seed_from_u64(params.seed);
        let mut order: Vec<u32> = init_ids.to_vec();
        order.sort_unstable();
        order.shuffle(&mut rng);
        let (sample, holdout) = order.split_at(s);
        let mut core = Self {
            dim,
            vectors,
            routing: Routing::Centroid(Vec::new()),
            assign: vec![u32::MAX; capacity],
            live: vec![false; capacity],
            buckets: vec![Vec::new(); b],
            h_init: 0.0,
            buckets_last: b,
            replay_fixed: n / 20,
            rng,
            maintenances: 0,
            batch_entropy: Vec::new(),
            stopped: AtomicBool::new(false),
            params,
        };
        let (labels, centers) = core.kmeans(sample, b)?;
        let train_started = Instant::now();
        core.routing = match core.params.routing {
            RoutingKind::Mlp => Routing::Mlp(core.train(sample, &labels, b, core.params.build_epochs, None)?),
            RoutingKind::Centroid => Routing::Centroid(centers),
        };
        let train_seconds = train_started.elapsed().as_secs_f64();
        if core.params.routing == RoutingKind::Mlp {
            let h: f64 = holdout.iter().map(|&id| entropy_bits(&core.logits(&*core.vectors.row(id)))).sum();
            core.h_init = h / holdout.len() as f64;
        }
        for &id in init_ids {
            core.place(id);
        }
        let sizes = core.census();
        let rec = MaintenanceRecord {
            buckets_before: 0,
            buckets_after: b,
            live: n,
            max_before: 0,
            max_after: sizes.iter().copied().max().unwrap_or(0),
            max_over_mean_before: 0.0,
            trigger: "build".into(),
            path: "build".into(),
            h_batch: None,
            h_init: core.h_init,
            split_buckets: 0,
            reclustered_buckets: 0,
            created: b,
            removed: 0,
            reassigned: n,
            replay: 0,
            train_rows: s,
            train_seconds,
            maintenance_seconds: started.elapsed().as_secs_f64(),
            l_route: None,
            residual_overflow: sizes.iter().filter(|&&x| x > core.params.b_max).count(),
        };
        Ok((core, rec))
    }

    fn ensure(&mut self, id: u32) {
        if id as usize >= self.assign.len() {
            let n = (id as usize + 1).max(self.assign.len() * 2);
            self.assign.resize(n, u32::MAX);
            self.live.resize(n, false);
        }
    }

    fn place(&mut self, id: u32) {
        let z = self.logits_write(&*self.vectors.row(id));
        self.place_with(id, &z);
    }

    /// Places `id` by the argmax of logits already computed for its vector under the current router.
    fn place_with(&mut self, id: u32, z: &[f32]) {
        self.ensure(id);
        let bucket = argmax(z);
        self.assign[id as usize] = bucket as u32;
        self.live[id as usize] = true;
        self.buckets[bucket].push(id);
    }

    /// Spec §3: insert by argmax; records the entropy under the current (pre-maintenance) router. The logits are
    /// computed once and used for both (2026-12-08; before, the MLP ran twice per insert with the same result).
    pub fn insert(&mut self, ids: &[u32]) {
        for &id in ids {
            self.ensure(id);
            assert!(!self.live[id as usize], "id {id} inserted twice");
            let z = self.logits_write(&*self.vectors.row(id));
            if self.params.routing == RoutingKind::Mlp {
                self.batch_entropy.push(entropy_bits(&z));
            }
            self.place_with(id, &z);
        }
    }

    /// Spec §3: delete marks dead; bucket lists keep the id until maintenance (lazy removal).
    pub fn delete(&mut self, ids: &[u32]) {
        for &id in ids {
            assert!(self.live[id as usize], "id {id} deleted while not live");
            self.unplace(id);
        }
    }

    /// Removes a live id from its bucket list as well as marking it dead. A stale list entry would otherwise be
    /// counted twice if the same id is later placed into the same bucket (an upsert, or WAL replay of delete then
    /// insert). Found by `cli_core_snapshot_restore_twin`. Empty buckets are still removed only at maintenance.
    fn unplace(&mut self, id: u32) {
        let b = self.assign[id as usize];
        if (b as usize) < self.buckets.len() {
            self.buckets[b as usize].retain(|&x| x != id);
        }
        self.live[id as usize] = false;
        self.assign[id as usize] = u32::MAX;
    }

    /// Stage B write path (`VectorIndex::update_vector`): `Some` routes the (new) vector, replacing any previous
    /// placement of `id` (spec §3: an update is a delete then an insert); `None` removes it. Idempotent for WAL
    /// replay: re-applying the same operation leaves the same state.
    pub fn upsert(&mut self, id: u32, present: bool) {
        self.ensure(id);
        if self.live[id as usize] {
            self.unplace(id);
        }
        if present {
            self.insert(&[id]);
        }
    }

    pub fn is_live(&self, id: u32) -> bool {
        self.live.get(id as usize).copied().unwrap_or(false)
    }

    /// The persisted state (Stage B). Bucket lists are not stored: `restore` derives them from `assign` and `live`.
    pub fn snapshot(&self) -> CliSnapshot {
        CliSnapshot {
            params: self.params.clone(),
            dim: self.dim,
            routing: self.routing.clone(),
            assign: self.assign.clone(),
            live: self.live.clone(),
            buckets: self.n_buckets(),
            h_init: self.h_init,
            buckets_last: self.buckets_last,
            replay_fixed: self.replay_fixed,
            maintenances: self.maintenances,
            batch_entropy: self.batch_entropy.clone(),
        }
    }

    pub fn restore(snap: CliSnapshot, vectors: V) -> OperationResult<Self> {
        let mut buckets = vec![Vec::new(); snap.buckets];
        for (id, (&b, &l)) in snap.assign.iter().zip(&snap.live).enumerate() {
            if l {
                let b = b as usize;
                if b >= buckets.len() {
                    return Err(OperationError::service_error("CLI state: assignment outside the bucket directory"));
                }
                buckets[b].push(id as u32);
            }
        }
        let core = Self {
            rng: StdRng::seed_from_u64(snap.params.seed),
            params: snap.params,
            dim: snap.dim,
            vectors,
            routing: snap.routing,
            assign: snap.assign,
            live: snap.live,
            buckets,
            h_init: snap.h_init,
            buckets_last: snap.buckets_last,
            replay_fixed: snap.replay_fixed,
            maintenances: snap.maintenances,
            batch_entropy: snap.batch_entropy,
            stopped: AtomicBool::new(false),
        };
        core.check_membership()?;
        Ok(core)
    }

    fn live_members(&self, bucket: usize) -> Vec<u32> {
        self.buckets[bucket].iter().copied().filter(|&id| self.live[id as usize] && self.assign[id as usize] == bucket as u32).collect()
    }

    /// Live size of every allocated bucket.
    pub fn census(&self) -> Vec<usize> {
        (0..self.n_buckets()).map(|b| self.live_members(b).len()).collect()
    }

    fn sample_without_replacement(&mut self, ids: &[u32], n: usize) -> Vec<u32> {
        let mut v = ids.to_vec();
        // Sorted first, so the sample depends only on the set of ids, never on bucket-list order (reload-safe).
        v.sort_unstable();
        v.shuffle(&mut self.rng);
        v.truncate(n);
        v.sort_unstable();
        v
    }

    /// v2 §0, §4.2: replay quotas over the eligible (non-affected, non-empty) buckets, ascending; labels = stored.
    fn replay(&mut self, affected: &[usize]) -> (Vec<u32>, Vec<i64>) {
        let sizes = self.census();
        let eligible: Vec<usize> = (0..sizes.len()).filter(|b| !affected.contains(b) && sizes[*b] > 0).collect();
        let live: usize = sizes.iter().sum();
        let want = match self.params.replay_permille {
            Some(permille) => live * permille / 1000,
            None => self.replay_fixed,
        };
        if eligible.is_empty() || want == 0 {
            return (Vec::new(), Vec::new());
        }
        let target = want.min(eligible.iter().map(|&b| sizes[b]).sum());
        let mut quota = vec![0usize; eligible.len()];
        let mut left = target;
        while left > 0 {
            let open: Vec<usize> = (0..eligible.len()).filter(|&i| quota[i] < sizes[eligible[i]]).collect();
            if open.is_empty() {
                break;
            }
            let each = (left / open.len()).max(1);
            for &i in &open {
                if left == 0 {
                    break;
                }
                let give = each.min(sizes[eligible[i]] - quota[i]).min(left);
                quota[i] += give;
                left -= give;
            }
        }
        let (mut ids, mut labels) = (Vec::new(), Vec::new());
        for (i, &b) in eligible.iter().enumerate() {
            let members = self.live_members(b);
            for id in self.sample_without_replacement(&members, quota[i]) {
                ids.push(id);
                labels.push(b as i64);
            }
        }
        (ids, labels)
    }

    /// Spec §4 / v2 §0: one maintenance step after a committed plan batch.
    pub fn maintain(&mut self) -> OperationResult<MaintenanceRecord> {
        let started = Instant::now();
        // One RNG stream per maintenance step, derived from (seed, step), so a reloaded core continues identically.
        self.maintenances += 1;
        self.rng = StdRng::seed_from_u64(self.params.seed ^ self.maintenances.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let sizes = self.census();
        let live: usize = sizes.iter().sum();
        let b0 = self.n_buckets();
        let max_before = sizes.iter().copied().max().unwrap_or(0);
        let h_batch = (!self.batch_entropy.is_empty()).then(|| self.batch_entropy.iter().sum::<f64>() / self.batch_entropy.len() as f64);
        self.batch_entropy.clear();
        // The centroid control has no entropy: its drift signal is growth only (spec §8, declared).
        let fired = if live == 0 {
            Trigger::None
        } else {
            match (self.params.routing, self.params.signal, h_batch) {
                (RoutingKind::Centroid, _, _) => trigger(DriftSignal::Entropy, f64::NEG_INFINITY, 0.0, &sizes, self.buckets_last),
                (_, DriftSignal::Entropy, None) => trigger(DriftSignal::Entropy, f64::NEG_INFINITY, 0.0, &sizes, self.buckets_last),
                (_, signal, h) => trigger(signal, h.unwrap_or(f64::NEG_INFINITY), self.h_init, &sizes, self.buckets_last),
            }
        };
        let mut rec = MaintenanceRecord {
            buckets_before: b0,
            buckets_after: b0,
            live,
            max_before,
            max_after: max_before,
            max_over_mean_before: if live > 0 { max_before as f64 * b0 as f64 / live as f64 } else { 0.0 },
            trigger: format!("{fired:?}"),
            path: "none".into(),
            h_batch,
            h_init: self.h_init,
            split_buckets: 0,
            reclustered_buckets: 0,
            created: 0,
            removed: 0,
            reassigned: 0,
            replay: 0,
            train_rows: 0,
            train_seconds: 0.0,
            maintenance_seconds: 0.0,
            l_route: None,
            residual_overflow: 0,
        };
        // Selected buckets and, per selected group, (sample ids, k-means labels local to the group, centers).
        let recluster = fired != Trigger::None;
        let (affected, groups): (Vec<usize>, Vec<(Vec<usize>, Vec<u32>, Vec<i64>, Vec<Vec<f32>>)>) = if recluster {
            let sel = dedrift_select(&sizes, self.params.b_max);
            if sel.is_empty() {
                (Vec::new(), Vec::new())
            } else {
                let pooled: Vec<u32> = sel.iter().flat_map(|&b| self.live_members(b)).collect();
                let (k_new, samp) = recluster_k(pooled.len(), self.params.b_max);
                if k_new > samp {
                    return Err(OperationError::service_error("CLI recluster rejected: more clusters than samples (v2 §0)"));
                }
                let sample = self.sample_without_replacement(&pooled, samp);
                let (labels, centers) = self.kmeans(&sample, k_new)?;
                (sel.clone(), vec![(sel, sample, labels, centers)])
            }
        } else {
            let overflow: Vec<usize> = (0..b0).filter(|&b| sizes[b] > self.params.b_max).collect();
            let mut groups = Vec::new();
            for &b in &overflow {
                let k = split_k(sizes[b], self.params.b_max).unwrap();
                let members = self.live_members(b);
                let sample = self.sample_without_replacement(&members, split_sample(members.len(), k));
                let (labels, centers) = self.kmeans(&sample, k)?;
                groups.push((vec![b], sample, labels, centers));
            }
            (overflow, groups)
        };
        if affected.is_empty() {
            rec.path = "none".into();
            rec.maintenance_seconds = started.elapsed().as_secs_f64();
            return Ok(rec);
        }
        rec.path = if recluster { "recluster".into() } else { "split".into() };
        if recluster {
            rec.reclustered_buckets = affected.len();
        } else {
            rec.split_buckets = affected.len();
        }
        // Map each group's local clusters to stable bucket ids: the group's own ids first (ascending), then new ids;
        // new output rows copy their donor (spec §4.2 parent; §4.3 pre-maintenance argmax of the centroid).
        let mut train_ids = Vec::new();
        let mut train_labels = Vec::new();
        let mut new_router = match &self.routing {
            Routing::Mlp(r) => Some(r.clone()),
            Routing::Centroid(_) => None,
        };
        let mut new_centers = match &self.routing {
            Routing::Centroid(c) => Some(c.clone()),
            Routing::Mlp(_) => None,
        };
        let mut next = b0;
        for (own, sample, labels, centers) in &groups {
            let mut target = Vec::with_capacity(centers.len());
            for (c, center) in centers.iter().enumerate() {
                if c < own.len() {
                    target.push(own[c]);
                    if let Some(cs) = new_centers.as_mut() {
                        cs[own[c]] = center.clone();
                    }
                } else {
                    let donor = if recluster { argmax(&self.logits(center)) } else { own[0] };
                    if let Some(r) = new_router.as_mut() {
                        grow_output(r, donor, 1)?;
                    }
                    if let Some(cs) = new_centers.as_mut() {
                        cs.push(center.clone());
                    }
                    target.push(next);
                    next += 1;
                }
            }
            for (&id, &l) in sample.iter().zip(labels) {
                train_ids.push(id);
                train_labels.push(target[l as usize] as i64);
            }
        }
        rec.created = next - b0;
        self.buckets.resize(next, Vec::new());
        // Fine-tune the MLP from its current (grown) weights on the group samples plus stored-label replay.
        let train_started = Instant::now();
        if let Some(r) = new_router.take() {
            let (rids, rlabels) = self.replay(&affected);
            rec.replay = rids.len();
            train_ids.extend(rids);
            train_labels.extend(rlabels);
            rec.train_rows = train_ids.len();
            let tuned = self.train(&train_ids, &train_labels, next, self.params.finetune_epochs, Some(&r))?;
            self.routing = Routing::Mlp(tuned);
        } else if let Some(cs) = new_centers.take() {
            self.routing = Routing::Centroid(cs);
        }
        rec.train_seconds = train_started.elapsed().as_secs_f64();
        // Reinsert the affected buckets' live points by argmax over the full new router; untouched points stay.
        // The L_route probe is drawn from the untouched points before any mover can enter an untouched bucket.
        let untouched: Vec<u32> =
            (0..b0).filter(|b| !affected.contains(b)).flat_map(|b| self.live_members(b)).collect();
        let probe = self.sample_without_replacement(&untouched, LROUTE_SAMPLE);
        let stored: Vec<usize> = probe.iter().map(|&id| self.assign[id as usize] as usize).collect();
        let movers: Vec<u32> = affected.iter().flat_map(|&b| self.live_members(b)).collect();
        for &b in &affected {
            self.buckets[b].clear();
        }
        for &id in &movers {
            self.place(id);
        }
        rec.reassigned = movers.len();
        let now: Vec<usize> = probe.iter().map(|&id| argmax(&self.logits(&*self.vectors.row(id)))).collect();
        rec.l_route = (!probe.is_empty() && self.params.routing == RoutingKind::Mlp).then(|| routing_accuracy_loss(&stored, &now));
        // Lazy removal: compact lists, then drop empty buckets and their neurons (never all of them).
        for b in 0..self.n_buckets() {
            let keep = self.live_members(b);
            self.buckets[b] = keep;
        }
        let empty: Vec<usize> = (0..self.n_buckets()).filter(|&b| self.buckets[b].is_empty()).collect();
        if !empty.is_empty() && empty.len() < self.n_buckets() {
            let map: Vec<Option<usize>> = match &mut self.routing {
                Routing::Mlp(r) => shrink_output(r, &empty)?,
                Routing::Centroid(cs) => {
                    let mut map = vec![None; cs.len()];
                    let mut kept = Vec::new();
                    for (b, c) in cs.drain(..).enumerate() {
                        if !empty.contains(&b) {
                            map[b] = Some(kept.len());
                            kept.push(c);
                        }
                    }
                    *cs = kept;
                    map
                }
            };
            let old = std::mem::take(&mut self.buckets);
            self.buckets = vec![Vec::new(); old.len() - empty.len()];
            for (b, members) in old.into_iter().enumerate() {
                if let Some(nb) = map[b] {
                    for &id in &members {
                        self.assign[id as usize] = nb as u32;
                    }
                    self.buckets[nb] = members;
                }
            }
            rec.removed = empty.len();
        }
        if recluster {
            self.buckets_last = self.n_buckets();
        }
        let after = self.census();
        rec.buckets_after = after.len();
        rec.max_after = after.iter().copied().max().unwrap_or(0);
        rec.residual_overflow = after.iter().filter(|&&x| x > self.params.b_max).count();
        self.check_membership()?;
        rec.maintenance_seconds = started.elapsed().as_secs_f64();
        Ok(rec)
    }

    /// G2: every live id is in exactly one bucket (its assigned one) and the sizes sum to the live count.
    pub fn check_membership(&self) -> OperationResult<()> {
        let mut seen = vec![false; self.live.len()];
        let mut total = 0usize;
        for (b, members) in self.buckets.iter().enumerate() {
            for &id in members {
                if !self.live[id as usize] || self.assign[id as usize] != b as u32 {
                    continue;
                }
                if seen[id as usize] {
                    return Err(OperationError::service_error(format!("G2: id {id} in two buckets")));
                }
                seen[id as usize] = true;
                total += 1;
            }
        }
        let live = self.live.iter().filter(|&&l| l).count();
        if total != live || self.live.iter().zip(&seen).any(|(&l, &s)| l != s) {
            return Err(OperationError::service_error(format!("G2: {total} placed vs {live} live")));
        }
        if let Routing::Mlp(r) = &self.routing
            && r.output_dim()? != self.n_buckets()
        {
            return Err(OperationError::service_error("G2: router outputs differ from the bucket directory"));
        }
        if let Routing::Centroid(c) = &self.routing
            && c.len() != self.n_buckets()
        {
            return Err(OperationError::service_error("G2: centroids differ from the bucket directory"));
        }
        Ok(())
    }

    /// Spec §1: whole buckets by logit (ties by lower id) until the live candidates reach each budget. Returns, per
    /// budget (ascending), the vectors scored and the top `k` ids by cosine (ties by lower id).
    pub fn search(&self, query: &[f32], budgets: &[usize], k: usize) -> Vec<(usize, Vec<u32>)> {
        self.search_scored(query, budgets, k, &|_| true)
            .into_iter()
            .map(|(n, top)| (n, top.into_iter().map(|(id, _)| id).collect()))
            .collect()
    }

    /// As `search`, with scores, and with an extra visibility test applied before a candidate consumes budget or is
    /// scored (spec v2 §0; Stage B passes Qdrant's id-tracker and storage deletion flags).
    pub fn search_scored(
        &self,
        query: &[f32],
        budgets: &[usize],
        k: usize,
        visible: &dyn Fn(u32) -> bool,
    ) -> Vec<(usize, Vec<(u32, f32)>)> {
        let z = self.logits(query);
        let mut order: Vec<usize> = (0..z.len()).collect();
        order.sort_by(|&a, &b| z[b].total_cmp(&z[a]).then(a.cmp(&b)));
        let mut scored: Vec<(f32, u32)> = Vec::new();
        let mut out = Vec::with_capacity(budgets.len());
        let mut bi = 0;
        let top = |scored: &[(f32, u32)]| {
            let mut v = scored.to_vec();
            v.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            v.truncate(k);
            v.into_iter().map(|(s, id)| (id, s)).collect::<Vec<_>>()
        };
        for b in order {
            for &id in &self.buckets[b] {
                if self.live[id as usize] && self.assign[id as usize] == b as u32 && visible(id) {
                    scored.push((dot(query, &*self.vectors.row(id)), id));
                }
            }
            while bi < budgets.len() && scored.len() >= budgets[bi] {
                out.push((scored.len(), top(&scored)));
                bi += 1;
            }
            if bi == budgets.len() {
                break;
            }
        }
        while bi < budgets.len() {
            out.push((scored.len(), top(&scored)));
            bi += 1;
        }
        out
    }

    /// A14.4: the candidates the router selects at width `width`, filter-agnostic, as `search_scored` selects them:
    /// whole buckets by logit (ties by lower id) until the visible live candidates reach `width`. In selection order.
    pub fn select_candidates(&self, query: &[f32], width: usize, visible: &dyn Fn(u32) -> bool) -> Vec<u32> {
        let z = self.logits(query);
        let mut order: Vec<usize> = (0..z.len()).collect();
        order.sort_by(|&a, &b| z[b].total_cmp(&z[a]).then(a.cmp(&b)));
        let mut out = Vec::new();
        for b in order {
            if out.len() >= width {
                break;
            }
            for &id in &self.buckets[b] {
                if self.live[id as usize] && self.assign[id as usize] == b as u32 && visible(id) {
                    out.push(id);
                }
            }
        }
        out
    }

    /// A14.4: every visible live id, ascending (the exact plan's population before the filter).
    pub fn visible_live_ids(&self, visible: &dyn Fn(u32) -> bool) -> Vec<u32> {
        (0..self.live.len() as u32).filter(|&id| self.live[id as usize] && visible(id)).collect()
    }

    /// A14.4: the top `k` of `ids` by cosine (ties by lower id), as `search_scored` ranks.
    pub fn score_top(&self, query: &[f32], ids: &[u32], k: usize) -> Vec<(u32, f32)> {
        let mut v: Vec<(f32, u32)> = ids.iter().map(|&id| (dot(query, &*self.vectors.row(id)), id)).collect();
        v.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        v.truncate(k);
        v.into_iter().map(|(s, id)| (id, s)).collect()
    }

    /// Stage B: Qdrant deletes never reach the vector index (CLI_QDRANT_DESIGN.md F2). Before maintenance, every id
    /// the core still holds as live but that is no longer `visible` is deleted, so censuses are live counts.
    /// Returns the number removed.
    pub fn sync_visibility(&mut self, visible: &dyn Fn(u32) -> bool) -> usize {
        let gone: Vec<u32> =
            (0..self.live.len() as u32).filter(|&id| self.live[id as usize] && !visible(id)).collect();
        for &id in &gone {
            self.unplace(id);
        }
        gone.len()
    }

    /// Live ids (ascending), for G2 reconciliation with the segment.
    pub fn live_ids(&self) -> Vec<u32> {
        (0..self.live.len() as u32).filter(|&id| self.live[id as usize]).collect()
    }

    pub fn buckets(&self) -> usize {
        self.n_buckets()
    }
}

#[cfg(test)]
mod insert_speed_tests {
    //! 2026-12-08: the faster write path must give bit-identical routing scores.
    use super::*;
    use crate::index::lmi_index::{LinearLayer, RouterLayer};

    fn rng(seed: u64) -> impl FnMut() -> f32 {
        let mut x = seed | 1;
        move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % 20_001) as f32 / 10_000.0 - 1.0
        }
    }

    #[test]
    fn dots_match_dot_bitwise() {
        let mut r = rng(0x5EED);
        for d in [1usize, 7, 8, 768] {
            let x: Vec<f32> = (0..d).map(|_| r()).collect();
            for n in [0usize, 1, 7, 8, 9, 16, 23, 257] {
                let cs: Vec<Vec<f32>> = (0..n).map(|_| (0..d).map(|_| r()).collect()).collect();
                let mut out = vec![0.0; n];
                dots_into(&x, &cs, &mut out);
                for (c, v) in cs.iter().zip(&out) {
                    assert_eq!(v.to_bits(), dot(&x, c).to_bits(), "d {d} n {n}");
                }
            }
        }
        // Signed zero: an all-zero product sum keeps `Iterator::sum`'s sign.
        let (x, cs) = (vec![0.0f32; 8], vec![vec![-0.0f32; 8]; 8]);
        let mut out = vec![1.0; 8];
        dots_into(&x, &cs, &mut out);
        assert!(out.iter().all(|v| v.to_bits() == dot(&x, &cs[0]).to_bits()));
    }

    #[test]
    fn forward_parallel_matches_forward_bitwise() {
        let mut r = rng(0xF00D);
        let (d, h, b) = (768, 128, 5_000);
        let lin = |i: usize, o: usize, r: &mut dyn FnMut() -> f32| LinearLayer {
            in_features: i,
            out_features: o,
            weights: (0..i * o).map(|_| r() * 0.05).collect(),
            bias: (0..o).map(|_| r() * 0.1).collect(),
        };
        let router = MlpRouter {
            layers: vec![RouterLayer::Linear(lin(d, h, &mut r)), RouterLayer::ReLU, RouterLayer::Linear(lin(h, b, &mut r))],
        };
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        for _ in 0..5 {
            let x: Vec<f32> = (0..d).map(|_| r()).collect();
            let want = router.forward(&x).unwrap();
            for min in [1, 100, 4_096, usize::MAX] {
                let got = router.forward_parallel(&x, min, &pool).unwrap();
                assert_eq!(got.len(), want.len());
                assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "min_rows {min}");
            }
        }
        assert!(router.forward_parallel(&[0.0; 3], 1, &pool).is_err(), "wrong dimension rejected");
    }

    /// Timing only (run with --ignored --nocapture): per-insert routing cost, old path against the new one.
    #[test]
    #[ignore]
    fn insert_routing_timing() {
        use std::time::Instant;
        let mut r = rng(0xBEEF);
        let d = 768;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(16).build().unwrap();
        let reps = 200;
        let xs: Vec<Vec<f32>> = (0..reps).map(|_| (0..d).map(|_| r()).collect()).collect();
        for b in [3_409usize, 34_000, 340_000] {
            let cs: Vec<Vec<f32>> = (0..b).map(|_| (0..d).map(|_| r()).collect()).collect();
            let t = Instant::now();
            let mut sink = 0.0f32;
            for x in &xs { let z: Vec<f32> = cs.iter().map(|c| dot(x, c)).collect(); sink += z[0]; }
            let old = t.elapsed().as_secs_f64() / reps as f64;
            let t = Instant::now();
            for x in &xs { let mut o = vec![0.0; b]; dots_into(x, &cs, &mut o); sink += o[0]; }
            let kern = t.elapsed().as_secs_f64() / reps as f64;
            let t = Instant::now();
            for x in &xs {
                let mut o = vec![0.0; b];
                pool.install(|| { use rayon::prelude::*; o.par_chunks_mut(256).zip(cs.par_chunks(256)).for_each(|(o, c)| dots_into(x, c, o)); });
                sink += o[0];
            }
            let par = t.elapsed().as_secs_f64() / reps as f64;
            println!("centroid B={b}: old {:.3} ms, kernel {:.3} ms ({:.1}x), kernel+16 threads {:.3} ms ({:.1}x) [{sink}]",
                old * 1e3, kern * 1e3, old / kern, par * 1e3, old / par);
        }
        for b in [3_436usize, 34_000, 340_000] {
            let lin = |i: usize, o: usize, r: &mut dyn FnMut() -> f32| LinearLayer {
                in_features: i, out_features: o,
                weights: (0..i * o).map(|_| r() * 0.05).collect(), bias: (0..o).map(|_| r() * 0.1).collect(),
            };
            let router = MlpRouter { layers: vec![RouterLayer::Linear(lin(d, 128, &mut r)), RouterLayer::ReLU, RouterLayer::Linear(lin(128, b, &mut r))] };
            let t = Instant::now();
            for x in &xs { let a = router.forward(x).unwrap(); let c = router.forward(x).unwrap(); assert_eq!(a.len(), c.len()); }
            let old = t.elapsed().as_secs_f64() / reps as f64;
            let t = Instant::now();
            for x in &xs { let _ = router.forward_parallel(x, 2048, &pool).unwrap(); }
            let new = t.elapsed().as_secs_f64() / reps as f64;
            println!("MLP B={b}: old (two forwards) {:.3} ms, once + 16 threads {:.3} ms ({:.1}x)", old * 1e3, new * 1e3, old / new);
        }
    }
}
