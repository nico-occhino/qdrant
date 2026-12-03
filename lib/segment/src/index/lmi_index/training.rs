//! Build-only CPU training. No HDF5, Python orchestration or standalone scoring.
use std::sync::Once;
use std::sync::atomic::AtomicBool;

use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{RngExt, SeedableRng};
use tch::nn::{Module, OptimizerConfig};
use tch::{Device, Tensor, nn};

use super::{LinearLayer, LmiConfig, MlpRouter, RouterLayer};
use crate::common::operation_error::{OperationError, OperationResult, check_process_stopped};
use crate::types::Distance;

fn torch_error(err: tch::TchError) -> OperationError {
    OperationError::service_error(format!("LMI training: {err}"))
}

/// Retained only during index construction; persistence still exports native weights.
pub(super) struct TrainedRouter {
    pub(super) native: MlpRouter,
    first: nn::Linear,
    /// `None` for the single-layer exact spherical-centroid router (research IVF).
    last: Option<nn::Linear>,
    _store: nn::VarStore,
    input_dim: usize,
    bucket_count: usize,
}

impl TrainedRouter {
    fn logits(&self, x: &Tensor) -> Tensor {
        tch::no_grad(|| match &self.last {
            Some(last) => last.forward(&self.first.forward(x).relu()),
            None => self.first.forward(x),
        })
    }

    /// Torch mirror of an already-trained two-layer native router, so a reused router
    /// assigns postings through exactly the same tie-safe path as a freshly trained one.
    pub(super) fn from_native(native: MlpRouter) -> OperationResult<Self> {
        torch_thread_policy();
        let [
            RouterLayer::Linear(a),
            RouterLayer::ReLU,
            RouterLayer::Linear(b),
        ] = native.layers.as_slice()
        else {
            return Err(OperationError::service_error(
                "Expected a two-layer LMI router",
            ));
        };
        let (input_dim, bucket_count) = native.validate()?;
        let store = nn::VarStore::new(Device::Cpu);
        let mut first = nn::linear(
            &store.root() / "hidden",
            a.in_features as i64,
            a.out_features as i64,
            Default::default(),
        );
        let mut last = nn::linear(
            &store.root() / "output",
            b.in_features as i64,
            b.out_features as i64,
            Default::default(),
        );
        let copy = |layer: &mut nn::Linear,
                    weights: &[f32],
                    bias: &[f32],
                    outputs: usize,
                    inputs: usize|
         -> OperationResult<()> {
            tch::no_grad(|| -> Result<(), tch::TchError> {
                layer.ws.f_copy_(
                    &Tensor::f_from_slice(weights)?.f_reshape([outputs as i64, inputs as i64])?,
                )?;
                layer
                    .bs
                    .as_mut()
                    .unwrap()
                    .f_copy_(&Tensor::f_from_slice(bias)?)?;
                Ok(())
            })
            .map_err(torch_error)
        };
        copy(
            &mut first,
            &a.weights,
            &a.bias,
            a.out_features,
            a.in_features,
        )?;
        copy(
            &mut last,
            &b.weights,
            &b.bias,
            b.out_features,
            b.in_features,
        )?;
        Ok(Self {
            native,
            first,
            last: Some(last),
            _store: store,
            input_dim,
            bucket_count,
        })
    }

    /// Diagnostic only: expose raw Torch logits for margin and rank analysis.
    #[cfg(test)]
    pub(super) fn logits_for_test(
        &self,
        inputs: &[f32],
    ) -> OperationResult<(Vec<f32>, Vec<usize>)> {
        if !inputs.len().is_multiple_of(self.input_dim) || inputs.iter().any(|v| !v.is_finite()) {
            return Err(OperationError::service_error(
                "Invalid LMI diagnostic input",
            ));
        }
        let rows = inputs.len() / self.input_dim;
        let x = Tensor::f_from_slice(inputs)
            .and_then(|t| t.f_reshape([rows as i64, self.input_dim as i64]))
            .map_err(torch_error)?;
        let logits = self.logits(&x);
        let ids = Vec::<i64>::try_from(logits.argmax(-1, false)).map_err(torch_error)?;
        let ids = ids.into_iter().map(|v| v as usize).collect();
        let values =
            Vec::<f32>::try_from(logits.f_view([-1]).map_err(torch_error)?).map_err(torch_error)?;
        Ok((values, ids))
    }

    /// Experimental build-only fast path. Verify ambiguous rows with the
    /// unchanged native arithmetic and smaller-ID tie rule.
    pub(super) fn top_buckets_tie_safe(
        &self,
        inputs: &[f32],
        stopped: &AtomicBool,
        native: &mut super::routing::BuildRouter<'_>,
    ) -> OperationResult<(Vec<usize>, usize)> {
        check_process_stopped(stopped)?;
        let (dim, buckets) = (self.input_dim, self.bucket_count);
        if !inputs.len().is_multiple_of(dim) || inputs.iter().any(|v| !v.is_finite()) {
            return Err(OperationError::service_error(
                "Invalid LMI tch routing input",
            ));
        }
        let rows = inputs.len() / dim;
        if rows == 0 {
            return Ok((Vec::new(), 0));
        }
        let x = Tensor::f_from_slice(inputs)
            .and_then(|t| t.f_reshape([rows as i64, dim as i64]))
            .map_err(torch_error)?;
        let logits = self.logits(&x);
        if logits.size() != [rows as i64, buckets as i64]
            || logits.isfinite().all().int64_value(&[]) == 0
        {
            return Err(OperationError::service_error(
                "Non-finite or malformed LMI tch logits",
            ));
        }
        // The two largest values are sufficient to detect an ambiguous top-1;
        // fallback itself always evaluates the full native model.
        let (values, indices) = logits.topk(buckets.min(2) as i64, -1, true, true);
        let values =
            Vec::<f32>::try_from(values.f_view([-1]).map_err(torch_error)?).map_err(torch_error)?;
        let indices = Vec::<i64>::try_from(indices.f_view([-1]).map_err(torch_error)?)
            .map_err(torch_error)?;
        let stride = buckets.min(2);
        let mut result = Vec::with_capacity(rows);
        let mut fallback_count = 0;
        for row in 0..rows {
            let id = usize::try_from(indices[row * stride])
                .ok()
                .filter(|&id| id < buckets)
                .ok_or_else(|| OperationError::service_error("Invalid LMI tch bucket ID"))?;
            let ambiguous = if stride == 2 {
                let first = values[row * stride];
                let second = values[row * stride + 1];
                let margin = first - second;
                !margin.is_finite()
                    || margin <= 4.0 * f32::EPSILON * (1.0 + first.abs().max(second.abs()))
            } else {
                false
            };
            if ambiguous {
                result.push(native.top_bucket(&inputs[row * dim..(row + 1) * dim], stopped)?);
                fallback_count += 1;
            } else {
                result.push(id);
            }
        }
        check_process_stopped(stopped)?;
        Ok((result, fallback_count))
    }

    #[cfg(test)]
    pub(super) fn top_buckets(
        &self,
        inputs: &[f32],
        stopped: &AtomicBool,
    ) -> OperationResult<Vec<usize>> {
        check_process_stopped(stopped)?;
        let (dim, buckets) = (self.input_dim, self.bucket_count);
        if inputs.len() % dim != 0 || inputs.iter().any(|v| !v.is_finite()) {
            return Err(OperationError::service_error(
                "Invalid LMI tch routing input",
            ));
        }
        let rows = inputs.len() / dim;
        if rows == 0 {
            return Ok(Vec::new());
        }
        let x = Tensor::f_from_slice(inputs)
            .and_then(|t| t.f_reshape([rows as i64, dim as i64]))
            .map_err(torch_error)?;
        let logits = self.logits(&x);
        if logits.size() != [rows as i64, buckets as i64]
            || logits.isfinite().all().int64_value(&[]) == 0
        {
            return Err(OperationError::service_error(
                "Non-finite or malformed LMI tch logits",
            ));
        }
        // Argmax reduces the K×B logits immediately; no corpus-sized tensor survives.
        let ids = Vec::<i64>::try_from(logits.argmax(-1, false)).map_err(torch_error)?;
        let result = ids
            .into_iter()
            .map(|id| usize::try_from(id).ok().filter(|&id| id < buckets))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| OperationError::service_error("Invalid LMI tch bucket ID"))?;
        check_process_stopped(stopped)?;
        Ok(result)
    }
}

/// Stable-Rust Lloyd clustering with seeded random-sample initialization.
/// Empty clusters keep their previous centroid; ties prefer the first cluster.
pub(super) fn cluster_with_centers(
    data: &[f32],
    dim: usize,
    config: &LmiConfig,
    stopped: &AtomicBool,
) -> OperationResult<(Vec<i64>, Vec<Vec<f64>>)> {
    let count = data.len() / dim;
    let mut rng = StdRng::seed_from_u64(config.seed);
    let mut order: Vec<_> = (0..count).collect();
    order.shuffle(&mut rng);
    let mut centers: Vec<Vec<f64>> = order[..config.n_buckets]
        .iter()
        .map(|&i| {
            data[i * dim..(i + 1) * dim]
                .iter()
                .map(|&v| f64::from(v))
                .collect()
        })
        .collect();
    let assign = |row: &[f32], centers: &[Vec<f64>]| {
        centers
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let d: f64 = row
                    .iter()
                    .zip(c)
                    .map(|(&x, &y)| (f64::from(x) - y).powi(2))
                    .sum();
                (i, d)
            })
            .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
            .unwrap()
            .0
    };
    let mut labels = vec![usize::MAX; count];
    for _ in 0..config.kmeans_iterations {
        check_process_stopped(stopped)?;
        let mut sums = vec![vec![0.0f64; dim]; config.n_buckets];
        let mut sizes = vec![0usize; config.n_buckets];
        let mut changed = false;
        for (i, row) in data.chunks_exact(dim).enumerate() {
            check_process_stopped(stopped)?;
            let label = assign(row, &centers);
            changed |= labels[i] != label;
            labels[i] = label;
            sizes[label] += 1;
            for (sum, &x) in sums[label].iter_mut().zip(row) {
                *sum += f64::from(x);
            }
        }
        for b in 0..config.n_buckets {
            if sizes[b] > 0 {
                for j in 0..dim {
                    centers[b][j] = sums[b][j] / sizes[b] as f64;
                }
            }
        }
        if !changed {
            break;
        }
    }
    // Assign against the final centroids, including when the iteration limit was reached.
    let mut result = Vec::with_capacity(count);
    for row in data.chunks_exact(dim) {
        check_process_stopped(stopped)?;
        result.push(assign(row, &centers) as i64);
    }
    Ok((result, centers))
}

pub(super) fn cluster(
    data: &[f32],
    dim: usize,
    config: &LmiConfig,
    stopped: &AtomicBool,
) -> OperationResult<Vec<i64>> {
    cluster_with_centers(data, dim, config, stopped).map(|(labels, _)| labels)
}

#[cfg(test)]
pub(super) static STAGE_SECONDS: std::sync::Mutex<[f64; 2]> = std::sync::Mutex::new([0.0; 2]);

#[cfg(test)]
pub(super) fn train(
    data: &[f32],
    dim: usize,
    config: &LmiConfig,
    distance: Distance,
    stopped: &AtomicBool,
) -> OperationResult<MlpRouter> {
    train_with_tch(data, dim, config, distance, 1, stopped).map(|trained| trained.native)
}

/// Research-only router selection, read once per build from `LMI_RESEARCH_ROUTER`.
/// Unset (or `mlp`) keeps the trained MLP. `centroid` replaces it with one Linear layer whose
/// rows are the unit spherical teacher centres and whose bias is zero: logits are `q . c_b`,
/// so routing ranks buckets exactly by centroid similarity and argmax postings are the
/// teacher's Voronoi assignment (IVF-Flat). The persisted `LmiConfig` is unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ResearchRouter {
    Mlp,
    Centroid,
}

impl ResearchRouter {
    fn from_env() -> OperationResult<Self> {
        match std::env::var("LMI_RESEARCH_ROUTER").as_deref() {
            Err(_) | Ok("mlp") => Ok(Self::Mlp),
            Ok("centroid") => Ok(Self::Centroid),
            Ok(other) => Err(OperationError::service_error(format!(
                "LMI_RESEARCH_ROUTER must be mlp or centroid, got {other}"
            ))),
        }
    }
}

/// The only Torch consumer in Qdrant. Set the process-wide inter-op policy once.
/// Intra-op settings are applied on each builder thread; never exceed one CPU.
fn torch_thread_policy() {
    static INIT: Once = Once::new();
    INIT.call_once(|| tch::set_num_interop_threads(1));
    tch::set_num_threads(1);
}

/// Exact spherical-centroid router: native single Linear layer and its tch mirror.
pub(super) fn centroid_router(centers: &[Vec<f64>], dim: usize) -> OperationResult<TrainedRouter> {
    let bucket_count = centers.len();
    let mut weights = Vec::with_capacity(bucket_count * dim);
    for center in centers {
        if center.len() != dim {
            return Err(OperationError::service_error(
                "LMI centroid dimension mismatch",
            ));
        }
        weights.extend(center.iter().map(|&v| v as f32));
    }
    let bias = vec![0.0f32; bucket_count];
    let native = MlpRouter {
        layers: vec![RouterLayer::Linear(LinearLayer {
            in_features: dim,
            out_features: bucket_count,
            weights: weights.clone(),
            bias: bias.clone(),
        })],
    };
    native.validate()?;
    // Same Torch thread policy as the MLP path, which posting assignment relies on.
    torch_thread_policy();
    let store = nn::VarStore::new(Device::Cpu);
    let mut first = nn::linear(
        &store.root() / "centroids",
        dim as i64,
        bucket_count as i64,
        Default::default(),
    );
    tch::no_grad(|| -> Result<(), tch::TchError> {
        first.ws.f_copy_(
            &Tensor::f_from_slice(&weights)?.f_reshape([bucket_count as i64, dim as i64])?,
        )?;
        first
            .bs
            .as_mut()
            .unwrap()
            .f_copy_(&Tensor::f_from_slice(&bias)?)?;
        Ok(())
    })
    .map_err(torch_error)?;
    Ok(TrainedRouter {
        native,
        first,
        last: None,
        _store: store,
        input_dim: dim,
        bucket_count,
    })
}

/// `threads` is the build's CPU permit; it parallelises only the spherical
/// teacher's assignment steps (results are independent of it). MLP training
/// stays single-threaded for reproducibility.
pub(super) fn train_with_tch(
    data: &[f32],
    dim: usize,
    config: &LmiConfig,
    distance: Distance,
    threads: usize,
    stopped: &AtomicBool,
) -> OperationResult<TrainedRouter> {
    check_process_stopped(stopped)?;
    let research_router = ResearchRouter::from_env()?;
    let cluster_started = std::time::Instant::now();
    let mut teacher_centers = None;
    let labels = match distance {
        Distance::Cosine => {
            let (labels, centers, stats) = super::spherical_kmeans::cluster_with_centers_qdrant(
                data, dim, config, threads, stopped,
            )?;
            // Explicit derived diagnostic artifact for a bounded private build.
            // Disabled normally; never used as authoritative index/recovery state.
            if let Some(path) = std::env::var_os("LMI_TEACHER_DIAGNOSTIC") {
                let file = std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(path)
                    .map_err(|e| {
                        OperationError::service_error(format!("teacher diagnostic: {e}"))
                    })?;
                serde_json::to_writer(file,&serde_json::json!({"dimensions":dim,"model":config,"centers":centers,"labels":labels})).map_err(|e|OperationError::service_error(format!("teacher diagnostic: {e}")))?;
            }
            log::info!(
                "LMI spherical teacher: iterations={} init_seconds={:.6} assignment_seconds={:?} accumulation_seconds={:?} normalization_seconds={:?} final_assignment_seconds={:.6} empty_buckets={} min_bucket={} max_bucket={}",
                stats.iterations,
                stats.initialization_seconds,
                stats.assignment_seconds,
                stats.accumulation_seconds,
                stats.normalization_seconds,
                stats.final_assignment_seconds,
                stats.sizes.iter().filter(|&&size| size == 0).count(),
                stats.sizes.iter().min().copied().unwrap_or(0),
                stats.sizes.iter().max().copied().unwrap_or(0),
            );
            teacher_centers = Some(centers);
            labels
        }
        // Final-benchmark A9.7 step 5: Euclidean and inner-product fields use the parallel Lloyd
        // loop of the spherical teacher on raw rows (plain means; Euclid assigns by squared
        // distance, Dot by raw inner product). Manhattan keeps the naive Euclidean teacher.
        Distance::Euclid | Distance::Dot => {
            let geometry = if distance == Distance::Euclid {
                super::spherical_kmeans::Geometry::Euclid
            } else {
                super::spherical_kmeans::Geometry::InnerProduct
            };
            let (labels, _, stats) = super::spherical_kmeans::cluster_with_centers_metric(
                data, dim, config, threads, stopped, geometry,
            )?;
            log::info!(
                "LMI {geometry:?} teacher: iterations={} empty_buckets={} min_bucket={} max_bucket={}",
                stats.iterations,
                stats.sizes.iter().filter(|&&size| size == 0).count(),
                stats.sizes.iter().min().copied().unwrap_or(0),
                stats.sizes.iter().max().copied().unwrap_or(0),
            );
            labels
        }
        Distance::Manhattan => cluster(data, dim, config, stopped)?,
    };
    let cluster_seconds = cluster_started.elapsed().as_secs_f64();
    if research_router == ResearchRouter::Centroid {
        let centers = teacher_centers.ok_or_else(|| {
            OperationError::service_error(
                "LMI centroid router requires the cosine spherical teacher",
            )
        })?;
        log::info!("LMI research router: centroid (IVF), teacher_seconds={cluster_seconds:.6}");
        super::build::record_profile(serde_json::json!({"stage":"teacher_and_mlp",
            "router":"centroid","sample":labels.len(),"dimensions":dim,
            "buckets":config.n_buckets,"cluster_seconds":cluster_seconds,"mlp_export_seconds":0.0}));
        return centroid_router(&centers, dim);
    }
    let mlp_started = std::time::Instant::now();
    let trained = train_labeled_with_tch(data, &labels, dim, config, stopped, None)?;
    let mlp_seconds = mlp_started.elapsed().as_secs_f64();
    log::info!(
        "LMI training: sample={} dimensions={dim} buckets={} epochs={} teacher_seconds={cluster_seconds:.6} mlp_export_seconds={mlp_seconds:.6}",
        labels.len(),
        config.n_buckets,
        config.epochs,
    );
    super::build::record_profile(
        serde_json::json!({"stage":"teacher_and_mlp", "sample":labels.len(),
        "dimensions":dim,"buckets":config.n_buckets,"epochs":config.epochs,
        "cluster_seconds":cluster_seconds,"mlp_export_seconds":mlp_seconds}),
    );
    #[cfg(test)]
    {
        *STAGE_SECONDS.lock().unwrap() = [cluster_seconds, mlp_seconds];
    }
    Ok(trained)
}

/// Fixed-label seam for controlled teacher experiments; normal builds pass no observer.
/// Observer receives epoch, post-epoch full-sample loss/accuracy, optimizer seconds.
#[cfg(test)]
pub(super) fn train_labeled(
    data: &[f32],
    labels: &[i64],
    dim: usize,
    config: &LmiConfig,
    stopped: &AtomicBool,
    observer: Option<&mut dyn FnMut(usize, f64, f64, f64)>,
) -> OperationResult<MlpRouter> {
    train_labeled_with_tch(data, labels, dim, config, stopped, observer)
        .map(|trained| trained.native)
}

fn train_labeled_with_tch(
    data: &[f32],
    labels: &[i64],
    dim: usize,
    config: &LmiConfig,
    stopped: &AtomicBool,
    observer: Option<&mut dyn FnMut(usize, f64, f64, f64)>,
) -> OperationResult<TrainedRouter> {
    train_labeled_from(data, labels, dim, config, None, stopped, observer)
}

/// As [`train_labeled_with_tch`], but optionally starting from `init`'s weights (CLI fine-tuning, spec §4.2 step 3),
/// which must have shape dim → hidden_dim → n_buckets. `None` is exactly the original seeded random initialisation.
/// The seeded RNG also drives the epoch shuffles, in both cases.
pub(super) fn train_labeled_from(
    data: &[f32],
    labels: &[i64],
    dim: usize,
    config: &LmiConfig,
    init: Option<&MlpRouter>,
    stopped: &AtomicBool,
    mut observer: Option<&mut dyn FnMut(usize, f64, f64, f64)>,
) -> OperationResult<TrainedRouter> {
    check_process_stopped(stopped)?;
    torch_thread_policy();
    let initialization_started = std::time::Instant::now();
    let store = nn::VarStore::new(Device::Cpu);
    let options = nn::LinearConfig {
        ws_init: nn::Init::Const(0.0),
        bs_init: Some(nn::Init::Const(0.0)),
        bias: true,
    };
    let mut first = nn::linear(
        &store.root() / "hidden",
        dim as i64,
        config.hidden_dim as i64,
        options,
    );
    let mut last = nn::linear(
        &store.root() / "output",
        config.hidden_dim as i64,
        config.n_buckets as i64,
        options,
    );
    // Local Rust RNG avoids process-global Torch seeds and cross-build interference.
    let mut rng = StdRng::seed_from_u64(config.seed);
    let init_layers: Option<[(Vec<f32>, Vec<f32>); 2]> = match init {
        None => None,
        Some(router) => match router.layers.as_slice() {
            [RouterLayer::Linear(a), RouterLayer::ReLU, RouterLayer::Linear(b)]
                if a.in_features == dim
                    && a.out_features == config.hidden_dim
                    && b.in_features == config.hidden_dim
                    && b.out_features == config.n_buckets =>
            {
                Some([(a.weights.clone(), a.bias.clone()), (b.weights.clone(), b.bias.clone())])
            }
            _ => {
                return Err(OperationError::service_error(
                    "LMI fine-tune: initial router shape differs from the configuration",
                ));
            }
        },
    };
    for (index, (layer, input, output)) in [
        (&mut first, dim, config.hidden_dim),
        (&mut last, config.hidden_dim, config.n_buckets),
    ]
    .into_iter()
    .enumerate()
    {
        let bound = (1.0 / input as f32).sqrt();
        let (weights, biases): (Vec<f32>, Vec<f32>) = match &init_layers {
            Some(layers) => layers[index].clone(),
            None => (
                (0..input * output).map(|_| rng.random_range(-bound..bound)).collect(),
                (0..output).map(|_| rng.random_range(-bound..bound)).collect(),
            ),
        };
        tch::no_grad(|| -> Result<(), tch::TchError> {
            layer.ws.f_copy_(
                &Tensor::f_from_slice(&weights)?.f_reshape([output as i64, input as i64])?,
            )?;
            layer
                .bs
                .as_mut()
                .unwrap()
                .f_copy_(&Tensor::f_from_slice(&biases)?)?;
            Ok(())
        })
        .map_err(torch_error)?;
    }
    let x = Tensor::f_from_slice(data)
        .and_then(|t| t.f_reshape([labels.len() as i64, dim as i64]))
        .map_err(torch_error)?;
    let y = Tensor::f_from_slice(&labels).map_err(torch_error)?;
    let mut optimizer = nn::Adam::default()
        .build(&store, 1e-3)
        .map_err(torch_error)?;
    let initialization_seconds = initialization_started.elapsed().as_secs_f64();
    let epochs_started = std::time::Instant::now();
    let mut order: Vec<i64> = (0..labels.len() as i64).collect();
    for epoch in 0..config.epochs {
        let epoch_started = observer.as_ref().map(|_| std::time::Instant::now());
        check_process_stopped(stopped)?;
        order.shuffle(&mut rng);
        for batch in order.chunks(config.batch_size) {
            check_process_stopped(stopped)?;
            let indices = Tensor::f_from_slice(batch).map_err(torch_error)?;
            let bx = x.f_index_select(0, &indices).map_err(torch_error)?;
            let by = y.f_index_select(0, &indices).map_err(torch_error)?;
            let loss = last
                .forward(&first.forward(&bx).relu())
                .cross_entropy_for_logits(&by);
            if !loss.double_value(&[]).is_finite() {
                return Err(OperationError::service_error(
                    "Non-finite LMI training loss",
                ));
            }
            optimizer.backward_step(&loss);
        }
        if let Some(observe) = observer.as_mut() {
            let optimizer_seconds = epoch_started.unwrap().elapsed().as_secs_f64();
            let (loss, accuracy) = tch::no_grad(|| {
                let logits = last.forward(&first.forward(&x).relu());
                let loss = logits.cross_entropy_for_logits(&y).double_value(&[]);
                let accuracy = logits
                    .argmax(-1, false)
                    .eq_tensor(&y)
                    .to_kind(tch::Kind::Float)
                    .mean(tch::Kind::Float)
                    .double_value(&[]);
                (loss, accuracy)
            });
            observe(epoch + 1, loss, accuracy, optimizer_seconds);
        }
        log::debug!("LMI training epoch {}/{}", epoch + 1, config.epochs);
    }
    let epochs_seconds = epochs_started.elapsed().as_secs_f64();
    let export_started = std::time::Instant::now();
    let export = |layer: &nn::Linear, input, output| -> OperationResult<RouterLayer> {
        Ok(RouterLayer::Linear(LinearLayer {
            in_features: input,
            out_features: output,
            weights: Vec::<f32>::try_from(&layer.ws.f_view([-1]).map_err(torch_error)?)
                .map_err(torch_error)?,
            bias: Vec::<f32>::try_from(layer.bs.as_ref().unwrap()).map_err(torch_error)?,
        }))
    };
    let router = MlpRouter {
        layers: vec![
            export(&first, dim, config.hidden_dim)?,
            RouterLayer::ReLU,
            export(&last, config.hidden_dim, config.n_buckets)?,
        ],
    };
    router.validate()?;
    // Validate the ownership/runtime boundary on up to 32 actual sampled inputs.
    for row in data.chunks_exact(dim).take(32) {
        check_process_stopped(stopped)?;
        let input = Tensor::f_from_slice(row).map_err(torch_error)?;
        let reference = tch::no_grad(|| last.forward(&first.forward(&input).relu()));
        let reference = Vec::<f32>::try_from(reference).map_err(torch_error)?;
        let native = router.forward(row)?;
        if reference
            .iter()
            .zip(native)
            .any(|(&a, b)| !a.is_finite() || (a - b).abs() > 1e-4 + 1e-4 * a.abs())
        {
            return Err(OperationError::service_error(
                "LMI native/Torch export mismatch",
            ));
        }
    }
    check_process_stopped(stopped)?;
    super::build::record_profile(
        serde_json::json!({"stage":"mlp", "initialization_seconds":initialization_seconds,
        "epochs_seconds":epochs_seconds,"export_validation_seconds":export_started.elapsed().as_secs_f64(),
        "training_steps": config.epochs * labels.len().div_ceil(config.batch_size)}),
    );
    Ok(TrainedRouter {
        native: router,
        first,
        last: Some(last),
        _store: store,
        input_dim: dim,
        bucket_count: config.n_buckets,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn centroid_router_ranks_by_centroid_similarity_and_assigns_voronoi_cells() {
        // Three unit centres in 3-D; logits must be exact dot products and the batch
        // (tch) assignment must equal the native argmax with the smaller-ID tie rule.
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let centers = vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0], vec![s, s, 0.0]];
        let trained = centroid_router(&centers, 3).unwrap();
        assert_eq!(trained.native.layers.len(), 1);
        let rows: [[f32; 3]; 4] = [
            [1.0, 0.1, 0.0],
            [0.1, 1.0, 0.0],
            [0.7, 0.7, 0.1],
            [0.0, 0.0, 1.0],
        ];
        for row in &rows {
            let logits = trained.native.forward(row).unwrap();
            for (b, c) in centers.iter().enumerate() {
                let dot: f32 = row.iter().zip(c).map(|(&x, &y)| x * y as f32).sum();
                assert!((logits[b] - dot).abs() < 1e-6);
            }
        }
        let flat: Vec<f32> = rows.iter().flatten().copied().collect();
        let stopped = AtomicBool::new(false);
        let mut native =
            super::super::routing::BuildRouter::new(&trained.native, &stopped).unwrap();
        let (assigned, _) = trained
            .top_buckets_tie_safe(&flat, &stopped, &mut native)
            .unwrap();
        // Row 3 ties all centres at 0: the smaller bucket ID wins.
        assert_eq!(assigned, vec![0, 1, 2, 0]);
        assert_eq!(
            trained.native.top_buckets(&rows[2], 3).unwrap(),
            vec![2, 0, 1]
        );
    }

    #[test]
    fn trained_export_has_finite_weights_and_torch_native_logits_agree() {
        let config = LmiConfig {
            n_buckets: 2,
            sample_size: 8,
            hidden_dim: 4,
            epochs: 4,
            batch_size: 4,
            routing_batch_size: 3,
            kmeans_iterations: 5,
            nprobe: 1,
            seed: 42,
            reuse_router: None,
        };
        let data = [
            1.0,
            0.0,
            0.9,
            0.4358899,
            0.0,
            1.0,
            -1.0,
            0.0,
            -0.9,
            -0.4358899,
            0.0,
            -1.0,
            0.7,
            0.71414286,
            -0.7,
            -0.71414286,
        ];
        let stopped = AtomicBool::new(false);
        let trained = train_with_tch(&data, 2, &config, Distance::Cosine, 1, &stopped).unwrap();
        trained.native.validate().unwrap();
        let (torch_logits, _) = trained.logits_for_test(&data).unwrap();
        for (row, logits) in data.chunks_exact(2).zip(torch_logits.chunks_exact(2)) {
            let native = trained.native.forward(row).unwrap();
            for (&a, &b) in native.iter().zip(logits) {
                assert!(a.is_finite() && b.is_finite());
                assert!((a - b).abs() < 1e-4);
            }
        }
        let again = train_with_tch(&data, 2, &config, Distance::Cosine, 1, &stopped).unwrap();
        assert_eq!(trained.native, again.native);
    }

    #[test]
    fn tie_safe_torch_batches_match_native_for_every_vector() {
        let native = MlpRouter {
            layers: vec![
                RouterLayer::Linear(LinearLayer {
                    in_features: 2,
                    out_features: 3,
                    weights: vec![1.0, 0.0, 0.0, 1.0, -1.0, 1.0],
                    bias: vec![0.0; 3],
                }),
                RouterLayer::ReLU,
                RouterLayer::Linear(LinearLayer {
                    in_features: 3,
                    out_features: 3,
                    weights: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                    bias: vec![0.0; 3],
                }),
            ],
        };
        let trained = TrainedRouter::from_native(native.clone()).unwrap();
        let stopped = AtomicBool::new(false);
        let mut verifier = super::super::routing::BuildRouter::new(&native, &stopped).unwrap();
        let mut rng = StdRng::seed_from_u64(311);
        let mut rows = Vec::new();
        rows.extend_from_slice(&[0.0, 0.0, 1.0, 1.0, -0.0, 0.0]);
        for _ in 0..1024 {
            rows.push(rng.random_range(-1.0..1.0));
            rows.push(rng.random_range(-1.0..1.0));
        }
        let mut fallback_count = 0;
        for batch in rows.chunks(2 * 31) {
            let (torch, fallbacks) = trained
                .top_buckets_tie_safe(batch, &stopped, &mut verifier)
                .unwrap();
            fallback_count += fallbacks;
            for (row, &bucket) in batch.chunks_exact(2).zip(&torch) {
                assert_eq!(bucket, native.top_buckets(row, 1).unwrap()[0]);
            }
        }
        assert!(
            fallback_count >= 2,
            "exact ties must use native verification"
        );
    }

    #[test]
    fn lloyd_separates_clusters_and_obeys_cancellation() {
        let config = LmiConfig {
            n_buckets: 2,
            sample_size: 4,
            nprobe: 1,
            kmeans_iterations: 10,
            ..Default::default()
        };
        let data = [-10.0, -9.0, 9.0, 10.0];
        let labels = cluster(&data, 1, &config, &AtomicBool::new(false)).unwrap();
        assert_eq!(labels[0], labels[1]);
        assert_eq!(labels[2], labels[3]);
        assert_ne!(labels[0], labels[2]);
        assert!(cluster(&data, 1, &config, &AtomicBool::new(true)).is_err());
        assert!(train(&data, 1, &config, Distance::Euclid, &AtomicBool::new(true)).is_err());
    }
}
