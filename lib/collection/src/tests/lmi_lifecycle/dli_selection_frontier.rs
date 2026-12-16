//! Native-replay candidate-selection frontier on a frozen DLI topology.
//!
//! Loads *copies* of the persisted continuation40 segments (never the
//! originals), then for every query/policy/budget calls the production
//! `route_pinned_traced` + `resolve_pinned_candidates` code with original
//! scoring (scorer held fixed), and records selected work, recall against the
//! full-pool exact oracle, and per-neighbor miss attribution.
//!
//! It also measures two allocation-free reference costs per query:
//! * `oracle_cost`: postings of exactly the gold-containing buckets (+ Plain if
//!   a gold neighbor lives there): the bucket-granularity lower bound.
//! * `rank_cost`: per member, the model's probability-ordered bucket prefix up
//!   to the deepest gold-containing bucket: perfect cross-level allocation with
//!   the router's own ranking.
//!
//! Optionally builds a static LMI over the same 65,536 vectors with the same
//! model configuration (native `SegmentBuilder`) as a flat reference.
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use common::flags::FeatureFlags;
use common::types::DeferredBehavior;
use segment::data_types::query_context::VectorQueryContext;
use segment::data_types::vectors::DEFAULT_VECTOR_NAME;
use segment::entry::ReadSegmentEntry;
use segment::id_tracker::IdTrackerRead;
use segment::index::VectorIndexEnum;
use segment::segment::Segment;
use segment::segment_constructor::load_segment;
use segment::segment_constructor::segment_builder::SegmentBuilder;
use segment::index::lmi_index::LmiConfig;
use segment::types::{Distance, ExtendedPointId, HnswGlobalConfig, Indexes};
use uuid::Uuid;

use crate::collection_manager::dli_bucket_plan::{IsotonicMap, LevelCalibration, RoutingPolicy};
use crate::collection_manager::dli_native_route::{
    CandidateResolution, RouteTrace, resolve_pinned_candidates, route_pinned_traced,
};

const TOP: usize = 30;

/// Benchmark geometry (final-benchmark A9): the vector dimension and distance of the plan being
/// replayed. The workload driver sets it once from `plan.json` (`dim`, `metric`) before any
/// collection is built; every earlier study leaves it unset and gets SISAP23's 768-d Cosine.
static GEOMETRY: std::sync::OnceLock<(usize, Distance)> = std::sync::OnceLock::new();

pub(super) fn set_geometry(dim: usize, distance: Distance) {
    let got = *GEOMETRY.get_or_init(|| (dim, distance));
    assert_eq!(got, (dim, distance), "benchmark geometry set twice with different values");
}

pub(super) fn dims() -> usize {
    GEOMETRY.get().map_or(768, |g| g.0)
}

pub(super) fn distance() -> Distance {
    GEOMETRY.get().map_or(Distance::Cosine, |g| g.1)
}

pub(super) struct QuerySet {
    pub(super) label: String,
    pub(super) queries: Vec<Vec<f32>>,
    pub(super) gold: Vec<Vec<u64>>,
    /// Final-benchmark G1 tie sets (PREREGISTRATION.md §2.3), one per query: every live id whose
    /// stored-representation score is within eps of the stored-gold rank-30 score. `None` for
    /// plans without stored gold; rows then carry `recall30_g1: null`.
    pub(super) ties: Option<Vec<HashSet<u64>>>,
    /// A10.1 filtered sets: every query of the set carries this payload filter, and `gold` / `ties`
    /// are over the live points that match it. `None` for every unfiltered set.
    pub(super) filter: Option<segment::types::Filter>,
}

impl QuerySet {
    /// Marks the set as filtered (A10.1): each arm searches with `filter`.
    pub(super) fn with_filter(mut self, filter: segment::types::Filter) -> Self {
        self.filter = Some(filter);
        self
    }

    /// Attaches the planner's CSR tie sets (`<set>.tie.u64`, `<set>.tie_off.u64`, n + 1 offsets).
    pub(super) fn with_ties(mut self, tie: &Path, offsets: &Path) -> Self {
        let read_u64 = |p: &Path| -> Vec<u64> {
            fs_err::read(p).unwrap().as_chunks::<8>().0.iter().map(|b| u64::from_le_bytes(*b)).collect()
        };
        let (ids, off) = (read_u64(tie), read_u64(offsets));
        assert_eq!(off.len(), self.queries.len() + 1, "{}: tie offsets/queries mismatch", self.label);
        assert_eq!(*off.last().unwrap() as usize, ids.len(), "{}: tie offsets/ids mismatch", self.label);
        let ties: Vec<HashSet<u64>> =
            off.windows(2).map(|w| ids[w[0] as usize..w[1] as usize].iter().copied().collect()).collect();
        // A tie set holds the stored gold (not the source gold), so only its size is checked here:
        // at least k_eff ids (30, or fewer on an A10.1 filtered set with fewer live matches).
        for (i, t) in ties.iter().enumerate() {
            let k = self.k_eff(i);
            assert!(t.len() >= k, "{}: query {i} tie set smaller than k_eff {k}", self.label);
        }
        self.ties = Some(ties);
        self
    }

    /// Gold neighbours that exist: 30, or min(30, live matches) on an A10.1 filtered set, whose
    /// gold is padded to 30 with id 0 (never a point id).
    pub(super) fn k_eff(&self, query: usize) -> usize {
        self.gold[query].iter().filter(|&&id| id != 0).count()
    }

    fn recall30_g1(&self, query: usize, returned: &[u64]) -> Option<usize> {
        self.ties.as_ref().map(|t| recall_g1(returned, &t[query]))
    }
}

/// G1 Recall@30 numerator: distinct ids among the first 30 returned that lie in the query's tie set,
/// capped at 30 (PREREGISTRATION.md §2.3).
pub(super) fn recall_g1(returned: &[u64], ties: &HashSet<u64>) -> usize {
    let mut seen = HashSet::new();
    returned.iter().take(TOP).filter(|id| ties.contains(id) && seen.insert(**id)).count().min(TOP)
}

pub(super) fn read_set(label: &str, queries: &Path, gold: &Path) -> QuerySet {
    let q = fs_err::read(queries).unwrap();
    let floats: Vec<f32> = q
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let queries: Vec<Vec<f32>> = floats.chunks_exact(dims()).map(<[f32]>::to_vec).collect();
    let g = fs_err::read(gold).unwrap();
    let ids: Vec<u64> = g
        .chunks_exact(8)
        .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let gold: Vec<Vec<u64>> = ids.chunks_exact(TOP).map(<[u64]>::to_vec).collect();
    assert_eq!(queries.len(), gold.len(), "{label}: queries/gold mismatch");
    QuerySet {
        label: label.to_owned(),
        queries,
        gold,
        ties: None,
        filter: None,
    }
}

fn num(id: ExtendedPointId) -> u64 {
    match id {
        ExtendedPointId::NumId(n) => n,
        ExtendedPointId::Uuid(_) => panic!("unexpected UUID point id"),
    }
}

/// Per learned member: offset -> bucket, bucket sizes.
struct MemberIndex {
    level: usize,
    uuid: Uuid,
    bucket_of: HashMap<u32, usize>,
    sizes: Vec<usize>,
}

fn member_index(level: usize, segment: &Segment) -> Option<MemberIndex> {
    let index = segment.vector_data[DEFAULT_VECTOR_NAME].vector_index.borrow();
    let VectorIndexEnum::Lmi(lmi) = &*index else {
        return None;
    };
    let state = lmi.routing_state().expect("trained member");
    let postings = state.postings();
    let mut bucket_of = HashMap::new();
    let mut sizes = Vec::with_capacity(postings.len());
    for bucket in 0..postings.len() {
        let list = postings.get(bucket).unwrap();
        sizes.push(list.len());
        for &offset in list {
            assert!(
                bucket_of.insert(offset, bucket).is_none(),
                "offset {offset} appears in two buckets"
            );
        }
    }
    Some(MemberIndex {
        level,
        uuid: segment.uuid,
        bucket_of,
        sizes,
    })
}

/// Probability-descending bucket order for one learned member.
fn member_ranking(segment: &Segment, query: &[f32]) -> Vec<usize> {
    let index = segment.vector_data[DEFAULT_VECTOR_NAME].vector_index.borrow();
    let VectorIndexEnum::Lmi(lmi) = &*index else {
        unreachable!()
    };
    let routed = distance().preprocess_vector::<f32>(query.to_vec());
    let logits = lmi
        .routing_state()
        .unwrap()
        .router()
        .forward(&routed)
        .unwrap();
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    order
}

/// Softmax router probabilities of one learned member (temperature 1, as routing).
fn member_probabilities(segment: &Segment, query: &[f32]) -> Vec<f32> {
    let index = segment.vector_data[DEFAULT_VECTOR_NAME].vector_index.borrow();
    let VectorIndexEnum::Lmi(lmi) = &*index else {
        unreachable!()
    };
    let routed = distance().preprocess_vector::<f32>(query.to_vec());
    let logits = lmi.routing_state().unwrap().router().forward(&routed).unwrap();
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let denominator: f32 = logits.iter().map(|v| (v - max).exp()).sum();
    logits.iter().map(|v| (v - max).exp() / denominator).collect()
}

/// Calibration for E1L fitted on `set` over this snapshot (PHASE3_PREREGISTRATION.md
/// §10.1): per level, isotonic regression of the number of the query's gold top-30 in a
/// bucket on the bucket's router probability, over each member's top-64 buckets by P.
/// The buffer gets 30 / N expected neighbours per point.
fn fit_calibration(
    members: &[(usize, &Segment)],
    index: &[Option<MemberIndex>],
    set: &QuerySet,
    total_live: usize,
) -> LevelCalibration {
    let mut pairs: HashMap<usize, Vec<(f64, f64)>> = HashMap::new();
    for (query, gold) in set.queries.iter().zip(&set.gold) {
        let mut in_bucket: HashMap<(usize, usize), usize> = HashMap::new();
        for id in &gold[..30] {
            if let Owner::Learned { member, bucket } = locate(members, index, *id) {
                *in_bucket.entry((member, bucket)).or_default() += 1;
            }
        }
        for (m, ((level, segment), idx)) in members.iter().zip(index).enumerate() {
            if idx.is_none() {
                continue;
            }
            let probabilities = member_probabilities(segment, query);
            let mut order: Vec<usize> = (0..probabilities.len()).collect();
            order.sort_by(|&a, &b| probabilities[b].total_cmp(&probabilities[a]).then(a.cmp(&b)));
            for &bucket in order.iter().take(64) {
                let y = in_bucket.get(&(m, bucket)).copied().unwrap_or(0) as f64;
                pairs.entry(*level).or_default().push((f64::from(probabilities[bucket]), y));
            }
        }
    }
    LevelCalibration {
        levels: pairs.into_iter().map(|(level, p)| (level, IsotonicMap::fit(p))).collect(),
        plain_density: 30.0 / total_live.max(1) as f64,
    }
}

/// Where a gold neighbor physically lives.
#[derive(Clone, Copy)]
enum Owner {
    Plain(Uuid),
    Learned { member: usize, bucket: usize },
}

fn locate(members: &[(usize, &Segment)], index: &[Option<MemberIndex>], id: u64) -> Owner {
    let mut found = None;
    for (i, (_, segment)) in members.iter().enumerate() {
        let internal = segment
            .id_tracker
            .borrow()
            .internal_id_with_behavior(id.into(), DeferredBehavior::VisibleOnly);
        if let Some(offset) = internal {
            assert!(found.is_none(), "gold id {id} visible in two members");
            found = Some(match &index[i] {
                None => Owner::Plain(segment.uuid),
                Some(m) => Owner::Learned {
                    member: i,
                    bucket: *m.bucket_of.get(&offset).expect("live offset has a bucket"),
                },
            });
        }
    }
    found.unwrap_or_else(|| panic!("gold id {id} not present in topology"))
}

/// The native routing policy behind a frontier policy name; `None` for offline controls
/// (`proportional`, `calibrated`, oracles), which have no production search path to time.
pub(super) fn native_policy(name: &str) -> Option<RoutingPolicy> {
    policies().into_iter().find(|(n, _)| *n == name).and_then(|(_, p)| p)
}

fn policies() -> Vec<(&'static str, Option<RoutingPolicy>)> {
    vec![
        ("slot", Some(RoutingPolicy::SlotWeighted)),
        ("density", Some(RoutingPolicy::PopulationDensity)),
        (
            "tdensity2",
            Some(RoutingPolicy::TemperatureDensity {
                temperature_milli: 2000,
            }),
        ),
        ("reserved", Some(RoutingPolicy::ReservedPerLevel)),
        ("mdn", Some(RoutingPolicy::ModelDrivenNormalized)),
        ("mdn_code", Some(RoutingPolicy::ModelDrivenNormalizedCode)),
        // Offline control: learned budget split proportionally to member
        // population; Plain buffer always fully scored.
        ("proportional", None),
        // The same allocation as a native routing policy (DLI-best); must equal the
        // offline control above on every frozen snapshot.
        ("proportional_native", Some(RoutingPolicy::PopulationProportional)),
    ]
}

struct Evaluated {
    hits: Vec<u64>,
    selected: HashSet<(Uuid, Option<usize>)>,
    posting_entries: usize,
    unique_offsets: usize,
    dead_offsets: usize,
    original_scored: usize,
    plain_scored: usize,
    buckets_per_level: HashMap<usize, usize>,
    /// Wall time of routing + scoring + resolution (instrumented, warm-state
    /// dependent): comparable across policies within one run only.
    elapsed_ns: u128,
}

fn run_route(
    members: &[(usize, &Segment)],
    query: &[f32],
    arity: usize,
    budget: usize,
    policy: RoutingPolicy,
) -> Evaluated {
    run_route_with(members, query, arity, budget, policy, None)
}

fn run_route_with(
    members: &[(usize, &Segment)],
    query: &[f32],
    arity: usize,
    budget: usize,
    policy: RoutingPolicy,
    calibration: Option<&LevelCalibration>,
) -> Evaluated {
    let started = std::time::Instant::now();
    let context = VectorQueryContext::default();
    let mut trace = RouteTrace::default();
    let routed = match calibration {
        Some(calibration) => crate::collection_manager::dli_native_route::route_pinned_calibrated(
            members, query, arity, budget, &context, calibration, TOP, Some(&mut trace),
        ),
        None => route_pinned_traced(
            members, query, arity, budget, &context, policy, TOP, None, Some(&mut trace),
        ),
    }
    .unwrap();
    let selected = routed
        .plan
        .buckets
        .iter()
        .map(|b| (b.physical, b.bucket))
        .collect();
    let mut buckets_per_level = HashMap::new();
    for b in &routed.plan.buckets {
        *buckets_per_level.entry(b.level).or_insert(0) += 1;
    }
    let (posting_entries, unique_offsets, dead_offsets) =
        (routed.posting_candidates, routed.unique_posting_offsets, routed.dead_posting_offsets);
    let hits = match resolve_pinned_candidates(members, routed, TOP).unwrap() {
        CandidateResolution::Resolved(hits) => hits.into_iter().map(|h| num(h.id)).collect(),
        CandidateResolution::ExactFallback(reason) => {
            panic!("frozen static topology must resolve: {reason:?}")
        }
    };
    Evaluated {
        hits,
        selected,
        posting_entries,
        unique_offsets,
        dead_offsets,
        original_scored: trace.scoring.original_scored,
        plain_scored: trace.scoring.plain_scored,
        buckets_per_level,
        elapsed_ns: started.elapsed().as_nanos(),
    }
}

/// A10.1: one filtered query on the DLI members through the production filtered route
/// (`route_pinned_filtered_traced`), with scorer work traced over every widening step.
struct FilteredEvaluated {
    hits: Vec<u64>,
    posting_entries: usize,
    unique_offsets: usize,
    dead_offsets: usize,
    original_scored: usize,
    plain_scored: usize,
    exact_scored: usize,
    buckets_per_level: HashMap<usize, usize>,
    elapsed_ns: u128,
}

fn run_route_filtered(
    members: &[(usize, &Segment)],
    query: &[f32],
    arity: usize,
    budget: usize,
    policy: RoutingPolicy,
    filter: &segment::types::Filter,
) -> (FilteredEvaluated, crate::collection_manager::dli_native_route::FilteredRouteStats) {
    let started = std::time::Instant::now();
    let context = VectorQueryContext::default();
    let mut trace = RouteTrace::default();
    let (routed, stats) = crate::collection_manager::dli_native_route::route_pinned_filtered_traced(
        members, query, arity, budget, &context, policy, filter, TOP, Some(&mut trace),
    )
    .unwrap();
    let mut buckets_per_level = HashMap::new();
    for b in &routed.plan.buckets {
        *buckets_per_level.entry(b.level).or_insert(0) += 1;
    }
    let (posting_entries, unique_offsets, dead_offsets) =
        (routed.posting_candidates, routed.unique_posting_offsets, routed.dead_posting_offsets);
    let hits = match resolve_pinned_candidates(members, routed, TOP).unwrap() {
        CandidateResolution::Resolved(hits) => hits.into_iter().map(|h| num(h.id)).collect(),
        CandidateResolution::ExactFallback(reason) => panic!("frozen static topology must resolve: {reason:?}"),
    };
    let e = FilteredEvaluated {
        hits,
        posting_entries,
        unique_offsets,
        dead_offsets,
        original_scored: trace.scoring.original_scored,
        plain_scored: trace.scoring.plain_scored,
        exact_scored: trace.scoring.filtered_exact_scored,
        buckets_per_level,
        elapsed_ns: started.elapsed().as_nanos(),
    };
    (e, stats)
}

fn run_proportional(
    members: &[(usize, &Segment)],
    query: &[f32],
    arity: usize,
    budget: usize,
) -> Evaluated {
    let learned_population: usize = members
        .iter()
        .filter(|(l, _)| *l > 0)
        .map(|(_, s)| s.available_point_count())
        .sum();
    let started = std::time::Instant::now();
    let mut all_hits: Vec<(f32, u64)> = Vec::new();
    let mut out = Evaluated {
        hits: Vec::new(),
        selected: HashSet::new(),
        posting_entries: 0,
        unique_offsets: 0,
        dead_offsets: 0,
        original_scored: 0,
        plain_scored: 0,
        buckets_per_level: HashMap::new(),
        elapsed_ns: 0,
    };
    for &(level, segment) in members {
        let share = if level == 0 {
            usize::MAX / 4 // Plain: always fully scored
        } else {
            (budget * segment.available_point_count() / learned_population).max(1)
        };
        let single = [(level, segment)];
        // A single learned member routes by its own probabilities; a single
        // Plain member is planned as one whole bucket. Both are valid plans.
        let context = VectorQueryContext::default();
        let mut trace = RouteTrace::default();
        let routed = route_pinned_traced(
            &single,
            query,
            arity,
            share,
            &context,
            RoutingPolicy::SlotWeighted,
            TOP,
            None,
            Some(&mut trace),
        );
        let routed = match routed {
            Ok(routed) => routed,
            // route requires at least one learned bucket only at the
            // dispatcher; here a Plain-only plan is fine. Propagate errors.
            Err(error) => panic!("proportional route failed: {error}"),
        };
        for b in &routed.plan.buckets {
            out.selected.insert((b.physical, b.bucket));
            *out.buckets_per_level.entry(b.level).or_insert(0) += 1;
        }
        out.posting_entries += routed.posting_candidates;
        out.unique_offsets += routed.unique_posting_offsets;
        out.dead_offsets += routed.dead_posting_offsets;
        out.original_scored += trace.scoring.original_scored;
        out.plain_scored += trace.scoring.plain_scored;
        for (_, hits) in routed.per_segment {
            all_hits.extend(hits.into_iter().map(|h| (h.score, num(h.id))));
        }
    }
    // Disjoint frozen members (no duplicates), so a score merge is exact.
    all_hits.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    out.hits = all_hits.into_iter().take(TOP).map(|(_, id)| id).collect();
    out.elapsed_ns = started.elapsed().as_nanos();
    out
}

fn build_static_reference(
    root: &Path,
    sources: &[(usize, &Segment)],
    template: &Segment,
    explicit_model: Option<LmiConfig>,
) -> Segment {
    let staging = tempfile::tempdir_in(root).unwrap();
    let mut config = template.config().clone();
    let vector = config.vector_data.get_mut(DEFAULT_VECTOR_NAME).unwrap();
    let Indexes::LmiTrained(mut model) = vector.index.clone() else {
        panic!("static reference template is not a trained LMI");
    };
    // Optional explicit model (e.g. bucket count matched to the DLI topology); a
    // template's reused-router identity never applies to a fresh static build.
    if let Some(explicit) = explicit_model {
        model = explicit;
    }
    model.reuse_router = None;
    model.check().unwrap();
    println!("STATIC_REFERENCE_MODEL {}", serde_json::to_string(&model).unwrap());
    vector.index = Indexes::LmiTrained(model);
    vector.quantization_config = None;
    let mut builder = SegmentBuilder::new(
        staging.path(),
        &config,
        &HnswGlobalConfig::default(),
        FeatureFlags::default(),
    )
    .unwrap();
    let refs: Vec<&Segment> = sources.iter().map(|(_, s)| *s).collect();
    builder.update(&refs, &AtomicBool::new(false)).unwrap();
    builder.build_for_test(root)
}

#[test]
#[ignore = "native-replay selection frontier; requires DLI_FRONTIER_SEGMENTS, DLI_FRONTIER_SETS, DLI_FRONTIER_OUTPUT"]
fn dli_65k_selection_frontier() {
    let _scope = common::ambient::test_guard();
    let segments_dir = PathBuf::from(std::env::var("DLI_FRONTIER_SEGMENTS").unwrap());
    let output = PathBuf::from(std::env::var("DLI_FRONTIER_OUTPUT").unwrap());
    // label:queries.f32:gold_ids.u64[:tie.u64:tie_off.u64] entries separated by ';'. With the two tie files the
    // rows carry G1 recall (`recall30_g1`), as in the batch driver (A13 E-18, full search on a saved state).
    let sets: Vec<QuerySet> = std::env::var("DLI_FRONTIER_SETS")
        .unwrap()
        .split(';')
        .map(|spec| {
            let parts: Vec<&str> = spec.split(':').collect();
            let set = read_set(parts[0], Path::new(parts[1]), Path::new(parts[2]));
            match parts.len() {
                3 => set,
                5 => set.with_ties(Path::new(parts[3]), Path::new(parts[4])),
                n => panic!("DLI_FRONTIER_SETS entry has {n} fields, expected 3 or 5: {spec}"),
            }
        })
        .collect();
    let budgets: Vec<usize> = std::env::var("DLI_FRONTIER_BUDGETS")
        .unwrap_or_else(|_| "500,1000,2000,3000,4000,6000,8000,10000,12000,16000,24000".into())
        .split(',')
        .map(|b| b.parse().unwrap())
        .collect();
    // Optional comma-separated policy subset (names as in `policies()` plus
    // `static_flat`); all policies when unset.
    let policy_filter: Option<HashSet<String>> = std::env::var("DLI_FRONTIER_POLICIES")
        .ok()
        .map(|v| v.split(',').map(str::to_owned).collect());
    // Optional cap on queries per set (validation of the harness at scale).
    let query_cap: usize = std::env::var("DLI_FRONTIER_MAX_QUERIES")
        .map_or(usize::MAX, |v| v.parse().unwrap());
    let static_model = std::env::var("DLI_FRONTIER_STATIC_MODEL").ok().map(|json| {
        serde_json::from_str(&json).expect("DLI_FRONTIER_STATIC_MODEL is an LmiConfig")
    });
    run_frontier(&FrontierRun {
        segments_dir: &segments_dir,
        output: &output,
        sets: &sets,
        budgets: &budgets,
        policy_filter: policy_filter.as_ref(),
        query_cap,
        static_reference: std::env::var_os("DLI_FRONTIER_STATIC").is_some(),
        static_model,
        calibration_set: None,
    });
}

/// One frontier replay over a frozen DLI shard directory (`dli_hierarchy.json` +
/// `segments/`). Used by the 65K/10M jobs and, per batch, by the Phase 3 driver.
pub(super) struct FrontierRun<'a> {
    pub segments_dir: &'a Path,
    pub output: &'a Path,
    pub sets: &'a [QuerySet],
    pub budgets: &'a [usize],
    pub policy_filter: Option<&'a HashSet<String>>,
    pub query_cap: usize,
    pub static_reference: bool,
    /// Explicit static-reference model; `None` uses the first learned member's model.
    pub static_model: Option<LmiConfig>,
    /// Calibration queries for the `calibrated` policy (E1L); fitted on this snapshot.
    pub calibration_set: Option<&'a QuerySet>,
}

/// A13 E-1 parity gate: when non-zero, `eval_map` uses this many threads regardless of `DLI_EVAL_THREADS`.
pub(super) static EVAL_THREADS_OVERRIDE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// A13 E-1 parity gate: every `*.jsonl` written by a work pass in `a` equals the same file in `b`, row by row, once the
/// timing field `elapsed_ns` is removed. Panics on the first difference; returns the number of rows compared.
pub(super) fn assert_rows_equal_but_timing(a: &Path, b: &Path) -> usize {
    let strip = |line: &str| {
        let mut v: serde_json::Value = serde_json::from_str(line).unwrap();
        v.as_object_mut().unwrap().remove("elapsed_ns");
        v
    };
    let mut checked = 0;
    for name in ["rows.jsonl", "reference_costs.jsonl"] {
        let (pa, pb) = (a.join(name), b.join(name));
        if !pa.exists() {
            assert!(!pb.exists(), "{name} only in the sequential pass");
            continue;
        }
        let (ta, tb) = (fs_err::read_to_string(&pa).unwrap(), fs_err::read_to_string(&pb).unwrap());
        let (la, lb): (Vec<&str>, Vec<&str>) = (ta.lines().collect(), tb.lines().collect());
        assert_eq!(la.len(), lb.len(), "{name}: row counts differ");
        for (i, (x, y)) in la.iter().zip(&lb).enumerate() {
            assert_eq!(strip(x), strip(y), "{name} row {i}: parallel and sequential evaluation differ");
        }
        checked += la.len();
    }
    checked
}

/// A13 E-1 (PREREGISTRATION.md A13.6): map `f` over `items` on `DLI_EVAL_THREADS` threads (default 1, the sequential
/// path). Results come back in input order, so files written from them equal a sequential run's except for timing
/// fields. Only for work passes, whose counters are per call or per thread; never for timed passes.
pub(super) fn eval_map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync + Send) -> Vec<R> {
    let forced = EVAL_THREADS_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed);
    let threads: usize = if forced > 0 {
        forced
    } else {
        std::env::var("DLI_EVAL_THREADS").map_or(1, |v| v.parse().expect("DLI_EVAL_THREADS"))
    };
    if threads <= 1 {
        return items.iter().map(f).collect();
    }
    use rayon::prelude::*;
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("evaluation pool")
        .install(|| items.par_iter().map(f).collect())
}

pub(super) fn run_frontier(run: &FrontierRun) {
    let FrontierRun { segments_dir, output, sets, budgets, policy_filter, query_cap, .. } = *run;
    // A10.1 filtered sets run the native policies only: the offline controls (`proportional`,
    // `calibrated`, `static_flat`) have no filtered path, so asking for them is refused.
    if sets.iter().any(|s| s.filter.is_some()) {
        let names: Vec<&str> = policies()
            .into_iter()
            .filter(|(name, _)| policy_filter.is_none_or(|f| f.contains(*name)))
            .map(|(name, _)| name)
            .collect();
        assert!(
            policy_filter.is_some()
                && policies().iter().all(|(n, p)| p.is_some() || !names.contains(n))
                && !policy_filter.unwrap().contains("calibrated")
                && !policy_filter.unwrap().contains("static_flat"),
            "run_frontier: filtered sets need an explicit list of native policies, got {names:?}"
        );
    }
    let budgets = budgets.to_vec();
    assert!(!output.join("rows.jsonl").exists(), "refusing to overwrite");
    fs_err::create_dir_all(output).unwrap();
    let descriptor: serde_json::Value =
        serde_json::from_slice(&fs_err::read(segments_dir.join("dli_hierarchy.json")).unwrap())
            .unwrap();
    let arity = descriptor["arity"].as_u64().unwrap() as usize;
    let mut loaded: Vec<(usize, Segment)> = descriptor["members"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| {
            let uuid: Uuid = m[0].as_str().unwrap().parse().unwrap();
            let level = m[1].as_u64().unwrap() as usize;
            let path = segments_dir.join("segments").join(uuid.to_string());
            let segment = load_segment(&path, uuid, None, &AtomicBool::new(false), true)
                .unwrap_or_else(|e| panic!("segment {uuid} did not load: {e}"));
            (level, segment)
        })
        .collect();
    loaded.sort_by_key(|(level, _)| std::cmp::Reverse(*level));
    let members: Vec<(usize, &Segment)> = loaded.iter().map(|(l, s)| (*l, s)).collect();
    let index: Vec<Option<MemberIndex>> = members.iter().map(|(l, s)| member_index(*l, s)).collect();
    let total: usize = members.iter().map(|(_, s)| s.available_point_count()).sum();
    let plain_size: usize = members
        .iter()
        .filter(|(l, _)| *l == 0)
        .map(|(_, s)| s.available_point_count())
        .sum();

    let static_ref = run.static_reference.then(|| {
        let started = std::time::Instant::now();
        let template = members.iter().find(|(l, _)| *l > 0).unwrap().1;
        let built = build_static_reference(output, &members, template, run.static_model);
        let secs = started.elapsed().as_secs_f64();
        println!("STATIC_REFERENCE_BUILT seconds={secs:.1} points={}", built.available_point_count());
        (built, secs)
    });
    let static_index = static_ref.as_ref().map(|(s, _)| member_index(1, s).unwrap());

    let mut rows = fs_err::File::create(output.join("rows.jsonl")).unwrap();
    let mut refs = fs_err::File::create(output.join("reference_costs.jsonl")).unwrap();
    let topology = serde_json::json!({
        "members": members.iter().zip(&index).map(|((l, s), m)| serde_json::json!({
            "uuid": s.uuid, "level": l, "live": s.available_point_count(),
            "buckets": m.as_ref().map(|m| m.sizes.len()),
            "bucket_size_max": m.as_ref().map(|m| m.sizes.iter().max().copied()),
            "bucket_size_nonempty": m.as_ref().map(|m| m.sizes.iter().filter(|s| **s > 0).count()),
            "bucket_sizes": m.as_ref().map(|m| m.sizes.clone()),
        })).collect::<Vec<_>>(),
        "total_live": total, "arity": arity, "budgets": budgets,
        "static_reference": static_ref.as_ref().map(|(s, secs)| serde_json::json!({
            "uuid": s.uuid, "build_seconds": secs,
            "bucket_sizes": static_index.as_ref().map(|m| m.sizes.clone()),
        })),
    });
    fs_err::write(output.join("topology.json"), serde_json::to_vec_pretty(&topology).unwrap()).unwrap();
    let calibration = run.calibration_set.map(|set| {
        let started = std::time::Instant::now();
        let fitted = fit_calibration(&members, &index, set, total);
        fs_err::write(output.join("calibration.json"), serde_json::to_vec_pretty(&fitted).unwrap()).unwrap();
        println!("CALIBRATION_FITTED seconds={:.1} queries={}", started.elapsed().as_secs_f64(), set.queries.len());
        fitted
    });

    for set in sets {
        let items: Vec<_> = set.queries.iter().zip(&set.gold).enumerate().take(query_cap).collect();
        // A13 E-1: queries are independent and every work counter is per call or per thread, so they can be
        // evaluated on DLI_EVAL_THREADS threads; rows are written in query order (identical files but timing).
        let per_query = |&(qi, (query, gold)): &(usize, (&Vec<f32>, &Vec<u64>))| -> (Vec<String>, Vec<String>) {
            let (mut refs_q, mut rows_q) = (Vec::<String>::new(), Vec::<String>::new());
            let _ = &mut refs_q;
            // A10.1: filtered sets take the filtered route; reference costs and miss attribution are
            // defined for unfiltered gold only and are not computed.
            if let Some(filter) = &set.filter {
                for &budget in &budgets {
                    for (name, policy) in policies()
                        .into_iter()
                        .filter(|(name, _)| policy_filter.is_none_or(|f| f.contains(*name)))
                    {
                        let policy = policy.expect("checked above: native policies only");
                        let (e, stats) = run_route_filtered(&members, query, arity, budget, policy, filter);
                        let recall = |k: usize| gold[..k].iter().filter(|id| e.hits[..k.min(e.hits.len())].contains(id)).count();
                        let row = serde_json::json!({
                            "set": set.label, "query": qi, "policy": name, "budget": budget, "filtered": true,
                            "k_eff": set.k_eff(qi), "recall10": recall(10), "recall30": recall(30),
                            "recall30_g1": set.recall30_g1(qi, &e.hits),
                            "posting_entries": e.posting_entries, "unique_offsets": e.unique_offsets, "dead_offsets": e.dead_offsets,
                            "original_scored": e.original_scored, "plain_scored": e.plain_scored,
                            "filtered_exact_scored": e.exact_scored,
                            "scored_total": e.original_scored + e.plain_scored + e.exact_scored,
                            "buckets_per_level": e.buckets_per_level,
                            "filtered_route": stats,
                            "elapsed_ns": e.elapsed_ns,
                        });
                        rows_q.push(row.to_string());
                    }
                }
                return (refs_q, rows_q);
            }
            let owners: Vec<Owner> = gold.iter().map(|id| locate(&members, &index, *id)).collect();
            let rankings: Vec<Option<Vec<usize>>> = members
                .iter()
                .zip(&index)
                .map(|((_, s), m)| m.as_ref().map(|_| member_ranking(s, query)))
                .collect();
            // Reference costs for top-10 and top-30 coverage.
            let mut ref_row = serde_json::json!({"set": set.label, "query": qi});
            for k in [10usize, 30] {
                let mut oracle_buckets: HashSet<(usize, usize)> = HashSet::new();
                let mut plain_needed = false;
                let mut depth: std::collections::BTreeMap<usize, usize> = std::collections::BTreeMap::new(); // ordered: A13.6a parity
                for owner in &owners[..k] {
                    match *owner {
                        Owner::Plain(_) => plain_needed = true,
                        Owner::Learned { member, bucket } => {
                            oracle_buckets.insert((member, bucket));
                            let rank = rankings[member]
                                .as_ref()
                                .unwrap()
                                .iter()
                                .position(|b| *b == bucket)
                                .unwrap();
                            let d = depth.entry(member).or_insert(0);
                            *d = (*d).max(rank + 1);
                        }
                    }
                }
                let plain_cost = if plain_needed { plain_size } else { 0 };
                let oracle_cost: usize = oracle_buckets
                    .iter()
                    .map(|(m, b)| index[*m].as_ref().unwrap().sizes[*b])
                    .sum::<usize>()
                    + plain_cost;
                let rank_cost: usize = depth
                    .iter()
                    .map(|(m, d)| {
                        let sizes = &index[*m].as_ref().unwrap().sizes;
                        rankings[*m].as_ref().unwrap()[..*d]
                            .iter()
                            .map(|b| sizes[*b])
                            .sum::<usize>()
                    })
                    .sum::<usize>()
                    + plain_cost;
                ref_row[format!("oracle_cost_top{k}")] = oracle_cost.into();
                ref_row[format!("rank_cost_top{k}")] = rank_cost.into();
                ref_row[format!("oracle_buckets_top{k}")] = oracle_buckets.len().into();
                ref_row[format!("rank_depth_top{k}")] =
                    serde_json::json!(depth.iter().map(|(m, d)| (index[*m].as_ref().unwrap().level, *d)).collect::<Vec<_>>());
            }
            // Static reference: same costs in the flat model.
            if let (Some((static_segment, _)), Some(sidx)) = (&static_ref, &static_index) {
                let ranking = member_ranking(static_segment, query);
                for k in [10usize, 30] {
                    let mut buckets = HashSet::new();
                    let mut d = 0;
                    for id in &gold[..k] {
                        let off = static_segment
                            .id_tracker
                            .borrow()
                            .internal_id_with_behavior((*id).into(), DeferredBehavior::VisibleOnly)
                            .unwrap();
                        let b = sidx.bucket_of[&off];
                        buckets.insert(b);
                        d = d.max(ranking.iter().position(|x| *x == b).unwrap() + 1);
                    }
                    ref_row[format!("static_oracle_cost_top{k}")] =
                        buckets.iter().map(|b| sidx.sizes[*b]).sum::<usize>().into();
                    ref_row[format!("static_rank_cost_top{k}")] =
                        ranking[..d].iter().map(|b| sidx.sizes[*b]).sum::<usize>().into();
                }
            }
            refs_q.push(ref_row.to_string());

            let mut configs: Vec<(String, usize, Evaluated)> = Vec::new();
            for &budget in &budgets {
                for (name, policy) in policies()
                    .into_iter()
                    .filter(|(name, _)| policy_filter.is_none_or(|f| f.contains(*name)))
                {
                    let evaluated = match policy {
                        Some(policy) => run_route(&members, query, arity, budget, policy),
                        None => run_proportional(&members, query, arity, budget),
                    };
                    configs.push((name.to_owned(), budget, evaluated));
                }
                if let Some(calibration) = calibration
                    .as_ref()
                    .filter(|_| policy_filter.is_none_or(|f| f.contains("calibrated")))
                {
                    let evaluated = run_route_with(
                        &members, query, arity, budget, RoutingPolicy::SlotWeighted, Some(calibration),
                    );
                    configs.push(("calibrated".to_owned(), budget, evaluated));
                }
                if let Some((static_segment, _)) = static_ref
                    .as_ref()
                    .filter(|_| policy_filter.is_none_or(|f| f.contains("static_flat")))
                {
                    let single = [(1usize, static_segment)];
                    let evaluated = run_route(&single, query, arity, budget, RoutingPolicy::SlotWeighted);
                    configs.push(("static_flat".to_owned(), budget, evaluated));
                }
            }
            for (name, budget, e) in configs {
                let flat = name == "static_flat";
                let hit_set: HashSet<u64> = e.hits.iter().copied().collect();
                let recall = |k: usize| gold[..k].iter().filter(|id| e.hits[..k.min(e.hits.len())].contains(id)).count();
                // Miss attribution for top-30 gold neighbours (DLI topology only).
                let (mut miss_plain_unselected, mut miss_bucket_unselected, mut miss_lost) = (0, 0, 0);
                let mut unselected_ranks: Vec<(usize, usize)> = Vec::new();
                if !flat {
                    for (id, owner) in gold.iter().zip(&owners) {
                        if hit_set.contains(id) {
                            continue;
                        }
                        match *owner {
                            Owner::Plain(uuid) => {
                                if e.selected.contains(&(uuid, None)) {
                                    miss_lost += 1;
                                } else {
                                    miss_plain_unselected += 1;
                                }
                            }
                            Owner::Learned { member, bucket } => {
                                let m = index[member].as_ref().unwrap();
                                if e.selected.contains(&(m.uuid, Some(bucket))) {
                                    miss_lost += 1;
                                } else {
                                    miss_bucket_unselected += 1;
                                    let rank = rankings[member].as_ref().unwrap().iter().position(|b| *b == bucket).unwrap();
                                    unselected_ranks.push((m.level, rank));
                                }
                            }
                        }
                    }
                }
                let row = serde_json::json!({
                    "set": set.label, "query": qi, "policy": name, "budget": budget,
                    "k_eff": set.k_eff(qi), "recall10": recall(10), "recall30": recall(30),
                    "recall30_g1": set.recall30_g1(qi, &e.hits),
                    "posting_entries": e.posting_entries, "unique_offsets": e.unique_offsets, "dead_offsets": e.dead_offsets,
                    "original_scored": e.original_scored, "plain_scored": e.plain_scored,
                    "scored_total": e.original_scored + e.plain_scored,
                    "buckets_per_level": e.buckets_per_level,
                    "miss_plain_unselected": miss_plain_unselected,
                    "miss_bucket_unselected": miss_bucket_unselected,
                    "miss_selected_but_lost": miss_lost,
                    "unselected_level_rank": unselected_ranks,
                    "elapsed_ns": e.elapsed_ns,
                });
                rows_q.push(row.to_string());
            }
            (refs_q, rows_q)
        };
        for (refs_q, rows_q) in eval_map(&items, per_query) {
            for r in refs_q {
                writeln!(refs, "{r}").unwrap();
            }
            for r in rows_q {
                writeln!(rows, "{r}").unwrap();
            }
        }
        println!("FRONTIER_SET_DONE set={} queries={}", set.label, set.queries.len());
    }
}

/// Static-LMI frontier over a frozen ordinary Qdrant shard (arm S of
/// `research/dli/static_qdrant_vs_dli/`). Mirrors native per-segment search
/// (`LmiIndex::search`): every learned segment routes the cosine-normalised query to
/// the same `nprobe` buckets (capped at its bucket count) and widens by doubling until
/// it has `min(top, live)` hits (`widen_until_filled`); every Plain segment is scored
/// exhaustively. Per-segment top-k lists are merged by score, ties by smaller id.
/// Work counts every scoring pass, including widening re-scores. No DLI descriptor is
/// read. Rows use the DLI frontier schema with `policy = "static_nprobe"` and
/// `budget = nprobe`.
/// Which production search path a timed replay (I6) drives.
pub(super) enum TimedSystem<'a> {
    /// DLI native routing (`route_pinned_traced` with no trace, then resolution) per policy.
    Dli { policies: &'a [(String, RoutingPolicy)] },
    /// Static LMI / IVF: route at nprobe, score with the native scorer, widen until 30 found.
    Static,
    /// HNSW: Qdrant segment search at `ef`.
    Hnsw,
    /// CLI (A14.2): Qdrant segment search with `dli_budget` = knob; a CLI shell answers with its budgeted search.
    Cli,
}

/// How `run_timed` measures.
pub(super) enum TimedMode {
    /// Final benchmark I6: one untimed warm pass, then one timed pass (`timed_rows.jsonl`).
    Primary,
    /// A10.2 memory budget: no warm pass; `passes` timed passes in order (`memory_rows.jsonl`, each row tagged with
    /// its pass). Pass 1 is cold when the job evicted the copy's files from the page cache before the process
    /// started; the last pass is warm. Major page faults of the process are recorded per pass (`memory_passes.json`).
    Memory { passes: usize },
}

/// Major page faults of this process so far (`/proc/self/stat`, field 12).
pub(super) fn major_faults() -> u64 {
    let stat = fs_err::read_to_string("/proc/self/stat").unwrap();
    // The command name (field 2) is parenthesised and may contain spaces; count fields after it.
    let after = &stat[stat.rfind(')').unwrap() + 2..];
    after.split_whitespace().nth(9).unwrap().parse().unwrap()
}

/// Peak resident set size of this process in KiB (`VmHWM` in `/proc/self/status`).
pub(super) fn peak_rss_kib() -> u64 {
    let status = fs_err::read_to_string("/proc/self/status").unwrap();
    status
        .lines()
        .find_map(|l| l.strip_prefix("VmHWM:"))
        .and_then(|v| v.split_whitespace().next())
        .unwrap()
        .parse()
        .unwrap()
}

/// Timed replay (final benchmark I6, PREREGISTRATION.md §4): on the same flushed copy as the
/// work replay, drive each arm's production search path with tracing and counters off. One
/// untimed pass over every (query, knob) warms caches, then a timed pass measures each query end
/// to end (all segments plus merge) on this one thread. Recall is computed after the clock stops,
/// as a consistency check against the work replay. Rows go to `timed_rows.jsonl`.
pub(super) fn run_timed(segments_dir: &Path, output: &Path, sets: &[QuerySet], system: &TimedSystem, knobs: &[usize], query_cap: usize, mode: TimedMode) {
    use segment::data_types::vectors::{QueryVector, VectorInternal};
    use segment::index::candidate_scoring::score_candidates_generic;
    use segment::types::{SearchParams, WithPayload, WithVector};
    let rows_name = match mode {
        TimedMode::Primary => "timed_rows.jsonl",
        TimedMode::Memory { .. } => "memory_rows.jsonl",
    };
    assert!(!output.join(rows_name).exists(), "refusing to overwrite");
    fs_err::create_dir_all(output).unwrap();
    let load = |uuid: Uuid| {
        let path = segments_dir.join("segments").join(uuid.to_string());
        load_segment(&path, uuid, None, &AtomicBool::new(false), true).unwrap_or_else(|e| panic!("segment {uuid} did not load: {e}"))
    };
    // DLI members come from the hierarchy descriptor (level order as in `run_frontier`); the other
    // systems use every segment of the copy.
    let (arity, mut loaded): (usize, Vec<(usize, Segment)>) = if matches!(system, TimedSystem::Dli { .. }) {
        let d: serde_json::Value = serde_json::from_slice(&fs_err::read(segments_dir.join("dli_hierarchy.json")).unwrap()).unwrap();
        let members = d["members"].as_array().unwrap().iter().map(|m| {
            (m[1].as_u64().unwrap() as usize, load(m[0].as_str().unwrap().parse().unwrap()))
        });
        (d["arity"].as_u64().unwrap() as usize, members.collect())
    } else {
        let all = fs_err::read_dir(segments_dir.join("segments"))
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.is_dir() && !p.file_name().unwrap().to_string_lossy().starts_with('.'))
            .map(|p| (0usize, load(p.file_name().unwrap().to_string_lossy().parse().unwrap())));
        (0, all.collect())
    };
    loaded.sort_by_key(|(level, s)| (std::cmp::Reverse(*level), s.uuid));
    let members: Vec<(usize, &Segment)> = loaded.iter().map(|(l, s)| (*l, s)).collect();
    let stopped = AtomicBool::new(false);
    let context = VectorQueryContext::default();
    let labels: Vec<(String, Option<RoutingPolicy>)> = match system {
        TimedSystem::Dli { policies } => policies.iter().map(|(n, p)| (n.clone(), Some(*p))).collect(),
        TimedSystem::Static => vec![("static_nprobe".into(), None)],
        TimedSystem::Hnsw => vec![("hnsw_ef".into(), None)],
        TimedSystem::Cli => vec![("cli_budget".into(), None)],
    };
    let search = |query: &[f32], policy: Option<RoutingPolicy>, knob: usize, filter: Option<&segment::types::Filter>| -> Vec<u64> {
        match system {
            TimedSystem::Dli { .. } => {
                let routed = match filter {
                    None => route_pinned_traced(&members, query, arity, knob, &context, policy.unwrap(), TOP, None, None).unwrap(),
                    Some(filter) => {
                        crate::collection_manager::dli_native_route::route_pinned_filtered_traced(
                            &members, query, arity, knob, &context, policy.unwrap(), filter, TOP, None,
                        )
                        .unwrap()
                        .0
                    }
                };
                match resolve_pinned_candidates(&members, routed, TOP).unwrap() {
                    CandidateResolution::Resolved(hits) => hits.into_iter().map(|h| num(h.id)).collect(),
                    CandidateResolution::ExactFallback(reason) => panic!("frozen topology must resolve: {reason:?}"),
                }
            }
            TimedSystem::Static | TimedSystem::Hnsw | TimedSystem::Cli => {
                let original = QueryVector::Nearest(VectorInternal::Dense(query.to_vec()));
                let routed = QueryVector::Nearest(VectorInternal::Dense(distance().preprocess_vector::<f32>(query.to_vec())));
                let mut hits: Vec<(f32, u64)> = Vec::new();
                for (_, segment) in &members {
                    if let (Some(filter), TimedSystem::Static) = (filter, system) {
                        let f = static_filtered_segment(segment, &original, filter, knob, &context, false);
                        let tracker = segment.id_tracker.borrow();
                        hits.extend(f.hits.into_iter().map(|h| (h.score, num(tracker.external_id(h.idx).expect("live offset")))));
                        continue;
                    }
                    let data = &segment.vector_data[DEFAULT_VECTOR_NAME];
                    let index = data.vector_index.borrow();
                    let state = match (&*index, system) {
                        (VectorIndexEnum::Lmi(lmi), TimedSystem::Static) => lmi.routing_state(),
                        _ => None,
                    };
                    if let Some(state) = state {
                        let tracker = segment.id_tracker.borrow();
                        let storage = data.vector_storage.borrow();
                        let buckets = state.postings().len();
                        let needed = TOP.min(tracker.available_point_count());
                        let mut probe = knob.clamp(1, buckets);
                        let found = loop {
                            let (candidates, _) = state.candidates_with_raw_count(&routed, probe, &stopped).unwrap().expect("dense query");
                            let found = score_candidates_generic(&original, &candidates, TOP, &*tracker, &*storage, &context).unwrap();
                            if found.len() >= needed || probe >= buckets {
                                break found;
                            }
                            probe = probe.saturating_mul(2).min(buckets);
                        };
                        hits.extend(found.into_iter().map(|h| (h.score, num(tracker.external_id(h.idx).expect("live offset")))));
                    } else {
                        drop(index);
                        let params = if matches!(system, TimedSystem::Cli) {
                            SearchParams { dli_budget: Some(knob), ..Default::default() }
                        } else {
                            SearchParams { hnsw_ef: Some(knob), ..Default::default() }
                        };
                        let found = segment
                            .search(DEFAULT_VECTOR_NAME, &original, &WithPayload::from(false), &WithVector::Bool(false), filter, TOP, Some(&params))
                            .unwrap();
                        hits.extend(found.into_iter().map(|p| (p.score, num(p.id))));
                    }
                }
                hits.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                hits.into_iter().take(TOP).map(|h| h.1).collect()
            }
        }
    };
    let passes = match mode {
        TimedMode::Primary => {
            // Warm pass: every (query, policy, knob) once, untimed.
            for set in sets {
                for query in set.queries.iter().take(query_cap) {
                    for (_, policy) in &labels {
                        for &knob in knobs {
                            std::hint::black_box(search(query, *policy, knob, set.filter.as_ref()));
                        }
                    }
                }
            }
            1
        }
        TimedMode::Memory { passes } => passes,
    };
    let mut rows = fs_err::File::create(output.join(rows_name)).unwrap();
    let mut pass_log = Vec::new();
    for pass in 1..=passes {
        let faults_before = major_faults();
        let pass_started = std::time::Instant::now();
        for set in sets {
            for (qi, (query, gold)) in set.queries.iter().zip(&set.gold).enumerate().take(query_cap) {
                for (name, policy) in &labels {
                    for &knob in knobs {
                        let started = std::time::Instant::now();
                        let ids = std::hint::black_box(search(query, *policy, knob, set.filter.as_ref()));
                        let elapsed_ns = started.elapsed().as_nanos();
                        let recall30 = gold[..TOP].iter().filter(|id| ids.contains(id)).count();
                        let mut row = serde_json::json!({"set": set.label, "query": qi, "policy": name, "budget": knob,
                            "elapsed_ns": elapsed_ns, "recall30": recall30, "recall30_g1": set.recall30_g1(qi, &ids)});
                        if matches!(mode, TimedMode::Memory { .. }) {
                            row["pass"] = pass.into();
                        }
                        writeln!(rows, "{row}").unwrap();
                    }
                }
            }
        }
        pass_log.push(serde_json::json!({"pass": pass, "seconds": pass_started.elapsed().as_secs_f64(),
            "major_faults": major_faults() - faults_before}));
    }
    if matches!(mode, TimedMode::Memory { .. }) {
        fs_err::write(
            output.join("memory_passes.json"),
            serde_json::to_vec_pretty(&serde_json::json!({"passes": pass_log, "peak_rss_kib": peak_rss_kib()})).unwrap(),
        )
        .unwrap();
    }
    println!("TIMED_REPLAY_DONE sets={} knobs={} policies={} passes={passes}", sets.len(), knobs.len(), labels.len());
}

/// Stored-vector oracle sample (final benchmark I5, PREREGISTRATION.md §2.3): from a flushed shard
/// copy, `count` live points evenly spaced over the sorted live ids, written to
/// `stored_sample.bin` as records of (id: u64 LE, d × f16 LE; d = 768 unless A9 sets the geometry). The f32 values read back are
/// widened f16, so narrowing them again recovers the stored bits exactly. Each sampled id must be
/// visible in exactly one segment. `oracle_check.py` compares the bits with the planner's model.
pub(super) fn dump_stored_sample(segments_dir: &Path, output: &Path, count: usize) {
    use segment::data_types::vectors::VectorInternal;
    use segment::vector_storage::VectorStorageRead as _;
    use common::generic_consts::Random;
    let loaded: Vec<Segment> = fs_err::read_dir(segments_dir.join("segments"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.is_dir() && !path.file_name().unwrap().to_string_lossy().starts_with('.'))
        .map(|path| {
            let uuid: Uuid = path.file_name().unwrap().to_string_lossy().parse().unwrap();
            load_segment(&path, uuid, None, &AtomicBool::new(false), true)
                .unwrap_or_else(|e| panic!("segment {uuid} did not load: {e}"))
        })
        .collect();
    let mut live: Vec<u64> = Vec::new();
    for segment in &loaded {
        let tracker = segment.id_tracker.borrow();
        for (id, _) in tracker.point_mappings().iter_from(None) {
            if segment.has_point(id, DeferredBehavior::VisibleOnly) {
                live.push(num(id));
            }
        }
    }
    live.sort_unstable();
    let before = live.len();
    live.dedup();
    assert_eq!(before, live.len(), "a live id is visible in two segments");
    let n = count.min(live.len());
    let picks: Vec<u64> = (0..n).map(|i| live[i * live.len() / n]).collect();
    fs_err::create_dir_all(output).unwrap();
    let mut out = std::io::BufWriter::new(fs_err::File::create(output.join("stored_sample.bin")).unwrap());
    for id in &picks {
        let mut found = None;
        for segment in &loaded {
            let internal = segment.id_tracker.borrow().internal_id_with_behavior((*id).into(), DeferredBehavior::VisibleOnly);
            if let Some(offset) = internal {
                assert!(found.is_none(), "sampled id {id} visible in two segments");
                let storage = segment.vector_data[DEFAULT_VECTOR_NAME].vector_storage.borrow();
                let VectorInternal::Dense(v) = storage.get_vector_opt::<Random>(offset).expect("stored vector").to_owned() else {
                    panic!("dense vector expected")
                };
                assert_eq!(v.len(), dims(), "dimension");
                found = Some(v);
            }
        }
        let v = found.unwrap_or_else(|| panic!("sampled id {id} not found"));
        out.write_all(&id.to_le_bytes()).unwrap();
        for x in v {
            let h = half::f16::from_f32(x);
            assert_eq!(h.to_f32(), x, "stored value is not an f16");
            out.write_all(&h.to_le_bytes()).unwrap();
        }
    }
    out.flush().unwrap();
    println!("STORED_SAMPLE written={} live={}", picks.len(), live.len());
}

/// Whether an LMI router is the research centroid router (IVF-Flat): one Linear layer, zero bias,
/// unit-norm rows (`training.rs::centroid_router`). An MLP router has hidden layers and ReLU.
fn is_centroid_router(router: &segment::index::lmi_index::MlpRouter) -> bool {
    use segment::index::lmi_index::RouterLayer;
    match router.layers.as_slice() {
        [RouterLayer::Linear(l)] => {
            l.bias.iter().all(|b| *b == 0.0)
                && l.weights.chunks_exact(l.in_features).all(|row| {
                    let n: f64 = row.iter().map(|x| f64::from(*x) * f64::from(*x)).sum::<f64>().sqrt();
                    (n - 1.0).abs() < 1e-3
                })
        }
        _ => false,
    }
}

/// IVF check (I4): the router's top-`nprobe` buckets must be the `nprobe` best centroids by dot
/// product with the routed query. Compared as score sequences, so ties may resolve either way.
fn assert_centroid_ranking(router: &segment::index::lmi_index::MlpRouter, routed: &[f32], picked: &[usize]) {
    use segment::index::lmi_index::RouterLayer;
    let [RouterLayer::Linear(l)] = router.layers.as_slice() else { panic!("not a centroid router") };
    let scores: Vec<f64> = l
        .weights
        .chunks_exact(l.in_features)
        .map(|row| row.iter().zip(routed).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum())
        .collect();
    let mut best = scores.clone();
    best.sort_by(|a, b| b.total_cmp(a));
    let got: Vec<f64> = picked.iter().map(|&b| scores[b]).collect();
    for (k, (g, w)) in got.iter().zip(&best).enumerate() {
        assert!((g - w).abs() <= 1e-6, "IVF: router bucket rank {k} has centroid score {g}, best is {w}");
    }
}

/// HNSW arm of the final benchmark (research/dli/final_benchmark/PREREGISTRATION.md §3.3):
/// for every query and every `ef`, search each copied segment through Qdrant's own segment
/// search (HNSW graph on indexed segments, full scan on plain ones), merge the per-segment
/// top-30, and count every scored vector with the thread-local `TaskScoringProfileGuard`. That
/// counts graph traversal, entry points and plain scans; index builds are not counted.
pub(super) fn run_hnsw_frontier(segments_dir: &Path, output: &Path, sets: &[QuerySet], efs: &[usize], query_cap: usize) {
    use segment::data_types::vectors::{QueryVector, VectorInternal};
    use segment::index::hnsw_index::point_scorer::{TaskScoringProfileGuard, scoring_task_success_snapshot};
    use segment::types::{SearchParams, WithPayload, WithVector};
    assert!(!output.join("rows.jsonl").exists(), "refusing to overwrite");
    fs_err::create_dir_all(output).unwrap();
    let mut loaded: Vec<Segment> = fs_err::read_dir(segments_dir.join("segments"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.is_dir() && !path.file_name().unwrap().to_string_lossy().starts_with('.'))
        .map(|path| {
            let uuid: Uuid = path.file_name().unwrap().to_string_lossy().parse().unwrap();
            load_segment(&path, uuid, None, &AtomicBool::new(false), true)
                .unwrap_or_else(|e| panic!("segment {uuid} did not load: {e}"))
        })
        .collect();
    loaded.sort_by_key(|s| s.uuid);
    let kind = |s: &Segment| match &*s.vector_data[DEFAULT_VECTOR_NAME].vector_index.borrow() {
        VectorIndexEnum::Hnsw(_) => "hnsw",
        VectorIndexEnum::Plain(_) => "plain",
        VectorIndexEnum::Lmi(_) => "lmi",
        VectorIndexEnum::SparseRam(_)
        | VectorIndexEnum::SparseCompressedImmutableRamF32(_)
        | VectorIndexEnum::SparseCompressedImmutableRamF16(_)
        | VectorIndexEnum::SparseCompressedImmutableRamU8(_)
        | VectorIndexEnum::SparseCompressedMmapF32(_)
        | VectorIndexEnum::SparseCompressedMmapF16(_)
        | VectorIndexEnum::SparseCompressedMmapU8(_) => "other",
    };
    let topology: Vec<serde_json::Value> = loaded
        .iter()
        .map(|s| serde_json::json!({"uuid": s.uuid, "appendable": s.is_appendable(), "live": s.available_point_count(),
            "deleted": s.deleted_point_count(), "index": kind(s)}))
        .collect();
    assert!(loaded.iter().all(|s| kind(s) != "lmi" && kind(s) != "other"), "HNSW arm: unexpected index kind");
    fs_err::write(
        output.join("topology.json"),
        serde_json::to_vec_pretty(&serde_json::json!({"segments": topology,
            "total_live": loaded.iter().map(|s| s.available_point_count()).sum::<usize>(), "efs": efs})).unwrap(),
    )
    .unwrap();
    let mut rows = fs_err::File::create(output.join("rows.jsonl")).unwrap();
    for set in sets {
        let items: Vec<_> = set.queries.iter().zip(&set.gold).enumerate().take(query_cap).collect();
        // A13 E-1: per-query evaluation on DLI_EVAL_THREADS threads; work counters are per call or per thread.
        let per_query = |&(qi, (query, gold)): &(usize, (&Vec<f32>, &Vec<u64>))| -> Vec<String> {
            let mut rows_q = Vec::<String>::new();
            let original = QueryVector::Nearest(VectorInternal::Dense(query.clone()));
            // Every ef, then Qdrant's exact search on the same snapshot (the HNSW known-answer row,
            // PREREGISTRATION.md §6 gate 4), recorded as policy `hnsw_exact` with budget 0.
            for (ef, exact) in efs.iter().map(|&e| (e, false)).chain(std::iter::once((0, true))) {
                let params = SearchParams { hnsw_ef: (!exact).then_some(ef), exact, ..Default::default() };
                let started = std::time::Instant::now();
                let (mut graph_scored, mut plain_scored) = (0usize, 0usize);
                let mut hits: Vec<(f32, u64)> = Vec::new();
                for segment in &loaded {
                    let guard = TaskScoringProfileGuard::begin();
                    // A10.1: Qdrant's own filtered search (payload-index plan switch, filterable HNSW).
                    let found = segment
                        .search(DEFAULT_VECTOR_NAME, &original, &WithPayload::from(false), &WithVector::Bool(false), set.filter.as_ref(), TOP, Some(&params))
                        .unwrap();
                    let scored = scoring_task_success_snapshot() as usize;
                    drop(guard);
                    if kind(segment) == "hnsw" {
                        graph_scored += scored;
                    } else {
                        plain_scored += scored;
                    }
                    hits.extend(found.into_iter().map(|p| (p.score, num(p.id))));
                }
                hits.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                let ids: Vec<u64> = hits.iter().take(TOP).map(|h| h.1).collect();
                let recall = |k: usize| gold[..k].iter().filter(|id| ids[..k.min(ids.len())].contains(id)).count();
                let row = serde_json::json!({
                    "set": set.label, "query": qi, "policy": if exact { "hnsw_exact" } else { "hnsw_ef" }, "budget": ef,
                    "k_eff": set.k_eff(qi), "recall10": recall(10), "recall30": recall(30),
                    "recall30_g1": set.recall30_g1(qi, &ids),
                    "original_scored": graph_scored, "plain_scored": plain_scored,
                    "scored_total": graph_scored + plain_scored, "filtered": set.filter.is_some(),
                    "elapsed_ns": started.elapsed().as_nanos(),
                });
                rows_q.push(row.to_string());
            }
            rows_q
        };
        for rows_q in eval_map(&items, per_query) {
            for r in rows_q {
                writeln!(rows, "{r}").unwrap();
            }
        }
        println!("HNSW_FRONTIER_SET_DONE set={} queries={}", set.label, set.queries.len());
    }
}

/// What one filtered static-arm segment search did (A10.1).
#[derive(Default)]
pub(super) struct SegmentFiltered {
    pub(super) hits: Vec<common::types::ScoredPointOffset>,
    /// Routed plan: scored surviving candidates, summed over its widening steps.
    pub(super) routed_scored: usize,
    /// Exact plan of a learned segment: every matching point scored (Plain filtered path).
    pub(super) exact_scored: usize,
    /// Plain (unindexed) segment: its matching points, all scored.
    pub(super) plain_scored: usize,
    pub(super) raw: usize,
    pub(super) unique: usize,
    pub(super) surviving: usize,
    pub(super) widened: usize,
    pub(super) exact_plan: bool,
}

/// Static LMI under a filter (A10.1, S-LMI/4 arm): the learned segment's own filtered search with
/// its starting probe width taken from the request (`FilterProbePolicy::FixedProbe { nprobe }`):
/// the break-even rule at that probe volume chooses exact or routed, and the routed plan widens
/// by doubling until `min(top, live)` hits. A Plain segment scores every live point that matches.
/// With `count`, exact-plan work is read from the per-task scorer counter (counters off for the
/// timed replay).
pub(super) fn static_filtered_segment(
    segment: &Segment,
    original: &segment::data_types::vectors::QueryVector,
    filter: &segment::types::Filter,
    nprobe: usize,
    context: &VectorQueryContext,
    count: bool,
) -> SegmentFiltered {
    use segment::index::candidate_scoring::score_candidates_quantized_profiled;
    use segment::index::hnsw_index::point_scorer::{TaskScoringProfileGuard, scoring_task_success_snapshot};
    use segment::index::lmi_index::filtered::{FilterProbePolicy, FilteredSearchMode};
    use segment::vector_storage::VectorStorageRead as _;
    let data = &segment.vector_data[DEFAULT_VECTOR_NAME];
    let index = data.vector_index.borrow();
    let mut out = SegmentFiltered::default();
    if let VectorIndexEnum::Lmi(lmi) = &*index
        && lmi.routing_state().is_some()
    {
        let guard = count.then(TaskScoringProfileGuard::begin);
        let mode = FilteredSearchMode::Policy(FilterProbePolicy::FixedProbe { nprobe });
        let (hits, record) = lmi.filtered_search_research(original, filter, TOP, &mode, context).unwrap();
        let task = if count { scoring_task_success_snapshot() as usize } else { 0 };
        drop(guard);
        match record.routed {
            Some(routed) => {
                out.routed_scored = routed.cumulative.scored;
                out.raw = routed.cumulative.raw_offsets;
                out.unique = routed.cumulative.unique_candidates;
                out.surviving = routed.cumulative.surviving;
                out.widened = routed.widenings;
            }
            None => {
                out.exact_plan = true;
                out.exact_scored = task;
            }
        }
        out.hits = hits;
        return out;
    }
    drop(index);
    let tracker = segment.id_tracker.borrow();
    let storage = data.vector_storage.borrow();
    let matching: Vec<u32> = segment
        .payload_index
        .borrow()
        .with_view(|view| -> segment::common::operation_error::OperationResult<Vec<u32>> {
            use common::condition_checker::ConditionChecker as _;
            use segment::index::PayloadIndexRead as _;
            let checker = view.filter_context(filter)?;
            let mut kept = Vec::new();
            for offset in 0..storage.total_vector_count() as u32 {
                if checker.check(offset)? {
                    kept.push(offset);
                }
            }
            Ok(kept)
        })
        .unwrap();
    let (found, stats) =
        score_candidates_quantized_profiled(original, &matching, TOP, &*tracker, &*storage, None, context).unwrap();
    out.plain_scored = stats.scored_vectors;
    out.hits = found;
    out
}

pub(super) fn run_static_frontier(
    segments_dir: &Path,
    output: &Path,
    sets: &[QuerySet],
    nprobes: &[usize],
    query_cap: usize,
) {
    use segment::data_types::vectors::{QueryVector, VectorInternal};
    use segment::index::candidate_scoring::score_candidates_quantized_profiled;
    use segment::vector_storage::VectorStorageRead as _;
    assert!(!output.join("rows.jsonl").exists(), "refusing to overwrite");
    fs_err::create_dir_all(output).unwrap();
    let mut loaded: Vec<Segment> = fs_err::read_dir(segments_dir.join("segments"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.is_dir() && !path.file_name().unwrap().to_string_lossy().starts_with('.'))
        .map(|path| {
            let uuid: Uuid = path.file_name().unwrap().to_string_lossy().parse().unwrap();
            load_segment(&path, uuid, None, &AtomicBool::new(false), true)
                .unwrap_or_else(|e| panic!("segment {uuid} did not load: {e}"))
        })
        .collect();
    loaded.sort_by_key(|s| s.uuid);
    let total_live: usize = loaded.iter().map(|s| s.available_point_count()).sum();
    let topology: Vec<serde_json::Value> = loaded
        .iter()
        .map(|s| {
            let index = s.vector_data[DEFAULT_VECTOR_NAME].vector_index.borrow();
            let buckets = match &*index {
                VectorIndexEnum::Lmi(lmi) => lmi.routing_state().map(|st| st.postings().len()),
                _ => None,
            };
            let router = if let VectorIndexEnum::Lmi(lmi) = &*index {
                lmi.routing_state().map(|st| if is_centroid_router(st.router()) { "centroid" } else { "mlp" })
            } else {
                None
            };
            serde_json::json!({"uuid": s.uuid, "appendable": s.is_appendable(), "live": s.available_point_count(),
                "deleted": s.deleted_point_count(), "learned_buckets": buckets, "router": router})
        })
        .collect();
    // The IVF arm must route every learned segment with the centroid router; S-LMI with none.
    let expect_centroid = std::env::var("LMI_RESEARCH_ROUTER").as_deref() == Ok("centroid");
    for t in &topology {
        if let Some(kind) = t["router"].as_str() {
            assert_eq!(kind == "centroid", expect_centroid, "segment {} has a {kind} router", t["uuid"]);
        }
    }
    fs_err::write(
        output.join("topology.json"),
        serde_json::to_vec_pretty(&serde_json::json!({"segments": topology, "total_live": total_live, "nprobes": nprobes})).unwrap(),
    )
    .unwrap();
    let stopped = AtomicBool::new(false);
    let context = VectorQueryContext::default();
    let mut rows = fs_err::File::create(output.join("rows.jsonl")).unwrap();
    let centroid_checks = std::sync::atomic::AtomicUsize::new(0);
    for set in sets {
        let items: Vec<_> = set.queries.iter().zip(&set.gold).enumerate().take(query_cap).collect();
        // A13 E-1: per-query evaluation on DLI_EVAL_THREADS threads; work counters are per call or per thread.
        let per_query = |&(qi, (query, gold)): &(usize, (&Vec<f32>, &Vec<u64>))| -> Vec<String> {
            let mut rows_q = Vec::<String>::new();
            let original = QueryVector::Nearest(VectorInternal::Dense(query.clone()));
            let routed = QueryVector::Nearest(VectorInternal::Dense(
                distance().preprocess_vector::<f32>(query.clone()),
            ));
            for &nprobe in nprobes {
                let started = std::time::Instant::now();
                let (mut learned_scored, mut plain_scored, mut raw, mut unique, mut dead) = (0, 0, 0, 0, 0);
                let mut widened = 0usize;
                let mut hits: Vec<(f32, u64)> = Vec::new();
                let (mut exact_scored, mut surviving, mut exact_plans) = (0usize, 0usize, 0usize);
                for segment in &loaded {
                    if let Some(filter) = &set.filter {
                        let f = static_filtered_segment(segment, &original, filter, nprobe, &context, true);
                        learned_scored += f.routed_scored;
                        exact_scored += f.exact_scored;
                        plain_scored += f.plain_scored;
                        raw += f.raw;
                        unique += f.unique;
                        surviving += f.surviving;
                        widened += f.widened;
                        exact_plans += usize::from(f.exact_plan);
                        let tracker = segment.id_tracker.borrow();
                        for hit in f.hits {
                            hits.push((hit.score, num(tracker.external_id(hit.idx).expect("scored offset is live"))));
                        }
                        continue;
                    }
                    let data = &segment.vector_data[DEFAULT_VECTOR_NAME];
                    let index = data.vector_index.borrow();
                    let tracker = segment.id_tracker.borrow();
                    let storage = data.vector_storage.borrow();
                    let deleted = tracker.deleted_point_bitslice();
                    let is_dead = |o: u32| {
                        let i = o as usize;
                        i >= storage.total_vector_count()
                            || deleted.get(i).map_or(true, |b| *b)
                            || storage.is_deleted_vector(o)
                    };
                    let state = match &*index {
                        VectorIndexEnum::Lmi(lmi) => lmi.routing_state(),
                        _ => None,
                    };
                    let segment_hits = if let Some(state) = state {
                        let buckets = state.postings().len();
                        let needed = TOP.min(tracker.available_point_count());
                        let mut probe = nprobe.clamp(1, buckets);
                        if expect_centroid {
                            let QueryVector::Nearest(VectorInternal::Dense(v)) = &routed else { unreachable!() };
                            let picked = state.router().top_buckets_with_stop(v, probe, &stopped).unwrap();
                            assert_centroid_ranking(state.router(), v, &picked);
                            centroid_checks.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        loop {
                            let (candidates, raw_count) = state
                                .candidates_with_raw_count(&routed, probe, &stopped)
                                .unwrap()
                                .expect("dense query");
                            raw += raw_count;
                            unique += candidates.len();
                            dead += candidates.iter().filter(|&&o| is_dead(o)).count();
                            let (found, stats) = score_candidates_quantized_profiled(
                                &original, &candidates, TOP, &*tracker, &*storage, None, &context,
                            )
                            .unwrap();
                            learned_scored += stats.scored_vectors;
                            if found.len() >= needed || probe >= buckets {
                                break found;
                            }
                            probe = probe.saturating_mul(2).min(buckets);
                            widened += 1;
                        }
                    } else {
                        let all: Vec<u32> = (0..storage.total_vector_count() as u32).collect();
                        let (found, stats) = score_candidates_quantized_profiled(
                            &original, &all, TOP, &*tracker, &*storage, None, &context,
                        )
                        .unwrap();
                        plain_scored += stats.scored_vectors;
                        found
                    };
                    for hit in segment_hits {
                        let id = tracker.external_id(hit.idx).expect("scored offset is live");
                        hits.push((hit.score, num(id)));
                    }
                }
                hits.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                let ids: Vec<u64> = hits.iter().take(TOP).map(|h| h.1).collect();
                let recall = |k: usize| gold[..k].iter().filter(|id| ids[..k.min(ids.len())].contains(id)).count();
                let row = serde_json::json!({
                    "set": set.label, "query": qi, "policy": "static_nprobe", "budget": nprobe,
                    "k_eff": set.k_eff(qi), "recall10": recall(10), "recall30": recall(30),
                    "recall30_g1": set.recall30_g1(qi, &ids),
                    "posting_entries": raw, "unique_offsets": unique, "dead_offsets": dead,
                    "original_scored": learned_scored, "plain_scored": plain_scored,
                    "filtered_exact_scored": exact_scored, "filtered_surviving": surviving,
                    "filtered_exact_plans": exact_plans, "filtered": set.filter.is_some(),
                    "scored_total": learned_scored + plain_scored + exact_scored, "widened": widened,
                    "elapsed_ns": started.elapsed().as_nanos(),
                });
                rows_q.push(row.to_string());
            }
            rows_q
        };
        for rows_q in eval_map(&items, per_query) {
            for r in rows_q {
                writeln!(rows, "{r}").unwrap();
            }
        }
        println!("STATIC_FRONTIER_SET_DONE set={} queries={} centroid_ranking_checks={}", set.label, set.queries.len(), centroid_checks.load(std::sync::atomic::Ordering::Relaxed));
    }
}

#[test]
fn g1_recall_counts_tied_copies_and_caps_at_top() {
    // Query 0: 30 stored-gold ids 1..=30 plus two copies (31, 32) tied within eps at rank 30.
    // Query 1: exactly the 30 ids 101..=130.
    let dir = tempfile::tempdir().unwrap();
    let ids: Vec<u64> = (1..=32).chain(101..=130).collect();
    let off: Vec<u64> = vec![0, 32, 62];
    let write = |name: &str, v: &[u64]| {
        let p = dir.path().join(name);
        fs_err::write(&p, v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        p
    };
    let (tie, offsets) = (write("t.tie.u64", &ids), write("t.tie_off.u64", &off));
    let set = QuerySet {
        label: "t".into(),
        queries: vec![vec![0.0; 768]; 2],
        gold: vec![(1..=30).collect(), (101..=130).collect()],
        ties: None,
        filter: None,
    }
    .with_ties(&tie, &offsets);
    // A tied copy (31) returned in place of gold id 30 counts; an outside id (999) does not.
    let mut returned: Vec<u64> = (1..=29).collect();
    returned.push(31);
    assert_eq!(set.recall30_g1(0, &returned), Some(30));
    returned[0] = 999;
    assert_eq!(set.recall30_g1(0, &returned), Some(29));
    // Duplicates in the returned list count once; ids beyond the first 30 are ignored.
    let dup: Vec<u64> = std::iter::repeat_n(1, 30).chain(2..=32).collect();
    assert_eq!(set.recall30_g1(0, &dup), Some(1));
    // Query 1 has no ties: the source and G1 rules agree.
    let exact: Vec<u64> = (101..=130).collect();
    assert_eq!(set.recall30_g1(1, &exact), Some(30));
    // Plans without tie sets give None.
    let plain = QuerySet { label: "p".into(), queries: vec![vec![0.0; 768]], gold: vec![(1..=30).collect()], ties: None, filter: None };
    assert_eq!(plain.recall30_g1(0, &exact), None);
}


#[cfg(test)]
fn router_fixture(layers: Vec<segment::index::lmi_index::RouterLayer>) -> segment::index::lmi_index::MlpRouter {
    segment::index::lmi_index::MlpRouter { layers }
}

#[cfg(test)]
fn unit_linear(rows: &[[f32; 3]], bias: f32) -> segment::index::lmi_index::RouterLayer {
    let weights: Vec<f32> = rows
        .iter()
        .flat_map(|r| {
            let n = r.iter().map(|x| x * x).sum::<f32>().sqrt();
            r.iter().map(move |x| x / n)
        })
        .collect();
    segment::index::lmi_index::RouterLayer::Linear(segment::index::lmi_index::LinearLayer {
        in_features: 3,
        out_features: rows.len(),
        weights,
        bias: vec![bias; rows.len()],
    })
}

#[test]
fn ivf_router_classifier_and_centroid_ranking() {
    use segment::index::lmi_index::RouterLayer;
    let rows = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0]];
    let centroid = router_fixture(vec![unit_linear(&rows, 0.0)]);
    assert!(is_centroid_router(&centroid));
    assert!(!is_centroid_router(&router_fixture(vec![unit_linear(&rows, 0.5)])), "nonzero bias");
    assert!(
        !is_centroid_router(&router_fixture(vec![unit_linear(&rows, 0.0), RouterLayer::ReLU, unit_linear(&rows[..3], 0.0)])),
        "an MLP is not a centroid router"
    );
    // Query close to bucket 2 (0.6, 0.8), then 1, then 0: the best three are [2, 1, 0].
    let q = [0.5_f32, 0.8, 0.1];
    let stopped = AtomicBool::new(false);
    let picked = centroid.top_buckets_with_stop(&q, 3, &stopped).unwrap();
    assert_centroid_ranking(&centroid, &q, &picked);
    assert_eq!(picked, vec![2, 1, 0]);
}

#[test]
#[should_panic(expected = "IVF: router bucket rank")]
fn ivf_centroid_ranking_rejects_a_wrong_pick() {
    let rows = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0]];
    let centroid = router_fixture(vec![unit_linear(&rows, 0.0)]);
    assert_centroid_ranking(&centroid, &[0.5, 0.8, 0.1], &[3, 1, 0]);
}

/// A10.1, static arm: a learned segment takes the exact plan when the filter's matches fit in the
/// probe volume at the requested nprobe, and the routed plan (widened to fill) otherwise; a Plain
/// segment scores exactly its matches. Every returned point matches; work counts only matches.
#[test]
fn static_filtered_segment_plans_and_counts() {
    use segment::data_types::vectors::{QueryVector, VectorInternal, only_default_vector};
    use segment::entry::entry_point::SegmentEntry;
    use segment::segment_constructor::simple_segment_constructor::build_simple_segment;
    use segment::types::{Condition, Filter, HasIdCondition, PointIdType};
    let _scope = common::ambient::unmeasured_guard(common::reason::reason("A10 static filtered test"));
    let root = tempfile::tempdir().unwrap();
    let staging = tempfile::tempdir().unwrap();
    let rows: Vec<(u64, [f32; 2])> = (0..8)
        .map(|i| {
            let a = std::f32::consts::TAU * i as f32 / 8.0;
            (i + 1, [a.cos(), a.sin()])
        })
        .collect();
    let mut src = build_simple_segment(root.path(), 2, Distance::Cosine).unwrap();
    for (id, v) in &rows {
        src.upsert_point(*id, (*id).into(), only_default_vector(v)).unwrap();
    }
    let mut config = src.config().clone();
    config.vector_data.get_mut(DEFAULT_VECTOR_NAME).unwrap().index = Indexes::LmiTrained(LmiConfig {
        n_buckets: 2, sample_size: 8, hidden_dim: 4, epochs: 1, batch_size: 4, routing_batch_size: 4,
        kmeans_iterations: 2, nprobe: 1, seed: 7, reuse_router: None,
    });
    let mut builder = SegmentBuilder::new(staging.path(), &config, &HnswGlobalConfig::default(), FeatureFlags::default()).unwrap();
    builder.update(&[&src], &AtomicBool::new(false)).unwrap();
    let learned = builder.build_for_test(root.path());
    let filter_of = |ids: &[u64]| {
        Filter::new_must(Condition::HasId(HasIdCondition::from(
            ids.iter().map(|&i| PointIdType::from(i)).collect::<ahash::AHashSet<_>>(),
        )))
    };
    let query = QueryVector::Nearest(VectorInternal::Dense(vec![1.0, 0.0]));
    let context = VectorQueryContext::default();
    let ids_of = |segment: &Segment, f: &SegmentFiltered| -> HashSet<u64> {
        let tracker = segment.id_tracker.borrow();
        f.hits.iter().map(|h| num(tracker.external_id(h.idx).unwrap())).collect()
    };
    // Probe volume at nprobe 1 is 8 * 1 / 2 = 4: two matches take the exact plan.
    let small = static_filtered_segment(&learned, &query, &filter_of(&[3, 6]), 1, &context, true);
    assert!(small.exact_plan);
    assert_eq!(small.exact_scored, 2);
    assert_eq!(small.routed_scored, 0);
    assert_eq!(ids_of(&learned, &small), HashSet::from([3, 6]));
    // Six matches exceed it: routed, widened until min(30, live) is reached, hence exact.
    let wide: Vec<u64> = vec![1, 2, 3, 4, 6, 8];
    let big = static_filtered_segment(&learned, &query, &filter_of(&wide), 1, &context, true);
    assert!(!big.exact_plan);
    assert_eq!(ids_of(&learned, &big), wide.iter().copied().collect());
    assert!(big.routed_scored >= wide.len() && big.routed_scored == big.surviving);
    // Counters off (timed replay): same result.
    let timed = static_filtered_segment(&learned, &query, &filter_of(&wide), 1, &context, false);
    assert_eq!(ids_of(&learned, &timed), wide.iter().copied().collect());
    // A Plain segment scores exactly its live matches.
    let plain = static_filtered_segment(&src, &query, &filter_of(&[2, 5, 7]), 1, &context, true);
    assert_eq!(plain.plain_scored, 3);
    assert_eq!(ids_of(&src, &plain), HashSet::from([2, 5, 7]));
}

/// A10.1 filtered gold is padded to 30 with id 0: k_eff counts the real neighbours, padding never
/// matches a returned id, and a tie set only needs k_eff ids.
#[test]
fn filtered_gold_padding_sets_k_eff() {
    let dir = tempfile::tempdir().unwrap();
    let gold: Vec<u64> = (1..=12).chain(std::iter::repeat_n(0, 18)).collect();
    let write = |name: &str, v: &[u64]| {
        let p = dir.path().join(name);
        fs_err::write(&p, v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        p
    };
    let tie: Vec<u64> = (1..=12).collect();
    let (t, o) = (write("f.tie.u64", &tie), write("f.tie_off.u64", &[0, 12]));
    let set = QuerySet { label: "f".into(), queries: vec![vec![0.0; 768]], gold: vec![gold], ties: None, filter: None }
        .with_ties(&t, &o);
    assert_eq!(set.k_eff(0), 12);
    let returned: Vec<u64> = (1..=12).chain(100..118).collect();
    assert_eq!(set.recall30_g1(0, &returned), Some(12));
}
