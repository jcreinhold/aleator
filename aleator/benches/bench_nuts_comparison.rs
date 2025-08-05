//! Comparative benchmarks for tape-based vs invisible autodiff in NUTS.
//!
//! This benchmark suite directly compares the performance of two autodiff
//! implementations for NUTS sampling:
//!
//! 1. **Tape-based**: Current production system with Variable types
//! 2. **Invisible**: JIT-compiled system with pure f64 values
//!
//! The benchmarks measure real-world NUTS performance including:
//! - Gradient evaluation speed
//! - Full NUTS trajectory building
//! - Scaling with parameter dimensions
//! - Performance on challenging distributions

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use aleator::autodiff::invisible::GradientContext;
use aleator::autodiff::invisible_nuts_adapter::InvisibleAutodiffAdapter;
use aleator::autodiff::{AutodiffResult, Variable};
use aleator::metropolis_hastings::linalg::{CovarianceMatrix, ParameterVector};
use aleator::nuts::{
    AutodiffModelAdapter, HamiltonianState, LeapfrogIntegrator, LogProbabilityModel, build_nuts_trajectory,
};
use aleator_core::{
    Context, ContextError, Program,
    distributions::{beta, gamma, normal},
};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use std::time::Duration;

// ============================================================================
// Tape-Based Models (Variable types)
// ============================================================================

/// Simple normal model for tape-based autodiff.
fn tape_normal_model(vars: &[Variable]) -> AutodiffResult<Variable> {
    let mu = vars[0].clone();
    let sigma = vars[1].clone();

    // Prior: mu ~ N(0, 1)
    let mu_prior = Variable::constant(-0.5) * mu.clone().square()?;

    // Prior: sigma ~ HalfNormal(1) approximation
    // Using log-normal approximation for simplicity in benchmarks
    let sigma_prior = Variable::constant(-0.5) * sigma.clone().square()?;

    // Likelihood: x ~ N(mu, sigma) with observed x = 1.0
    let x_obs = Variable::constant(1.0);
    let diff = (x_obs - mu)?;
    let likelihood = Variable::constant(-0.5) * (diff.square()? / sigma.square()?)?;

    (mu_prior? + sigma_prior?)? + likelihood?
}

/// Multivariate normal for scaling tests.
fn tape_multivariate_normal(vars: &[Variable]) -> AutodiffResult<Variable> {
    let mut log_prob = Variable::constant(0.0);

    // Independent normal priors
    for var in vars {
        let term = Variable::constant(-0.5) * var.clone().square()?;
        log_prob = (log_prob + term?)?;
    }

    Ok(log_prob)
}

/// Hierarchical model for tape-based autodiff.
fn tape_hierarchical_model(vars: &[Variable]) -> AutodiffResult<Variable> {
    // Global parameters
    let mu_global = vars[0].clone();
    let sigma_global = vars[1].clone();

    // Global priors
    let mu_prior = Variable::constant(-0.5) * mu_global.clone().square()?;
    // Simple prior for sigma to avoid log() method issue
    let sigma_prior = Variable::constant(-0.5) * sigma_global.clone().square()?;

    let mut log_prob = (mu_prior? + sigma_prior?)?;

    // Local parameters (rest of vars)
    for local_var in vars.iter().skip(2) {
        // Local ~ N(mu_global, sigma_global)
        let diff = (local_var.clone() - mu_global.clone())?;
        let local_term = Variable::constant(-0.5) * (diff.square()? / sigma_global.clone().square()?)?;
        log_prob = (log_prob + local_term?)?;
    }

    Ok(log_prob)
}

// ============================================================================
// Invisible Autodiff Models (Program trait)
// ============================================================================

#[derive(Clone)]
struct InvisibleNormalModel;

impl Program<GradientContext> for InvisibleNormalModel {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        let mu = ctx.sample("mu", &normal(0.0, 1.0))?;
        let sigma = ctx.sample("sigma", &gamma(2.0, 2.0))?;

        // Observe data
        ctx.observe("x", &normal(mu, sigma), 1.0)?;

        Ok(mu)
    }
}

#[derive(Clone)]
struct InvisibleMultivariateNormal {
    dimension: usize,
}

impl Program<GradientContext> for InvisibleMultivariateNormal {
    type Output = Vec<f64>;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        let mut params = Vec::with_capacity(self.dimension);

        for i in 0..self.dimension {
            let param = ctx.sample(format!("param_{i}"), &normal(0.0, 1.0))?;
            params.push(param);
        }

        Ok(params)
    }
}

#[derive(Clone)]
struct InvisibleHierarchicalModel {
    num_groups: usize,
}

impl Program<GradientContext> for InvisibleHierarchicalModel {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        // Global parameters
        let mu_global = ctx.sample("mu_global", &normal(0.0, 1.0))?;
        let sigma_global = ctx.sample("sigma_global", &gamma(2.0, 2.0))?;

        // Local parameters
        let mut sum = 0.0;
        for i in 0..self.num_groups {
            let local = ctx.sample(format!("local_{i}"), &normal(mu_global, sigma_global))?;
            sum += local;
        }

        Ok(sum / self.num_groups as f64)
    }
}

#[derive(Clone)]
struct InvisibleConstrainedModel;

impl Program<GradientContext> for InvisibleConstrainedModel {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        // Test transforms: Beta needs sigmoid, Gamma needs exp
        let beta_param = ctx.sample("beta", &beta(2.0, 5.0))?;
        let gamma_param = ctx.sample("gamma", &gamma(3.0, 2.0))?;

        // Use in likelihood
        ctx.observe("obs", &normal(beta_param, gamma_param), 0.5)?;

        Ok(beta_param + gamma_param)
    }
}

// ============================================================================
// Gradient Evaluation Benchmarks
// ============================================================================

/// Benchmark raw gradient computation performance.
fn bench_gradient_evaluation(c: &mut Criterion) {
    let mut group = c.benchmark_group("autodiff_gradient");
    group.measurement_time(Duration::from_secs(10));

    // Test point for 2D models
    let test_point_2d = ParameterVector::from_slice(&[0.5, 1.0]);

    // Tape-based adapter
    let tape_adapter = AutodiffModelAdapter::new(tape_normal_model, 2);

    // Invisible adapter
    let invisible_adapter = InvisibleAutodiffAdapter::new(InvisibleNormalModel, 2);

    group.bench_function("tape_based", |b| {
        b.iter(|| black_box(tape_adapter.log_prob_and_gradient(&test_point_2d).unwrap()));
    });

    group.bench_function("invisible", |b| {
        b.iter(|| black_box(invisible_adapter.log_prob_and_gradient(&test_point_2d).unwrap()));
    });

    // Test compilation overhead by creating fresh adapter each time
    group.bench_function("invisible_with_compilation", |b| {
        b.iter(|| {
            let fresh_adapter = InvisibleAutodiffAdapter::new(InvisibleNormalModel, 2);
            black_box(fresh_adapter.log_prob_and_gradient(&test_point_2d).unwrap())
        });
    });

    group.finish();
}

/// Benchmark gradient evaluation scaling with dimensions.
fn bench_gradient_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("autodiff_scaling");
    group.measurement_time(Duration::from_secs(15));

    for dim in &[2, 5, 10, 20, 50] {
        let test_point = ParameterVector::from_slice(&vec![0.5; *dim]);

        // Tape-based
        let tape_adapter = AutodiffModelAdapter::new(tape_multivariate_normal, *dim);

        group.bench_with_input(BenchmarkId::new("tape_based", dim), dim, |b, _| {
            b.iter(|| black_box(tape_adapter.log_prob_and_gradient(&test_point).unwrap()));
        });

        // Invisible
        let invisible_model = InvisibleMultivariateNormal { dimension: *dim };
        let invisible_adapter = InvisibleAutodiffAdapter::new(invisible_model, *dim);

        group.bench_with_input(BenchmarkId::new("invisible", dim), dim, |b, _| {
            b.iter(|| black_box(invisible_adapter.log_prob_and_gradient(&test_point).unwrap()));
        });
    }

    group.finish();
}

// ============================================================================
// NUTS Trajectory Building Benchmarks
// ============================================================================

/// Benchmark full NUTS trajectory building with both autodiff systems.
fn bench_nuts_trajectory(c: &mut Criterion) {
    let mut group = c.benchmark_group("nuts_trajectory");
    group.measurement_time(Duration::from_secs(20));
    group.sample_size(50);

    let mass_matrix = CovarianceMatrix::identity(2);
    let integrator = LeapfrogIntegrator::new(0.1, mass_matrix.clone()).unwrap();

    let position = ParameterVector::from_slice(&[0.0, 1.0]);
    let momentum = ParameterVector::from_slice(&[0.5, 0.5]);

    // Tape-based trajectory
    let tape_adapter = AutodiffModelAdapter::new(tape_normal_model, 2);
    let tape_state =
        HamiltonianState::with_momentum(position.clone(), momentum.clone(), &tape_adapter, &mass_matrix).unwrap();

    group.bench_function("tape_based", |b| {
        b.iter(|| {
            let mut rng = fastrand::Rng::new();
            black_box(
                build_nuts_trajectory(&tape_state, &integrator, &tape_adapter, 5, 1000.0, false, &mut rng).unwrap(),
            )
        });
    });

    // Invisible trajectory
    let invisible_adapter = InvisibleAutodiffAdapter::new(InvisibleNormalModel, 2);
    let invisible_state =
        HamiltonianState::with_momentum(position, momentum, &invisible_adapter, &mass_matrix).unwrap();

    group.bench_function("invisible", |b| {
        b.iter(|| {
            let mut rng = fastrand::Rng::new();
            black_box(
                build_nuts_trajectory(
                    &invisible_state,
                    &integrator,
                    &invisible_adapter,
                    5,
                    1000.0,
                    false,
                    &mut rng,
                )
                .unwrap(),
            )
        });
    });

    group.finish();
}

/// Benchmark hierarchical models which stress autodiff systems.
fn bench_hierarchical_models(c: &mut Criterion) {
    let mut group = c.benchmark_group("hierarchical_models");
    group.measurement_time(Duration::from_secs(25));
    group.sample_size(25);

    let num_groups = 8;
    let total_params = 2 + num_groups; // mu, sigma, plus local parameters

    let mass_matrix = CovarianceMatrix::identity(total_params);
    let integrator = LeapfrogIntegrator::new(0.05, mass_matrix.clone()).unwrap();

    let position = ParameterVector::from_slice(&vec![0.0; total_params]);
    let momentum = ParameterVector::from_slice(&vec![0.1; total_params]);

    // Tape-based hierarchical
    let tape_adapter = AutodiffModelAdapter::new(tape_hierarchical_model, total_params);
    let tape_state =
        HamiltonianState::with_momentum(position.clone(), momentum.clone(), &tape_adapter, &mass_matrix).unwrap();

    group.bench_function("tape_based", |b| {
        b.iter(|| {
            let mut rng = fastrand::Rng::new();
            black_box(
                build_nuts_trajectory(&tape_state, &integrator, &tape_adapter, 4, 1000.0, false, &mut rng).unwrap(),
            )
        });
    });

    // Invisible hierarchical
    let invisible_model = InvisibleHierarchicalModel { num_groups };
    let invisible_adapter = InvisibleAutodiffAdapter::new(invisible_model, total_params);
    let invisible_state =
        HamiltonianState::with_momentum(position, momentum, &invisible_adapter, &mass_matrix).unwrap();

    group.bench_function("invisible", |b| {
        b.iter(|| {
            let mut rng = fastrand::Rng::new();
            black_box(
                build_nuts_trajectory(
                    &invisible_state,
                    &integrator,
                    &invisible_adapter,
                    4,
                    1000.0,
                    false,
                    &mut rng,
                )
                .unwrap(),
            )
        });
    });

    group.finish();
}

// ============================================================================
// Transform-Heavy Models (Beta, Gamma distributions)
// ============================================================================

/// Benchmark models with constrained parameters requiring transforms.
fn bench_constrained_models(c: &mut Criterion) {
    let mut group = c.benchmark_group("constrained_models");
    group.measurement_time(Duration::from_secs(15));

    // 2 parameters: beta and gamma
    let test_point = ParameterVector::from_slice(&[0.0, 0.0]); // Unconstrained space

    // Invisible model with transforms
    let invisible_adapter = InvisibleAutodiffAdapter::new(InvisibleConstrainedModel, 2);

    group.bench_function("invisible_transforms", |b| {
        b.iter(|| {
            black_box(
                invisible_adapter
                    .log_prob_and_gradient(&test_point)
                    .unwrap_or_else(|_| (0.0, vec![0.0; 2])),
            )
        });
    });

    // Run full NUTS trajectory with transforms
    let mass_matrix = CovarianceMatrix::identity(2);
    let integrator = LeapfrogIntegrator::new(0.05, mass_matrix.clone()).unwrap();

    let position = ParameterVector::from_slice(&[0.0, 0.0]);
    let momentum = ParameterVector::from_slice(&[0.1, 0.1]);

    let state = HamiltonianState::with_momentum(position, momentum, &invisible_adapter, &mass_matrix).unwrap();

    group.bench_function("nuts_with_transforms", |b| {
        b.iter(|| {
            let mut rng = fastrand::Rng::new();
            black_box(
                build_nuts_trajectory(&state, &integrator, &invisible_adapter, 5, 1000.0, false, &mut rng).unwrap(),
            )
        });
    });

    group.finish();
}

// ============================================================================
// Memory and Allocation Benchmarks
// ============================================================================

/// Benchmark memory usage patterns of both systems.
fn bench_memory_patterns(c: &mut Criterion) {
    let mut group = c.benchmark_group("memory_patterns");
    group.measurement_time(Duration::from_secs(10));

    // Rapid repeated evaluations to test memory pooling
    let test_point = ParameterVector::from_slice(&[0.5, 1.0]);

    // Tape-based with memory pool
    let tape_adapter = AutodiffModelAdapter::new(tape_normal_model, 2);

    group.bench_function("tape_rapid_reuse", |b| {
        b.iter(|| {
            for _ in 0..100 {
                black_box(tape_adapter.log_prob_and_gradient(&test_point).unwrap());
            }
        });
    });

    // Invisible with compiled code
    let invisible_adapter = InvisibleAutodiffAdapter::new(InvisibleNormalModel, 2);

    // Warm up to trigger compilation
    let _ = invisible_adapter.log_prob_and_gradient(&test_point);

    group.bench_function("invisible_rapid_reuse", |b| {
        b.iter(|| {
            for _ in 0..100 {
                black_box(invisible_adapter.log_prob_and_gradient(&test_point).unwrap());
            }
        });
    });

    group.finish();
}

// ============================================================================
// Benchmark Group Registration
// ============================================================================

criterion_group!(
    autodiff_comparison,
    bench_gradient_evaluation,
    bench_gradient_scaling,
    bench_nuts_trajectory,
    bench_hierarchical_models,
    bench_constrained_models,
    bench_memory_patterns
);

criterion_main!(autodiff_comparison);
