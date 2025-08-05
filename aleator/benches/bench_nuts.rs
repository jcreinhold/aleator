//! NUTS sampler benchmarks - focused performance measurements.
//!
//! This benchmark suite tests the No-U-Turn Sampler (NUTS) implementation
//! with realistic probabilistic models:
//!
//! 1. **Core Operations**: Tree building, leapfrog integration, autodiff
//! 2. **Model Complexity**: Simple to hierarchical models
//! 3. **Scaling Analysis**: Parameter count and trajectory length scaling
//! 4. **Comparative Performance**: NUTS vs Metropolis-Hastings where applicable

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use aleator::autodiff::Variable;
use aleator::metropolis_hastings::linalg::CovarianceMatrix;
use aleator::nuts::{
    AutodiffModelAdapter, HamiltonianState, LeapfrogIntegrator, LogProbabilityModel, build_nuts_trajectory,
};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use std::time::Duration;

// ============================================================================
// Test Models for NUTS Benchmarking
// ============================================================================

/// Simple quadratic model: log π(x) = -0.5 * x^2
///
/// This represents a standard normal distribution and provides
/// a baseline for NUTS performance with minimal computation.
fn quadratic_model(vars: &[Variable]) -> aleator::autodiff::AutodiffResult<Variable> {
    let x = vars[0].clone();
    Variable::constant(-0.5) * x.square()?
}

/// Multivariate normal model: log π(x) = -0.5 * x^T x
///
/// Tests NUTS scaling with parameter dimensionality.
fn multivariate_normal_model(vars: &[Variable]) -> aleator::autodiff::AutodiffResult<Variable> {
    let mut sum_sq = Variable::constant(0.0);
    for var in vars {
        let sq = var.clone().square()?;
        sum_sq = (sum_sq + sq)?;
    }
    Variable::constant(-0.5) * sum_sq
}

/// Banana-shaped distribution (Rosenbrock): log π(x,y) = -100(y - x^2)^2 - (1-x)^2
///
/// Classic challenging distribution for MCMC samplers due to strong correlation
/// and curved geometry. Tests NUTS adaptation and trajectory efficiency.
fn rosenbrock_model(vars: &[Variable]) -> aleator::autodiff::AutodiffResult<Variable> {
    let x = vars[0].clone();
    let y = vars[1].clone();

    // (y - x^2)^2 term
    let x_sq = x.clone().square()?;
    let diff = (y - x_sq)?;
    let diff_sq = diff.square()?;
    let banana_term = Variable::constant(100.0) * diff_sq;

    // (1 - x)^2 term
    let one_minus_x = (Variable::constant(1.0) - x)?;
    let quadratic_term = one_minus_x.square()?;

    // Combine terms with negative sign for log-probability
    let total = (banana_term? + quadratic_term)?;
    Variable::constant(-1.0) * total
}

/// Funnel distribution: x ~ N(0,3), `y_i` ~ N(0, exp(x/2)) for i=1..9
///
/// Tests NUTS performance with hierarchical structure and varying scales.
/// The "funnel" shape creates challenging geometry for gradient-based samplers.
fn funnel_model(vars: &[Variable]) -> aleator::autodiff::AutodiffResult<Variable> {
    // Hierarchical parameter
    let x = vars[0].clone();

    // Prior on x: N(0, 3^2)
    let x_term = (x.clone().square()? / Variable::constant(18.0))?; // 2 * 3^2

    // Conditional parameters y_i ~ N(0, exp(x))
    let mut y_terms = Variable::constant(0.0);
    for y_i in vars.iter().skip(1) {
        let y_sq = y_i.clone().square()?;
        let neg_x = (Variable::constant(0.0) - x.clone())?;
        let scale_factor = neg_x.exp()?; // exp(-x) for precision
        let scaled_term = (y_sq * scale_factor)?;
        y_terms = (y_terms + scaled_term)?;
    }

    // Total log-probability (negative energy)
    let total = (x_term + y_terms)?;
    Ok(Variable::constant(-0.5) * total)?
}

// ============================================================================
// Core NUTS Component Benchmarks
// ============================================================================

/// Benchmark leapfrog integration performance.
fn bench_leapfrog_integration(c: &mut Criterion) {
    let mut group = c.benchmark_group("nuts_leapfrog");
    group.measurement_time(Duration::from_secs(10));

    let adapter = AutodiffModelAdapter::new(quadratic_model, 1);
    let mass_matrix = CovarianceMatrix::identity(1);
    let integrator = LeapfrogIntegrator::new(0.1, mass_matrix.clone()).unwrap();

    // Create initial state
    let position = aleator::metropolis_hastings::linalg::ParameterVector::from_slice(&[1.0]);
    let momentum = aleator::metropolis_hastings::linalg::ParameterVector::from_slice(&[0.5]);
    let initial_state = HamiltonianState::with_momentum(position, momentum, &adapter, &mass_matrix).unwrap();

    group.bench_function("single_step", |b| {
        b.iter(|| black_box(integrator.step(&initial_state, &adapter).unwrap()));
    });

    for num_steps in &[5, 10, 20, 50] {
        group.bench_with_input(BenchmarkId::new("multi_step", num_steps), num_steps, |b, &steps| {
            b.iter(|| black_box(integrator.integrate(&initial_state, steps, &adapter).unwrap()));
        });
    }

    group.finish();
}

/// Benchmark NUTS tree building performance.
fn bench_nuts_tree_building(c: &mut Criterion) {
    let mut group = c.benchmark_group("nuts_tree");
    group.measurement_time(Duration::from_secs(15));

    let adapter = AutodiffModelAdapter::new(quadratic_model, 1);
    let mass_matrix = CovarianceMatrix::identity(1);
    let integrator = LeapfrogIntegrator::new(0.05, mass_matrix.clone()).unwrap();

    let position = aleator::metropolis_hastings::linalg::ParameterVector::from_slice(&[0.5]);
    let momentum = aleator::metropolis_hastings::linalg::ParameterVector::from_slice(&[0.3]);
    let initial_state = HamiltonianState::with_momentum(position, momentum, &adapter, &mass_matrix).unwrap();

    for max_depth in &[3, 5, 7, 10] {
        group.bench_with_input(
            BenchmarkId::new("trajectory_depth", max_depth),
            max_depth,
            |b, &depth| {
                b.iter(|| {
                    let mut rng = fastrand::Rng::new();
                    black_box(
                        build_nuts_trajectory(&initial_state, &integrator, &adapter, depth, 1000.0, false, &mut rng)
                            .unwrap(),
                    )
                });
            },
        );
    }

    group.finish();
}

/// Benchmark autodiff gradient computation performance.
fn bench_autodiff_gradients(c: &mut Criterion) {
    let mut group = c.benchmark_group("nuts_autodiff");
    group.measurement_time(Duration::from_secs(10));

    // Test different model complexities
    let models: Vec<(
        &str,
        Box<dyn Fn(&[Variable]) -> aleator::autodiff::AutodiffResult<Variable> + Send + Sync>,
    )> = vec![
        ("quadratic", Box::new(quadratic_model)),
        ("rosenbrock", Box::new(rosenbrock_model)),
    ];

    for (name, model) in models {
        let dim = if name == "quadratic" { 1 } else { 2 };
        let adapter = AutodiffModelAdapter::new(model, dim);
        let test_point = vec![0.5; dim];
        let param_vec = aleator::metropolis_hastings::linalg::ParameterVector::from_slice(&test_point);

        group.bench_with_input(BenchmarkId::new("gradient_eval", name), &name, |b, _| {
            b.iter(|| black_box(adapter.log_prob_and_gradient(&param_vec).unwrap()));
        });
    }

    group.finish();
}

// ============================================================================
// Model Complexity Scaling Benchmarks
// ============================================================================

/// Benchmark NUTS performance across different parameter dimensions.
fn bench_nuts_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("nuts_scaling");
    group.measurement_time(Duration::from_secs(20));
    group.sample_size(10); // Fewer samples due to longer runtime

    for dim in &[1, 2, 5, 10, 20] {
        let adapter = AutodiffModelAdapter::new(multivariate_normal_model, *dim);
        let mass_matrix = CovarianceMatrix::identity(*dim);
        let integrator = LeapfrogIntegrator::new(0.1, mass_matrix.clone()).unwrap();

        let position = aleator::metropolis_hastings::linalg::ParameterVector::zeros(*dim);
        let momentum = aleator::metropolis_hastings::linalg::ParameterVector::zeros(*dim);
        let initial_state = HamiltonianState::with_momentum(position, momentum, &adapter, &mass_matrix).unwrap();

        group.bench_with_input(BenchmarkId::new("dimension", dim), dim, |b, _| {
            b.iter(|| {
                let mut rng = fastrand::Rng::new();
                black_box(
                    build_nuts_trajectory(
                        &initial_state,
                        &integrator,
                        &adapter,
                        5, // Fixed moderate depth
                        1000.0,
                        false, // Disable divergence recovery for benchmarks
                        &mut rng,
                    )
                    .unwrap(),
                )
            });
        });
    }

    group.finish();
}

/// Benchmark challenging distributions that test NUTS adaptation.
fn bench_nuts_challenging_models(c: &mut Criterion) {
    let mut group = c.benchmark_group("nuts_challenging");
    group.measurement_time(Duration::from_secs(25));
    group.sample_size(10);

    // Rosenbrock (banana) distribution
    {
        let adapter = AutodiffModelAdapter::new(rosenbrock_model, 2);
        let mass_matrix = CovarianceMatrix::identity(2);
        let integrator = LeapfrogIntegrator::new(0.01, mass_matrix.clone()).unwrap(); // Smaller step size

        let position = aleator::metropolis_hastings::linalg::ParameterVector::from_slice(&[0.0, 0.0]);
        let momentum = aleator::metropolis_hastings::linalg::ParameterVector::from_slice(&[0.1, 0.1]);
        let initial_state = HamiltonianState::with_momentum(position, momentum, &adapter, &mass_matrix).unwrap();

        group.bench_function("rosenbrock", |b| {
            b.iter(|| {
                let mut rng = fastrand::Rng::new();
                black_box(
                    build_nuts_trajectory(&initial_state, &integrator, &adapter, 6, 1000.0, false, &mut rng).unwrap(),
                )
            });
        });
    }

    // Funnel distribution (10-dimensional)
    {
        let adapter = AutodiffModelAdapter::new(funnel_model, 10);
        let mass_matrix = CovarianceMatrix::identity(10);
        let integrator = LeapfrogIntegrator::new(0.05, mass_matrix.clone()).unwrap();

        let position = aleator::metropolis_hastings::linalg::ParameterVector::zeros(10);
        let momentum = aleator::metropolis_hastings::linalg::ParameterVector::zeros(10);
        let initial_state = HamiltonianState::with_momentum(position, momentum, &adapter, &mass_matrix).unwrap();

        group.bench_function("funnel_10d", |b| {
            b.iter(|| {
                let mut rng = fastrand::Rng::new();
                black_box(
                    build_nuts_trajectory(&initial_state, &integrator, &adapter, 5, 1000.0, false, &mut rng).unwrap(),
                )
            });
        });
    }

    group.finish();
}

// ============================================================================
// Benchmark Group Registration
// ============================================================================

criterion_group!(
    nuts_benches,
    bench_leapfrog_integration,
    bench_nuts_tree_building,
    bench_autodiff_gradients,
    bench_nuts_scaling,
    bench_nuts_challenging_models
);

criterion_main!(nuts_benches);
