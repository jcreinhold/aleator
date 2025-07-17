//! Benchmarks for HMC leapfrog integrator performance.
//!
//! These benchmarks measure the performance characteristics of the leapfrog integrator
//! across different dimensions, step sizes, integration lengths, and mass matrix types.

#[cfg(feature = "burn-backend")]
use aleator::inference::mcmc::hmc::gradient::{GradientComputer, GradientError};
#[cfg(feature = "burn-backend")]
use aleator::inference::mcmc::hmc::{LeapfrogIntegrator, MassMatrix, PhaseState};
#[cfg(feature = "burn-backend")]
use aleator_core::backend::burn::GradientBackend;
#[cfg(feature = "burn-backend")]
use aleator_core::backend::{BurnBackend, ComputationBackend};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
#[cfg(feature = "burn-backend")]
use std::hint::black_box;

#[cfg(feature = "burn-backend")]
use burn_autodiff::Autodiff;
#[cfg(feature = "burn-backend")]
use burn_ndarray::NdArray;

#[cfg(feature = "burn-backend")]
type TestBackend = BurnBackend<Autodiff<NdArray>>;

/// Simple quadratic potential for benchmarking: U(x) = 0.5 * sum(xi^2)
/// This provides a realistic but computationally simple test case
#[cfg(feature = "burn-backend")]
struct QuadraticPotential<B: GradientBackend> {
    dim: usize,
    _phantom: std::marker::PhantomData<B>,
}

#[cfg(feature = "burn-backend")]
impl<B: GradientBackend> QuadraticPotential<B> {
    const fn new(dim: usize) -> Self {
        Self {
            dim,
            _phantom: std::marker::PhantomData,
        }
    }
}

#[cfg(feature = "burn-backend")]
impl<B: GradientBackend> GradientComputer<B> for QuadraticPotential<B> {
    fn compute_log_prob_and_gradient(
        &self,
        parameters: &[B::Scalar],
    ) -> Result<(B::Scalar, Vec<B::Scalar>), GradientError> {
        if parameters.len() != self.dim {
            return Err(GradientError::DimensionMismatch {
                expected: self.dim,
                actual: parameters.len(),
            });
        }

        // U(x) = 0.5 * sum(xi^2), so log_prob = -U(x) = -0.5 * sum(xi^2)
        let mut sum_squares = B::from_f64(0.0);
        for x_i in parameters {
            sum_squares = B::add(&sum_squares, &B::mul(x_i, x_i));
        }
        let log_prob = B::neg(&B::mul(&B::from_f64(0.5), &sum_squares));

        // Gradient: ∇U(x) = x, so ∇(-U(x)) = -x
        let gradient = parameters.iter().map(|x| B::neg(x)).collect();

        Ok((log_prob, gradient))
    }

    fn parameter_dimension(&self) -> usize {
        self.dim
    }
}

#[cfg(feature = "burn-backend")]
fn create_test_state(dim: usize) -> PhaseState<TestBackend> {
    #[allow(clippy::cast_precision_loss)]
    let position: Vec<_> = (0..dim)
        .map(|i| TestBackend::from_f64((i as f64 + 1.0) * 0.1))
        .collect();
    #[allow(clippy::cast_precision_loss)]
    let momentum: Vec<_> = (0..dim)
        .map(|i| TestBackend::from_f64((i as f64 + 1.0) * 0.05))
        .collect();

    let potential = QuadraticPotential::<TestBackend>::new(dim);
    let (log_prob, gradient) = potential
        .compute_log_prob_and_gradient(&position)
        .expect("Gradient computation should succeed");

    PhaseState::new(position, momentum, log_prob, gradient)
}

#[cfg(feature = "burn-backend")]
fn bench_single_leapfrog_step(c: &mut Criterion) {
    let mut group = c.benchmark_group("single_leapfrog_step");

    // Benchmark single leapfrog steps across different dimensions
    for &dim in &[1, 2, 5, 10, 20, 50] {
        let mass_matrix = MassMatrix::<TestBackend>::identity(dim);
        let integrator = LeapfrogIntegrator::new(mass_matrix, 0.01).unwrap();
        let potential = QuadraticPotential::<TestBackend>::new(dim);
        let state = create_test_state(dim);

        group.bench_with_input(BenchmarkId::new("identity_mass", dim), &dim, |b, _| {
            b.iter(|| integrator.step(black_box(&state), black_box(&potential)).unwrap());
        });
    }

    // Benchmark diagonal mass matrix
    for &dim in &[1, 2, 5, 10, 20] {
        #[allow(clippy::cast_precision_loss, clippy::suboptimal_flops, clippy::cast_lossless)]
        let diagonal_masses: Vec<f64> = (0..dim).map(|i| 0.5 + (i as f64) * 0.1).collect();
        let mass_matrix = MassMatrix::<TestBackend>::diagonal(diagonal_masses).unwrap();
        let integrator = LeapfrogIntegrator::new(mass_matrix, 0.01).unwrap();
        let potential = QuadraticPotential::<TestBackend>::new(dim);
        let state = create_test_state(dim);

        group.bench_with_input(BenchmarkId::new("diagonal_mass", dim), &dim, |b, _| {
            b.iter(|| integrator.step(black_box(&state), black_box(&potential)).unwrap());
        });
    }

    group.finish();
}

#[cfg(feature = "burn-backend")]
fn bench_leapfrog_integration(c: &mut Criterion) {
    let mut group = c.benchmark_group("leapfrog_integration");

    // Benchmark integration over different numbers of steps
    let dim = 5;
    let mass_matrix = MassMatrix::<TestBackend>::identity(dim);
    let integrator = LeapfrogIntegrator::new(mass_matrix, 0.01).unwrap();
    let potential = QuadraticPotential::<TestBackend>::new(dim);
    let state = create_test_state(dim);

    for &num_steps in &[1, 5, 10, 25, 50, 100] {
        group.bench_with_input(BenchmarkId::new("num_steps", num_steps), &num_steps, |b, &steps| {
            b.iter(|| {
                integrator
                    .integrate(black_box(&state), black_box(steps), black_box(&potential))
                    .unwrap()
            });
        });
    }

    group.finish();
}

#[cfg(feature = "burn-backend")]
fn bench_step_size_effects(c: &mut Criterion) {
    let mut group = c.benchmark_group("step_size_effects");

    // Benchmark different step sizes (should have minimal performance impact)
    let dim = 10;
    let mass_matrix = MassMatrix::<TestBackend>::identity(dim);
    let potential = QuadraticPotential::<TestBackend>::new(dim);
    let state = create_test_state(dim);

    for &step_size in &[0.001, 0.01, 0.05, 0.1] {
        let integrator = LeapfrogIntegrator::new(mass_matrix.clone(), step_size).unwrap();

        group.bench_with_input(
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            BenchmarkId::new("step_size", (step_size * 1000.0) as u32),
            &step_size,
            |b, _| {
                b.iter(|| {
                    integrator
                        .integrate(black_box(&state), black_box(10), black_box(&potential))
                        .unwrap()
                });
            },
        );
    }

    group.finish();
}

#[cfg(feature = "burn-backend")]
fn bench_gradient_computation(c: &mut Criterion) {
    let mut group = c.benchmark_group("gradient_computation");

    // Benchmark gradient computation across different dimensions
    for &dim in &[1, 2, 5, 10, 20, 50, 100] {
        let potential = QuadraticPotential::<TestBackend>::new(dim);
        #[allow(clippy::cast_precision_loss)]
        let position: Vec<_> = (0..dim)
            .map(|i| TestBackend::from_f64((i as f64 + 1.0) * 0.1))
            .collect();

        group.bench_with_input(BenchmarkId::new("dimension", dim), &dim, |b, _| {
            b.iter(|| potential.compute_log_prob_and_gradient(black_box(&position)).unwrap());
        });
    }

    group.finish();
}

#[cfg(feature = "burn-backend")]
fn bench_mass_matrix_operations(c: &mut Criterion) {
    let mut group = c.benchmark_group("mass_matrix_operations");

    // Benchmark mass matrix inverse computation
    for &dim in &[1, 2, 5, 10, 20, 50] {
        let identity_mass = MassMatrix::<TestBackend>::identity(dim);
        #[allow(clippy::cast_precision_loss, clippy::suboptimal_flops, clippy::cast_lossless)]
        let diagonal_masses: Vec<f64> = (0..dim).map(|i| 0.5 + (i as f64) * 0.1).collect();
        let diagonal_mass = MassMatrix::<TestBackend>::diagonal(diagonal_masses).unwrap();

        group.bench_with_input(BenchmarkId::new("identity_inverse", dim), &dim, |b, _| {
            b.iter(|| black_box(&identity_mass).inverse_diagonal().unwrap());
        });

        group.bench_with_input(BenchmarkId::new("diagonal_inverse", dim), &dim, |b, _| {
            b.iter(|| black_box(&diagonal_mass).inverse_diagonal().unwrap());
        });
    }

    // Benchmark mass matrix application
    for &dim in &[1, 2, 5, 10, 20, 50] {
        #[allow(clippy::cast_precision_loss, clippy::suboptimal_flops, clippy::cast_lossless)]
        let diagonal_masses: Vec<f64> = (0..dim).map(|i| 0.5 + (i as f64) * 0.1).collect();
        let mass_matrix = MassMatrix::<TestBackend>::diagonal(diagonal_masses).unwrap();
        #[allow(clippy::cast_lossless)]
        let vector: Vec<_> = (0..dim).map(|i| TestBackend::from_f64(i as f64)).collect();

        group.bench_with_input(BenchmarkId::new("apply", dim), &dim, |b, _| {
            b.iter(|| black_box(&mass_matrix).apply(black_box(&vector)).unwrap());
        });

        group.bench_with_input(BenchmarkId::new("apply_inverse", dim), &dim, |b, _| {
            b.iter(|| black_box(&mass_matrix).apply_inverse(black_box(&vector)).unwrap());
        });
    }

    group.finish();
}

#[cfg(feature = "burn-backend")]
fn bench_energy_diagnostics(c: &mut Criterion) {
    let mut group = c.benchmark_group("energy_diagnostics");

    // Benchmark energy diagnostic computation
    for &dim in &[1, 2, 5, 10, 20] {
        let mass_matrix = MassMatrix::<TestBackend>::identity(dim);
        let initial_state = create_test_state(dim);
        let final_state = create_test_state(dim); // Different state for comparison

        group.bench_with_input(BenchmarkId::new("dimension", dim), &dim, |b, _| {
            b.iter(|| {
                aleator::inference::mcmc::hmc::EnergyDiagnostics::new(
                    black_box(&initial_state),
                    black_box(&final_state),
                    black_box(&mass_matrix),
                )
            });
        });
    }

    group.finish();
}

#[cfg(feature = "burn-backend")]
fn bench_comprehensive_hmc_workflow(c: &mut Criterion) {
    let mut group = c.benchmark_group("hmc_workflow");

    // Benchmark complete HMC workflow (realistic usage pattern)
    for &dim in &[1, 2, 5, 10] {
        let mass_matrix = MassMatrix::<TestBackend>::identity(dim);
        let integrator = LeapfrogIntegrator::new(mass_matrix.clone(), 0.01).unwrap();
        let potential = QuadraticPotential::<TestBackend>::new(dim);
        let initial_state = create_test_state(dim);

        group.bench_with_input(BenchmarkId::new("complete_workflow", dim), &dim, |b, _| {
            b.iter(|| {
                // Typical HMC workflow: integrate for several steps and compute diagnostics
                let final_state = integrator
                    .integrate(black_box(&initial_state), black_box(10), black_box(&potential))
                    .unwrap();

                let _diagnostics = aleator::inference::mcmc::hmc::EnergyDiagnostics::new(
                    black_box(&initial_state),
                    black_box(&final_state),
                    black_box(&mass_matrix),
                );

                final_state
            });
        });
    }

    group.finish();
}

#[cfg(feature = "burn-backend")]
criterion_group!(
    hmc_benches,
    bench_single_leapfrog_step,
    bench_leapfrog_integration,
    bench_step_size_effects,
    bench_gradient_computation,
    bench_mass_matrix_operations,
    bench_energy_diagnostics,
    bench_comprehensive_hmc_workflow,
);

#[cfg(not(feature = "burn-backend"))]
fn dummy_benchmark(_c: &mut Criterion) {
    // No-op benchmark when burn-backend feature is not enabled
}

#[cfg(not(feature = "burn-backend"))]
criterion_group!(hmc_benches, dummy_benchmark);

criterion_main!(hmc_benches);
