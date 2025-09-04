//! Forward sampling benchmarks using the mathematical framework.
//!
//! This benchmark suite tests forward sampling performance using the
//! label-based mathematical framework with R, I, P, G mappings.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use aleator_distributions::{Bernoulli, Beta, Gamma, Normal};
use aleator_forward::{ForwardConfig, forward};
use aleator_model::{Context, ContextError, Program};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use std::time::Duration;

// ============================================================================
// Forward Sampling Models using Mathematical Framework
// ============================================================================

/// Simple prior sampling model - demonstrates basic label-based sampling.
struct PriorSamplingModel;

impl Program for PriorSamplingModel {
    type Output = f64;

    fn run<C: Context<Float = f64>>(&self, ctx: &mut C) -> Result<f64, ContextError> {
        let theta = ctx.sample_named("theta", &Beta::new(2.0, 3.0))?;
        let mu = ctx.sample_named("mu", &Normal::new(theta, 1.0))?;
        let sigma = ctx.sample_named("sigma", &Gamma::new(2.0, 1.0))?;

        // No observations - just sample from prior
        Ok(sigma.mul_add(theta, mu))
    }
}

/// Multi-parameter prior sampling with hierarchical structure.
struct HierarchicalPriorModel;

impl Program for HierarchicalPriorModel {
    type Output = f64;

    fn run<C: Context<Float = f64>>(&self, ctx: &mut C) -> Result<f64, ContextError> {
        // Global hyperparameters
        let mu_global = ctx.sample_named("mu_global", &Normal::new(0.0, 5.0))?;
        let tau_global = ctx.sample_named("tau_global", &Gamma::new(2.0, 1.0))?;

        let mut group_means = Vec::new();

        // Group-level parameters (8 groups)
        for g in 0..8 {
            let group_name = Box::leak(format!("mu_g_{}", g).into_boxed_str());
            let mu_g = ctx.sample_named(group_name, &Normal::new(mu_global, tau_global))?;
            group_means.push(mu_g);

            // Individual-level parameters (5 per group)
            for i in 0..5 {
                let ind_name = Box::leak(format!("ind_{}_{}", g, i).into_boxed_str());
                ctx.sample_named(ind_name, &Normal::new(mu_g, 1.0))?;
            }
        }

        Ok(group_means.iter().sum::<f64>() / group_means.len() as f64)
    }
}

/// Mixed-type sampling model - tests strongly-typed operations.
struct MixedTypeModel;

impl Program for MixedTypeModel {
    type Output = f64;

    fn run<C: Context<Float = f64>>(&self, ctx: &mut C) -> Result<f64, ContextError> {
        // Boolean parameter
        let use_adjustment = ctx.sample_named("use_adjustment", &Bernoulli::new(0.7))?;

        // Continuous parameter
        let base_value = ctx.sample_named("base_value", &Normal::new(0.0, 1.0))?;

        // Apply adjustment based on boolean
        let adjustment = if use_adjustment > 0.5 {
            ctx.sample_named("adjustment", &Normal::new(0.5, 0.1))?
        } else {
            0.0
        };

        Ok(base_value + adjustment)
    }
}

// ============================================================================
// Benchmark Functions
// ============================================================================

/// Benchmark pure prior sampling performance using mathematical framework.
fn bench_prior_sampling(c: &mut Criterion) {
    let mut group = c.benchmark_group("mathematical_prior_sampling");
    group.measurement_time(Duration::from_secs(10));
    group.sample_size(30);

    // Simple prior sampling
    group.bench_function("simple_prior", |b| {
        b.iter(|| {
            let result = forward(
                PriorSamplingModel,
                ForwardConfig {
                    num_samples: black_box(1000),
                    seed: Some(42),
                },
            )
            .unwrap();

            black_box(result.samples.len())
        });
    });

    // Hierarchical prior sampling
    group.bench_function("hierarchical_prior", |b| {
        b.iter(|| {
            let result = forward(
                HierarchicalPriorModel,
                ForwardConfig {
                    num_samples: black_box(200),
                    seed: Some(42),
                },
            )
            .unwrap();

            black_box(result.samples.len())
        });
    });

    group.finish();
}

/// Benchmark mixed-type sampling with strongly-typed operations.
fn bench_mixed_type_sampling(c: &mut Criterion) {
    let mut group = c.benchmark_group("mathematical_mixed_type");
    group.measurement_time(Duration::from_secs(10));
    group.sample_size(30);

    group.bench_function("mixed_types", |b| {
        b.iter(|| {
            let result = forward(
                MixedTypeModel,
                ForwardConfig {
                    num_samples: black_box(1000),
                    seed: Some(42),
                },
            )
            .unwrap();

            black_box(result.samples.len())
        });
    });

    group.finish();
}

/// Benchmark sampling throughput with mathematical framework.
fn bench_sampling_throughput(c: &mut Criterion) {
    let mut group = c.benchmark_group("mathematical_throughput");
    group.measurement_time(Duration::from_secs(15));
    group.sample_size(20);

    let sample_counts = [1000, 5000, 10000];

    for &n_samples in &sample_counts {
        group.throughput(criterion::Throughput::Elements(n_samples as u64));

        group.bench_with_input(
            BenchmarkId::new("simple_model_throughput", n_samples),
            &n_samples,
            |b, &n| {
                b.iter(|| {
                    let result = forward(
                        PriorSamplingModel,
                        ForwardConfig {
                            num_samples: n,
                            seed: Some(42),
                        },
                    )
                    .unwrap();

                    let mean = result.samples.iter().sum::<f64>() / n as f64;
                    black_box(mean)
                });
            },
        );
    }

    group.finish();
}

/// Benchmark different model complexities.
fn bench_model_complexity(c: &mut Criterion) {
    let mut group = c.benchmark_group("model_complexity");
    group.measurement_time(Duration::from_secs(10));

    // Simple constant model
    struct ConstantModel;
    impl Program for ConstantModel {
        type Output = f64;
        fn run<C: Context<Float = f64>>(&self, _ctx: &mut C) -> Result<f64, ContextError> {
            Ok(42.0)
        }
    }

    // Single sample model
    struct SingleSampleModel;
    impl Program for SingleSampleModel {
        type Output = f64;
        fn run<C: Context<Float = f64>>(&self, ctx: &mut C) -> Result<f64, ContextError> {
            ctx.sample_named("x", &Normal::new(0.0, 1.0))
        }
    }

    // Ten samples model
    struct TenSamplesModel;
    impl Program for TenSamplesModel {
        type Output = f64;
        fn run<C: Context<Float = f64>>(&self, ctx: &mut C) -> Result<f64, ContextError> {
            let mut sum = 0.0;
            for i in 0..10 {
                let name = Box::leak(format!("x_{}", i).into_boxed_str());
                sum += ctx.sample_named(name, &Normal::new(0.0, 1.0))?;
            }
            Ok(sum / 10.0)
        }
    }

    group.bench_function("constant", |b| {
        b.iter(|| {
            forward(
                ConstantModel,
                ForwardConfig {
                    num_samples: 10000,
                    seed: Some(42),
                },
            )
            .unwrap()
        });
    });

    group.bench_function("single_sample", |b| {
        b.iter(|| {
            forward(
                SingleSampleModel,
                ForwardConfig {
                    num_samples: 10000,
                    seed: Some(42),
                },
            )
            .unwrap()
        });
    });

    group.bench_function("ten_samples", |b| {
        b.iter(|| {
            forward(
                TenSamplesModel,
                ForwardConfig {
                    num_samples: 1000,
                    seed: Some(42),
                },
            )
            .unwrap()
        });
    });

    group.finish();
}

criterion_group!(
    mathematical_forward_benches,
    bench_prior_sampling,
    bench_mixed_type_sampling,
    bench_sampling_throughput,
    bench_model_complexity
);

criterion_main!(mathematical_forward_benches);
