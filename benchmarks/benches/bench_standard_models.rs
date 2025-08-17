//! Comprehensive benchmarks for standard statistical models.
//!
//! These models are commonly used in the PPL literature:
//! - Eight Schools (hierarchical model with funnel geometry)
//! - Logistic Regression (discrete outcomes, high dimensions)
//! - Linear Regression (continuous outcomes, varying dimensions)

#![allow(clippy::arithmetic_side_effects)] // Benchmark timing arithmetic

use aleator_benchmarks::native_benchmarks::{
    BenchmarkConfig, BenchmarkRunner,
    standard::{EightSchoolsModel, LinearRegressionModel, LogisticRegressionModel},
};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use std::time::Duration;

/// Benchmark standard models with default settings.
fn bench_standard_models(c: &mut Criterion) {
    let mut group = c.benchmark_group("standard_models");
    group.measurement_time(Duration::from_secs(45));
    group.sample_size(5);

    let config = BenchmarkConfig {
        chains: 4,
        warmup: 1000,
        samples: 1000,
        seed: Some(42),
        smart_init: true,
        target_accept: 0.8,
        mh_step_size: None,
    };

    let runner = BenchmarkRunner::new(config);

    // Eight Schools hierarchical model
    {
        let model = EightSchoolsModel::new();

        group.bench_function("eight_schools_nuts", |b| {
            b.iter(|| runner.run_nuts(&model).expect("NUTS failed"));
        });

        group.bench_function("eight_schools_mh", |b| {
            b.iter(|| runner.run_mh(&model).expect("MH failed"));
        });
    }

    // Logistic regression with 5 features
    {
        let model = LogisticRegressionModel::new(5);

        group.bench_function("logistic_5_nuts", |b| {
            b.iter(|| runner.run_nuts(&model).expect("NUTS failed"));
        });

        group.bench_function("logistic_5_mh", |b| {
            b.iter(|| runner.run_mh(&model).expect("MH failed"));
        });
    }

    // Linear regression with 4 features
    {
        let model = LinearRegressionModel::new(4);

        group.bench_function("linear_4_nuts", |b| {
            b.iter(|| runner.run_nuts(&model).expect("NUTS failed"));
        });

        group.bench_function("linear_4_mh", |b| {
            b.iter(|| runner.run_mh(&model).expect("MH failed"));
        });
    }

    group.finish();
}

/// Benchmark Eight Schools specifically (challenging funnel geometry).
fn bench_eight_schools_detailed(c: &mut Criterion) {
    let mut group = c.benchmark_group("eight_schools_detailed");
    group.measurement_time(Duration::from_secs(60));
    group.sample_size(5);

    let model = EightSchoolsModel::new();

    // Test different warmup lengths for adaptation
    for warmup in [500, 1000, 2000, 4000] {
        let config = BenchmarkConfig {
            chains: 4,
            warmup,
            samples: 1000,
            seed: Some(42),
            smart_init: true,
            target_accept: 0.8,
            mh_step_size: None,
        };

        let runner = BenchmarkRunner::new(config);

        group.bench_with_input(BenchmarkId::new("nuts_warmup", warmup), &warmup, |b, _| {
            b.iter(|| {
                let result = runner.run_nuts(&model).expect("NUTS failed");
                let max_rhat = result.diagnostics.max_rhat();
                let mean_ess = result.diagnostics.mean_ess();
                black_box((result, max_rhat, mean_ess))
            });
        });
    }

    // Test different target acceptance rates
    for target_accept in [0.6, 0.7, 0.8, 0.9, 0.95] {
        let config = BenchmarkConfig {
            chains: 4,
            warmup: 1000,
            samples: 1000,
            seed: Some(42),
            smart_init: true,
            target_accept,
            mh_step_size: None,
        };

        let runner = BenchmarkRunner::new(config);

        group.bench_with_input(
            BenchmarkId::new("nuts_target_accept", format!("{:.2}", target_accept)),
            &target_accept,
            |b, _| {
                b.iter(|| {
                    let result = runner.run_nuts(&model).expect("NUTS failed");
                    let actual_accept = result.diagnostics.acceptance_rate;
                    black_box((result, actual_accept))
                });
            },
        );
    }

    group.finish();
}

/// Benchmark regression model scaling.
fn bench_regression_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("regression_scaling");
    group.measurement_time(Duration::from_secs(30));
    group.sample_size(5);

    let config = BenchmarkConfig {
        chains: 2,
        warmup: 500,
        samples: 500,
        seed: Some(42),
        smart_init: true,
        target_accept: 0.8,
        mh_step_size: None,
    };

    let runner = BenchmarkRunner::new(config);

    // Linear regression scaling with dimensions
    for n_features in [2, 5, 10, 20, 50] {
        let model = LinearRegressionModel::new(n_features);

        group.bench_with_input(BenchmarkId::new("linear_nuts", n_features), &n_features, |b, _| {
            b.iter(|| runner.run_nuts(&model).expect("NUTS failed"));
        });

        group.bench_with_input(BenchmarkId::new("linear_mh", n_features), &n_features, |b, _| {
            b.iter(|| runner.run_mh(&model).expect("MH failed"));
        });
    }

    // Logistic regression scaling with dimensions
    for n_features in [2, 5, 10, 20] {
        let model = LogisticRegressionModel::new(n_features);

        group.bench_with_input(BenchmarkId::new("logistic_nuts", n_features), &n_features, |b, _| {
            b.iter(|| runner.run_nuts(&model).expect("NUTS failed"));
        });

        group.bench_with_input(BenchmarkId::new("logistic_mh", n_features), &n_features, |b, _| {
            b.iter(|| runner.run_mh(&model).expect("MH failed"));
        });
    }

    group.finish();
}

/// Benchmark chain parallelization efficiency.
fn bench_chain_parallelization(c: &mut Criterion) {
    let mut group = c.benchmark_group("chain_parallelization");
    group.measurement_time(Duration::from_secs(30));
    group.sample_size(5);

    let model = LinearRegressionModel::new(10);

    // Test scaling with number of chains
    for n_chains in [1, 2, 4, 8] {
        let config = BenchmarkConfig {
            chains: n_chains,
            warmup: 500,
            samples: 500,
            seed: Some(42),
            smart_init: true,
            target_accept: 0.8,
            mh_step_size: None,
        };

        let runner = BenchmarkRunner::new(config);

        group.bench_with_input(BenchmarkId::new("nuts_chains", n_chains), &n_chains, |b, _| {
            b.iter(|| {
                let result = runner.run_nuts(&model).expect("NUTS failed");
                let total_samples = n_chains * 500;
                let samples_per_sec = total_samples as f64 / result.elapsed_seconds;
                black_box((result, samples_per_sec))
            });
        });

        group.bench_with_input(BenchmarkId::new("mh_chains", n_chains), &n_chains, |b, _| {
            b.iter(|| {
                let result = runner.run_mh(&model).expect("MH failed");
                let total_samples = n_chains * 500;
                let samples_per_sec = total_samples as f64 / result.elapsed_seconds;
                black_box((result, samples_per_sec))
            });
        });
    }

    group.finish();
}

/// Benchmark memory usage patterns.
fn bench_memory_patterns(c: &mut Criterion) {
    let mut group = c.benchmark_group("memory_patterns");
    group.measurement_time(Duration::from_secs(20));
    group.sample_size(5);

    // Test memory scaling with long chains
    for samples in [100, 500, 1000, 5000] {
        let config = BenchmarkConfig {
            chains: 2,
            warmup: 200,
            samples,
            seed: Some(42),
            smart_init: true,
            target_accept: 0.8,
            mh_step_size: None,
        };

        let runner = BenchmarkRunner::new(config);
        let model = LogisticRegressionModel::new(10);

        group.bench_with_input(BenchmarkId::new("nuts_memory", samples), &samples, |b, _| {
            b.iter(|| {
                let result = runner.run_nuts(&model).expect("NUTS failed");
                black_box((result.peak_memory_mb, result))
            });
        });

        group.bench_with_input(BenchmarkId::new("mh_memory", samples), &samples, |b, _| {
            b.iter(|| {
                let result = runner.run_mh(&model).expect("MH failed");
                black_box((result.peak_memory_mb, result))
            });
        });
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_standard_models,
    bench_eight_schools_detailed,
    bench_regression_scaling,
    bench_chain_parallelization,
    bench_memory_patterns
);
criterion_main!(benches);
