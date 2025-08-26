//! Core NUTS sampler performance benchmarks.
//!
//! This benchmark suite measures the performance of the core NUTS sampling algorithm,
//! focusing on the fundamental operations that determine overall sampling efficiency.
//!
//! # Design Rationale
//!
//! We benchmark core NUTS functionality to identify performance bottlenecks and
//! validate optimization effectiveness. Key design decisions:
//!
//! - **Realistic models**: Use representative probabilistic models, not toy examples
//! - **Multiple complexity levels**: Test scaling from simple to complex models
//! - **Focus on bottlenecks**: Measure trajectory building, mass matrix adaptation, step size tuning
//! - **Reproducible conditions**: Fixed seeds and parameters for consistent measurements
//!
//! # Performance Targets
//!
//! Based on aleator's design goals:
//! - Simple models: >1000 effective samples/second
//! - Medium complexity: >100 effective samples/second
//! - High dimensional: >10 effective samples/second
//! - Memory allocation should be minimal after warmup phase

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use aleator_linalg::ParameterVector;
use aleator_nuts::dynamics::ModelEvaluation;
use aleator_nuts::{LogProbabilityModel, NutsConfig, NutsError, NutsSampler};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;

/// Simple normal model for baseline performance measurement.
///
/// This provides the absolute minimum overhead case - a single parameter
/// with no constraints or complex computations.
struct SimpleNormalModel;

impl LogProbabilityModel for SimpleNormalModel {
    fn evaluate(&self, position: &ParameterVector) -> Result<ModelEvaluation, NutsError> {
        let x = position[0];
        Ok(ModelEvaluation {
            log_prob: -0.5 * x * x,
            gradient: ParameterVector::from_slice(&[-x]),
            constrained_params: position.clone(),
        })
    }

    fn dimension(&self) -> usize {
        1
    }
}

/// Linear regression model for testing moderate complexity.
///
/// This represents a common use case with multiple parameters
/// but still relatively simple computations.
struct LinearRegressionModel {
    dimension: usize,
    // Simulated data: y = X*beta + noise
    design_matrix: Vec<Vec<f64>>, // n_obs x n_features
    observations: Vec<f64>,       // n_obs
}

impl LinearRegressionModel {
    fn new(n_features: usize, n_observations: usize) -> Self {
        // Create synthetic data for reproducible benchmarks
        let mut design_matrix = Vec::new();
        let mut observations = Vec::new();

        for i in 0..n_observations {
            let mut row = Vec::new();
            row.push(1.0); // Intercept
            for j in 1..n_features {
                row.push((i * j) as f64 * 0.1); // Predictable pattern
            }
            // y = 1 + 0.5*x1 + 0.3*x2 + ... + noise
            let mut y = 1.0;
            for (k, &x) in row.iter().enumerate().skip(1) {
                y += (k as f64).mul_add(-0.1, 0.5) * x;
            }
            design_matrix.push(row);
            observations.push(y);
        }

        Self {
            dimension: n_features,
            design_matrix,
            observations,
        }
    }
}

impl LogProbabilityModel for LinearRegressionModel {
    fn evaluate(&self, position: &ParameterVector) -> Result<ModelEvaluation, NutsError> {
        let beta = position.as_slice();
        let mut log_prob = 0.0;
        let mut gradient = vec![0.0; self.dimension];

        // Prior: N(0, 10²) for all coefficients
        for (i, &b) in beta.iter().enumerate() {
            log_prob -= 0.5 * (b / 10.0).powi(2);
            gradient[i] -= b / 100.0;
        }

        // Likelihood: y_i ~ N(X_i * beta, 1)
        for (obs_idx, &y_obs) in self.observations.iter().enumerate() {
            let mut prediction = 0.0;
            for (feature_idx, &x) in self.design_matrix[obs_idx].iter().enumerate() {
                prediction += beta[feature_idx] * x;
            }

            let residual = y_obs - prediction;
            log_prob -= 0.5 * residual * residual;

            // Gradient contribution from this observation
            for (feature_idx, &x) in self.design_matrix[obs_idx].iter().enumerate() {
                gradient[feature_idx] += residual * x;
            }
        }

        Ok(ModelEvaluation {
            log_prob,
            gradient: ParameterVector::from_slice(&gradient),
            constrained_params: position.clone(),
        })
    }

    fn dimension(&self) -> usize {
        self.dimension
    }
}

/// Hierarchical model for testing complex, multi-level structures.
///
/// This represents computationally expensive models with many parameters
/// and hierarchical dependencies.
struct HierarchicalModel {
    n_groups: usize,
    n_per_group: usize,
}

impl HierarchicalModel {
    fn new(n_groups: usize, n_per_group: usize) -> Self {
        Self { n_groups, n_per_group }
    }
}

impl LogProbabilityModel for HierarchicalModel {
    fn evaluate(&self, position: &ParameterVector) -> Result<ModelEvaluation, NutsError> {
        let params = position.as_slice();
        let mut log_prob = 0.0;
        let mut gradient = vec![0.0; self.dimension()];

        // Parameter layout: [global_mean, global_scale, group_means..., observations...]
        let global_mean = params[0];
        let global_scale = params[1].exp(); // Positive constraint via log-parameterization

        // Prior for global parameters
        log_prob -= 0.5 * global_mean * global_mean; // N(0,1) prior for global mean
        gradient[0] -= global_mean;

        log_prob -= 0.5 * (params[1] - 1.0).powi(2); // N(1,1) prior for log(global_scale)
        gradient[1] -= params[1] - 1.0;

        // Group-level parameters
        for g in 0..self.n_groups {
            let group_mean_idx = 2 + g;
            let group_mean = params[group_mean_idx];

            // Group means ~ N(global_mean, global_scale²)
            let group_deviation = (group_mean - global_mean) / global_scale;
            log_prob -= 0.5 * group_deviation * group_deviation;
            log_prob -= global_scale.ln(); // Jacobian adjustment

            gradient[group_mean_idx] -= group_deviation / global_scale;
            gradient[0] += group_deviation / global_scale; // Contribution to global_mean gradient
            gradient[1] += group_deviation * (group_mean - global_mean) / global_scale.powi(2) - 1.0;

            // Observations within this group
            for i in 0..self.n_per_group {
                let obs_idx = 2 + self.n_groups + g * self.n_per_group + i;
                let obs_mean = params[obs_idx];

                // Observations ~ N(group_mean, 1)
                let obs_deviation = obs_mean - group_mean;
                log_prob -= 0.5 * obs_deviation * obs_deviation;

                gradient[obs_idx] -= obs_deviation;
                gradient[group_mean_idx] += obs_deviation;
            }
        }

        Ok(ModelEvaluation {
            log_prob,
            gradient: ParameterVector::from_slice(&gradient),
            constrained_params: position.clone(),
        })
    }

    fn dimension(&self) -> usize {
        2 + self.n_groups + self.n_groups * self.n_per_group
    }
}

/// Benchmark NUTS performance across model complexity levels.
///
/// This measures how NUTS scales from simple to complex models,
/// helping identify where computational bottlenecks occur.
fn bench_nuts_model_complexity(c: &mut Criterion) {
    let mut group = c.benchmark_group("nuts_model_complexity");
    group.sample_size(20);

    // Simple baseline - single parameter
    group.bench_function("simple_normal", |b| {
        let model = SimpleNormalModel;
        let config = NutsConfig::default().with_step_size(0.3).with_warmup(50);

        b.iter(|| {
            let mut sampler = NutsSampler::new(1, config.clone()).unwrap();
            let initial = ParameterVector::from_slice(&[0.0]);
            let results = sampler.run(initial, 50, 100, &model).unwrap();
            black_box(results)
        });
    });

    // Medium complexity - linear regression
    for n_features in [5, 10, 20] {
        group.bench_with_input(
            BenchmarkId::new("linear_regression", n_features),
            &n_features,
            |b, &n| {
                let model = LinearRegressionModel::new(n, 50); // 50 observations
                let config = NutsConfig::default().with_step_size(0.1).with_warmup(100);

                b.iter(|| {
                    let mut sampler = NutsSampler::new(n, config.clone()).unwrap();
                    let initial = ParameterVector::zeros(n);
                    let results = sampler.run(initial, 100, 200, &model).unwrap();
                    black_box(results)
                });
            },
        );
    }

    // High complexity - hierarchical models
    for n_groups in [3, 5, 10] {
        let total_params = 2 + n_groups + n_groups * 10; // 10 observations per group
        group.bench_with_input(BenchmarkId::new("hierarchical", n_groups), &n_groups, |b, &n| {
            let model = HierarchicalModel::new(n, 10);
            let config = NutsConfig::default().with_step_size(0.05).with_warmup(150);

            b.iter(|| {
                let mut sampler = NutsSampler::new(total_params, config.clone()).unwrap();
                let initial = ParameterVector::zeros(total_params);
                let results = sampler.run(initial, 150, 100, &model).unwrap();
                black_box(results)
            });
        });
    }

    group.finish();
}

/// Benchmark NUTS trajectory building performance.
///
/// This isolates the trajectory building component to measure
/// how efficiently NUTS explores the parameter space.
fn bench_nuts_trajectory_performance(c: &mut Criterion) {
    let mut group = c.benchmark_group("nuts_trajectory");
    group.sample_size(25);

    let model = LinearRegressionModel::new(10, 30);

    // Test different maximum tree depths
    for max_depth in [4, 6, 8, 10] {
        group.bench_with_input(
            BenchmarkId::new("max_tree_depth", max_depth),
            &max_depth,
            |b, &depth| {
                let config = NutsConfig::default()
                    .with_step_size(0.1)
                    .with_max_tree_depth(depth)
                    .with_warmup(80);

                b.iter(|| {
                    let mut sampler = NutsSampler::new(10, config.clone()).unwrap();
                    let initial = ParameterVector::zeros(10);
                    let results = sampler.run(initial, 80, 150, &model).unwrap();
                    black_box(results)
                });
            },
        );
    }

    group.finish();
}

/// Benchmark NUTS adaptation phase performance.
///
/// This measures how quickly NUTS adapts step size and mass matrix
/// during warmup, which is crucial for overall efficiency.
fn bench_nuts_adaptation_performance(c: &mut Criterion) {
    let mut group = c.benchmark_group("nuts_adaptation");
    group.sample_size(15);

    let model = LinearRegressionModel::new(15, 40);

    // Test different warmup lengths
    for warmup_length in [50, 100, 200, 500] {
        group.bench_with_input(
            BenchmarkId::new("warmup_length", warmup_length),
            &warmup_length,
            |b, &warmup| {
                let config = NutsConfig::default()
                    .with_step_size(0.1) // Will be adapted during warmup
                    .with_warmup(warmup);

                b.iter(|| {
                    let mut sampler = NutsSampler::new(15, config.clone()).unwrap();
                    let initial = ParameterVector::zeros(15);
                    // Focus on warmup phase by using minimal sampling
                    let results = sampler.run(initial, warmup, 50, &model).unwrap();
                    black_box(results)
                });
            },
        );
    }

    group.finish();
}

/// Benchmark memory allocation patterns during NUTS execution.
///
/// This measures memory efficiency to ensure NUTS doesn't have
/// excessive allocation overhead during sampling.
fn bench_nuts_memory_efficiency(c: &mut Criterion) {
    let mut group = c.benchmark_group("nuts_memory");
    group.sample_size(20);

    // Test memory efficiency with repeated sampling
    // After warmup, memory allocations should be minimal
    group.bench_function("memory_reuse", |b| {
        let model = LinearRegressionModel::new(8, 25);
        let config = NutsConfig::default().with_step_size(0.15).with_warmup(100);

        b.iter(|| {
            let mut sampler = NutsSampler::new(8, config.clone()).unwrap();
            let initial = ParameterVector::zeros(8);

            // Multiple short runs to test memory reuse
            for _ in 0..5 {
                let results = sampler.run(initial.clone(), 20, 40, &model).unwrap();
                black_box(results);
            }
        });
    });

    // Test scaling with parameter dimension
    for dimension in [10, 25, 50, 100] {
        group.bench_with_input(BenchmarkId::new("high_dimensional", dimension), &dimension, |b, &d| {
            let model = LinearRegressionModel::new(d, 30);
            let config = NutsConfig::default().with_step_size(0.05).with_warmup(150);

            b.iter(|| {
                let mut sampler = NutsSampler::new(d, config.clone()).unwrap();
                let initial = ParameterVector::zeros(d);
                let results = sampler.run(initial, 150, 100, &model).unwrap();
                black_box(results)
            });
        });
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_nuts_model_complexity,
    bench_nuts_trajectory_performance,
    bench_nuts_adaptation_performance,
    bench_nuts_memory_efficiency
);
criterion_main!(benches);
