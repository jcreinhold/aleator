//! Autodiff system performance benchmarks.
//!
//! This benchmark suite focuses on the autodiff implementation,
//! measuring compilation overhead, execution modes, and optimization effectiveness.
//!
//! Key metrics:
//! - Compilation time for different model complexities
//! - Tracing vs compiled execution performance
//! - Transform overhead (Beta, Gamma distributions)
//! - Memory allocation patterns
//! - SIMD optimization effectiveness

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use aleator::autodiff::GradientContext;
use aleator::autodiff::api::distributions::{beta, gamma, normal, uniform};
use aleator::autodiff::api::values::Value;
use aleator::linalg::ParameterVector;
use aleator::nuts::LogProbabilityModel;
use aleator::nuts::NUTSAutodiffAdapter;
use aleator::{auto, auto_indexed};
use aleator_core::{ContextError, Program};
use criterion::{Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use std::time::Duration;

// ============================================================================
// Test Programs of Varying Complexity
// ============================================================================

/// Minimal program to measure baseline overhead.
#[derive(Clone)]
struct MinimalProgram;

impl Program<GradientContext> for MinimalProgram {
    type Output = Value;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        ctx.sample(auto(), &normal(0.0, 1.0))
    }
}

/// Linear model with multiple parameters.
#[derive(Clone)]
struct LinearRegressionProgram {
    num_features: usize,
}

impl Program<GradientContext> for LinearRegressionProgram {
    type Output = Value;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        // Sample coefficients
        let mut prediction = Value::from(0.0);
        for i in 0..self.num_features {
            let coef = ctx.sample(auto_indexed(i), &normal(0.0, 1.0))?;
            prediction = prediction + coef.clone() * Value::from(i as f64 + 1.0); // Mock feature values
        }

        // Observe outcome
        ctx.observe(auto(), &normal(prediction.clone(), 1.0), 5.0)?;

        Ok(prediction)
    }
}

/// Program with constrained distributions requiring transforms.
#[derive(Clone)]
struct TransformHeavyProgram;

impl Program<GradientContext> for TransformHeavyProgram {
    type Output = Value;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        // Multiple constrained parameters
        let alpha = ctx.sample("alpha", &beta(2.0, 5.0))?;
        let scale = ctx.sample("scale", &gamma(3.0, 2.0))?;
        let threshold = ctx.sample("threshold", &uniform(0.0, 1.0))?;

        // Complex likelihood
        let mean = alpha * scale.clone() + threshold;
        ctx.observe("obs1", &normal(mean.clone(), scale.clone()), 2.5)?;
        ctx.observe(
            "obs2",
            &gamma(mean.clone() + Value::from(1.0), Value::from(1.0) / scale),
            3.0,
        )?;

        Ok(mean)
    }
}

/// Mixture model that stresses branching logic.
#[derive(Clone)]
struct MixtureModelProgram;

impl Program<GradientContext> for MixtureModelProgram {
    type Output = Value;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        // Mixture weights
        let w1 = ctx.sample(auto(), &beta(1.0, 1.0))?;

        // Component parameters
        let mu1 = ctx.sample(auto(), &normal(-2.0, 1.0))?;
        let mu2 = ctx.sample(auto(), &normal(2.0, 1.0))?;
        let sigma = ctx.sample(auto(), &gamma(2.0, 2.0))?;

        // Mixture likelihood (approximation for benchmarking)
        let diff1 = (Value::from(3.0) - mu1) / sigma.clone();
        let diff2 = (Value::from(3.0) - mu2) / sigma.clone();
        let log_p1 = Value::from(-0.5) * diff1.powf(Value::from(2.0), None) - sigma.clone().ln(None);
        let log_p2 = Value::from(-0.5) * diff2.powf(Value::from(2.0), None) - sigma.ln(None);

        // Log-sum-exp for mixture
        let max_log = log_p1.clone().max(log_p2.clone(), None);
        let exp1 = (log_p1 - max_log.clone()).exp(None);
        let exp2 = (log_p2 - max_log.clone()).exp(None);
        let mixture_prob = exp1 * w1.clone() + exp2 * (Value::from(1.0) - w1);
        let log_mixture = max_log + mixture_prob.ln(None);

        // Pseudo-observe to register likelihood
        ctx.observe(auto(), &normal(0.0, 1.0), 0.0)?;

        Ok(log_mixture)
    }
}

/// Deep hierarchical model with many levels.
#[derive(Clone)]
struct DeepHierarchicalProgram {
    depth: usize,
    width: usize,
}

impl Program<GradientContext> for DeepHierarchicalProgram {
    type Output = Value;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        let mut current_mean = Value::from(0.0);
        let mut current_scale = Value::from(1.0);

        // Build hierarchy
        for level in 0..self.depth {
            let level_mean = ctx.sample(
                auto_indexed(level),
                &normal(current_mean.clone(), current_scale.clone()),
            )?;
            let level_scale = ctx.sample(
                auto_indexed(level),
                &gamma(2.0, Value::from(1.0) / current_scale.clone()),
            )?;

            // Sample width parameters at this level
            for i in 0..self.width {
                ctx.sample(
                    auto_indexed(level * self.width + i),
                    &normal(level_mean.clone(), level_scale.clone()),
                )?;
            }

            current_mean = level_mean;
            current_scale = level_scale;
        }

        Ok(current_mean)
    }
}

// ============================================================================
// Compilation and Mode Switching Benchmarks
// ============================================================================

/// Measure compilation overhead for different model complexities.
fn bench_compilation_overhead(c: &mut Criterion) {
    let mut group = c.benchmark_group("autodiff_compilation");
    group.measurement_time(Duration::from_secs(10));

    // Benchmark minimal model
    group.bench_function("minimal", |b| {
        b.iter(|| {
            let adapter = NUTSAutodiffAdapter::new(MinimalProgram, 1);
            let params = ParameterVector::from_slice(&[0.5]);
            black_box(adapter.log_prob_and_gradient(&params).unwrap())
        });
    });

    // Benchmark linear regression models
    group.bench_function("linear_5", |b| {
        b.iter(|| {
            let adapter = NUTSAutodiffAdapter::new(LinearRegressionProgram { num_features: 5 }, 5);
            let params = ParameterVector::from_slice(&[0.5; 5]);
            black_box(adapter.log_prob_and_gradient(&params).unwrap())
        });
    });

    group.bench_function("linear_20", |b| {
        b.iter(|| {
            let adapter = NUTSAutodiffAdapter::new(LinearRegressionProgram { num_features: 20 }, 20);
            let params = ParameterVector::from_slice(&[0.5; 20]);
            black_box(adapter.log_prob_and_gradient(&params).unwrap())
        });
    });

    // Benchmark transform-heavy model
    group.bench_function("transform_heavy", |b| {
        b.iter(|| {
            let adapter = NUTSAutodiffAdapter::new(TransformHeavyProgram, 3);
            let params = ParameterVector::from_slice(&[0.5; 3]);
            black_box(adapter.log_prob_and_gradient(&params).unwrap())
        });
    });

    // Benchmark mixture model
    group.bench_function("mixture", |b| {
        b.iter(|| {
            let adapter = NUTSAutodiffAdapter::new(MixtureModelProgram, 4);
            // Use safer parameters: w1=0.0 (->0.5), mu1=0.0, mu2=0.0, log(sigma)=0.5 (->1.65)
            let params = ParameterVector::from_slice(&[0.0, 0.0, 0.0, 0.5]);
            black_box(adapter.log_prob_and_gradient(&params).unwrap())
        });
    });

    // Benchmark hierarchical model
    group.bench_function("hierarchical_3x3", |b| {
        b.iter(|| {
            let adapter = NUTSAutodiffAdapter::new(DeepHierarchicalProgram { depth: 3, width: 3 }, 15);
            let params = ParameterVector::from_slice(&[0.5; 15]);
            black_box(adapter.log_prob_and_gradient(&params).unwrap())
        });
    });

    group.finish();
}

/// Compare tracing vs compiled execution performance.
fn bench_execution_modes(c: &mut Criterion) {
    let mut group = c.benchmark_group("autodiff_modes");
    group.measurement_time(Duration::from_secs(15));

    let model = LinearRegressionProgram { num_features: 10 };
    let params = ParameterVector::from_slice(&[0.5; 10]);

    // Fresh adapter (will trace on first run)
    let tracing_adapter = NUTSAutodiffAdapter::new(model.clone(), 10);

    group.bench_function("first_run_tracing", |b| {
        b.iter(|| {
            let fresh = NUTSAutodiffAdapter::new(model.clone(), 10);
            black_box(fresh.log_prob_and_gradient(&params).unwrap())
        });
    });

    // Warm up adapter to trigger compilation
    let _ = tracing_adapter.log_prob_and_gradient(&params);

    group.bench_function("compiled_execution", |b| {
        b.iter(|| black_box(tracing_adapter.log_prob_and_gradient(&params).unwrap()));
    });

    group.finish();
}

// ============================================================================
// Transform Performance Benchmarks
// ============================================================================

/// Measure overhead of parameter transforms.
fn bench_transform_overhead(c: &mut Criterion) {
    let mut group = c.benchmark_group("autodiff_transforms");
    group.measurement_time(Duration::from_secs(10));

    // No transforms (baseline)
    let normal_only = NUTSAutodiffAdapter::new(MinimalProgram, 1);
    let _ = normal_only.log_prob_and_gradient(&ParameterVector::from_slice(&[0.0])); // Warm up

    group.bench_function("no_transforms", |b| {
        b.iter(|| {
            black_box(
                normal_only
                    .log_prob_and_gradient(&ParameterVector::from_slice(&[0.0]))
                    .unwrap(),
            )
        });
    });

    // With transforms
    let transform_model = NUTSAutodiffAdapter::new(TransformHeavyProgram, 3);
    // Use safer parameter values to avoid numerical issues
    let safe_params = ParameterVector::from_slice(&[0.0, 0.5, 0.0]); // log(scale) = 0.5 gives scale ≈ 1.65
    let _ = transform_model.log_prob_and_gradient(&safe_params); // Warm up

    group.bench_function("with_transforms", |b| {
        b.iter(|| black_box(transform_model.log_prob_and_gradient(&safe_params).unwrap()));
    });

    // Measure transform gradient computation
    group.bench_function("transform_gradients", |b| {
        let params = ParameterVector::from_slice(&[0.5, -0.5, 0.0]); // Different values to test gradient
        b.iter(|| black_box(transform_model.log_prob_and_gradient(&params).unwrap()));
    });

    group.finish();
}

// ============================================================================
// Optimization Effectiveness Benchmarks
// ============================================================================

/// Measure effectiveness of IR optimizations.
fn bench_optimization_impact(c: &mut Criterion) {
    let mut group = c.benchmark_group("autodiff_optimizations");
    group.measurement_time(Duration::from_secs(15));

    // Model with optimization opportunities
    #[derive(Clone)]
    struct OptimizableProgram;

    impl Program<GradientContext> for OptimizableProgram {
        type Output = Value;

        fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
            // Constants that should be folded
            let const_factor = Value::from(2.0 * std::f64::consts::PI / 2.0);

            // Common subexpressions
            let x = ctx.sample(auto(), &normal(0.0, 1.0))?;
            let x_sq = x.clone() * x.clone();
            let term1 = x_sq.clone() * const_factor.clone();
            let term2 = x_sq * const_factor; // Duplicate computation

            // Dead code (result unused)
            let _unused = ctx.sample(auto(), &normal(0.0, 1.0))?;

            ctx.observe(auto(), &normal(term1 + term2, 1.0), 5.0)?;

            Ok(x)
        }
    }

    let optimizable = NUTSAutodiffAdapter::new(OptimizableProgram, 2);
    let params = ParameterVector::from_slice(&[0.5, 0.0]); // Second param is unused

    // Warm up to compile
    let _ = optimizable.log_prob_and_gradient(&params);

    group.bench_function("with_optimizations", |b| {
        b.iter(|| black_box(optimizable.log_prob_and_gradient(&params).unwrap()));
    });

    // Complex model to test vectorization
    let vector_model = LinearRegressionProgram { num_features: 100 };
    let vector_adapter = NUTSAutodiffAdapter::new(vector_model, 100);
    let vector_params = ParameterVector::from_slice(&vec![0.1; 100]);

    // Warm up
    let _ = vector_adapter.log_prob_and_gradient(&vector_params);

    group.bench_function("vectorizable_operations", |b| {
        b.iter(|| black_box(vector_adapter.log_prob_and_gradient(&vector_params).unwrap()));
    });

    group.finish();
}

// ============================================================================
// Memory and Cache Performance
// ============================================================================

/// Measure memory allocation patterns and cache behavior.
fn bench_memory_behavior(c: &mut Criterion) {
    let mut group = c.benchmark_group("autodiff_memory");
    group.measurement_time(Duration::from_secs(10));

    // Small model that fits in cache
    let small_model = NUTSAutodiffAdapter::new(MinimalProgram, 1);
    let _ = small_model.log_prob_and_gradient(&ParameterVector::from_slice(&[0.0])); // Compile

    group.bench_function("cache_friendly", |b| {
        b.iter(|| {
            for _ in 0..1000 {
                black_box(
                    small_model
                        .log_prob_and_gradient(&ParameterVector::from_slice(&[0.0]))
                        .unwrap(),
                );
            }
        });
    });

    // Large model that may spill cache
    let large_model = NUTSAutodiffAdapter::new(
        DeepHierarchicalProgram { depth: 10, width: 10 },
        120, // 10 levels * (1 mean + 1 scale + 10 width) = 10 * 12 = 120
    );
    let large_params = ParameterVector::from_slice(&vec![0.1; 120]);
    let _ = large_model.log_prob_and_gradient(&large_params); // Compile

    group.bench_function("cache_pressure", |b| {
        b.iter(|| black_box(large_model.log_prob_and_gradient(&large_params).unwrap()));
    });

    // Rapid context switching to test memory pool
    let pool_model = NUTSAutodiffAdapter::new(LinearRegressionProgram { num_features: 5 }, 5);
    let pool_params = ParameterVector::from_slice(&[0.5; 5]);
    let _ = pool_model.log_prob_and_gradient(&pool_params); // Compile

    group.bench_function("memory_pool_reuse", |b| {
        b.iter(|| {
            // Simulate NUTS iterations with different parameters
            for i in 0..100 {
                let mut params = pool_params.clone();
                params[0] = f64::from(i) * 0.01;
                black_box(pool_model.log_prob_and_gradient(&params).unwrap());
            }
        });
    });

    group.finish();
}

// ============================================================================
// Edge Cases and Stress Tests
// ============================================================================

/// Test performance on edge cases and stress scenarios.
fn bench_edge_cases(c: &mut Criterion) {
    let mut group = c.benchmark_group("autodiff_edge_cases");
    group.measurement_time(Duration::from_secs(10));

    // Empty program (minimum overhead)
    #[derive(Clone)]
    struct EmptyProgram;

    impl Program<GradientContext> for EmptyProgram {
        type Output = Value;

        fn run(&self, _ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
            // Return a constant to satisfy the type requirement
            Ok(Value::from(0.0))
        }
    }

    let empty = NUTSAutodiffAdapter::new(EmptyProgram, 0);

    group.bench_function("empty_program", |b| {
        b.iter(|| black_box(empty.log_prob_and_gradient(&ParameterVector::from_slice(&[])).unwrap()));
    });

    // Maximum parameters (stress test)
    let max_params = 1000;
    let huge_model = LinearRegressionProgram {
        num_features: max_params,
    };
    let huge_adapter = NUTSAutodiffAdapter::new(huge_model, max_params);
    let huge_params = ParameterVector::from_slice(&vec![0.01; max_params]);

    // This may take a while to compile
    let _ = huge_adapter.log_prob_and_gradient(&huge_params);

    group.bench_function("thousand_parameters", |b| {
        b.iter(|| black_box(huge_adapter.log_prob_and_gradient(&huge_params).unwrap()));
    });

    group.finish();
}

// ============================================================================
// Benchmark Group Registration
// ============================================================================

criterion_group!(
    nuts_autodiff,
    bench_compilation_overhead,
    bench_execution_modes,
    bench_transform_overhead,
    bench_optimization_impact,
    bench_memory_behavior,
    bench_edge_cases
);

criterion_main!(nuts_autodiff);
