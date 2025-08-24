//! Benchmark to test performance improvements.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

use aleator_autodiff::api::distributions::normal;
use aleator_autodiff::api::values::TrackedValue;
use aleator_autodiff::{GradientContext, GradientEngine};
use aleator_core::{ContextError, Program};
use aleator_core::{auto, auto_indexed};
use aleator_linalg::ParameterVector;
use aleator_nuts::NUTSAutodiffAdapter;
use aleator_nuts::{IterativeTreeBuilder, LogProbabilityModel};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use fastrand::Rng;
use std::hint::black_box;
use std::sync::Arc;

/// Simple normal model for benchmarking.
#[derive(Clone)]
struct SimpleNormalModel {
    dimension: usize,
}

impl Program<GradientContext> for SimpleNormalModel {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<TrackedValue, ContextError> {
        let mut sum = TrackedValue::from(0.0);

        // Sample parameters
        for i in 0..self.dimension {
            let x = ctx.sample(auto_indexed(i), &normal(0.0, 1.0))?;
            sum = sum + x;
        }

        // Simple likelihood
        ctx.observe(
            auto(),
            &normal(sum / TrackedValue::from(self.dimension as f64), 0.1),
            0.5,
        )?;

        Ok(sum)
    }
}

fn bench_autodiff_context_creation(c: &mut Criterion) {
    let mut group = c.benchmark_group("autodiff_context");

    let engine = Arc::new(GradientEngine::new());

    for dim in [2, 8, 32] {
        group.bench_with_input(BenchmarkId::new("create_context", dim), &dim, |b, &_dim| {
            b.iter(|| {
                // Context creation is now simpler
                let ctx =
                    GradientContext::new::<SimpleNormalModel>(Arc::<aleator::autodiff::GradientEngine>::clone(&engine));
                black_box(ctx);
            });
        });
    }

    group.finish();
}

fn bench_gradient_computation(c: &mut Criterion) {
    let mut group = c.benchmark_group("gradient_computation");

    for dim in [2, 8, 32] {
        let model = SimpleNormalModel { dimension: dim };

        // Create adapter once for this dimension
        let adapter = NUTSAutodiffAdapter::new(model, dim);

        group.bench_with_input(BenchmarkId::new("compute_gradient", dim), &dim, |b, &dim| {
            b.iter_batched(
                || {
                    // Create parameter vector for this iteration
                    ParameterVector::from_slice(&vec![0.1; dim])
                },
                |params| {
                    // Compute log probability and gradient
                    let (log_prob, grad) = adapter.log_prob_and_gradient(&params).unwrap();
                    black_box((log_prob, grad));
                },
                criterion::BatchSize::SmallInput,
            );
        });
    }

    group.finish();
}

fn bench_fast_tree_builder(c: &mut Criterion) {
    let mut group = c.benchmark_group("tree_builder");
    let rng = Rng::new();

    // TreeBuilder creation doesn't depend on dimensions, just energy threshold
    group.bench_with_input(BenchmarkId::new("create", 1000), &1000.0, |b, &energy_threshold| {
        b.iter(|| {
            let builder = IterativeTreeBuilder::new(10, energy_threshold, rng.clone());
            black_box(builder);
        });
    });

    group.finish();
}

fn bench_parameter_vector_operations(c: &mut Criterion) {
    let mut group = c.benchmark_group("parameter_vector");

    for dim in [2, 8, 32, 64] {
        group.bench_with_input(BenchmarkId::new("zeros", dim), &dim, |b, &dim| {
            b.iter(|| {
                let v = ParameterVector::zeros(dim);
                black_box(v);
            });
        });

        group.bench_with_input(BenchmarkId::new("clone", dim), &dim, |b, &dim| {
            let v = ParameterVector::zeros(dim);
            b.iter(|| {
                let cloned = v.clone();
                black_box(cloned);
            });
        });

        group.bench_with_input(BenchmarkId::new("dot_product", dim), &dim, |b, &dim| {
            let v1 = ParameterVector::from_slice(&vec![1.0; dim]);
            let v2 = ParameterVector::from_slice(&vec![2.0; dim]);

            b.iter(|| {
                let dot: f64 = v1.as_slice().iter().zip(v2.as_slice()).map(|(a, b)| a * b).sum();
                black_box(dot);
            });
        });
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_autodiff_context_creation,
    bench_gradient_computation,
    bench_fast_tree_builder,
    bench_parameter_vector_operations
);
criterion_main!(benches);
