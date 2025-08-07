//! Benchmark to test performance improvements.

use aleator::autodiff::{GradientContext, GradientEngine};
use aleator::metropolis_hastings::linalg::ParameterVector;
use aleator::nuts::TreeBuilder;
use aleator::{auto, auto_indexed};
use aleator_core::{Context, ContextError, Program, distributions::normal};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use std::sync::Arc;

/// Simple normal model for benchmarking.
#[derive(Clone)]
struct SimpleNormalModel {
    dimension: usize,
}

impl Program<GradientContext> for SimpleNormalModel {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
        let mut sum = 0.0;

        // Sample parameters
        for i in 0..self.dimension {
            let x = ctx.sample(auto_indexed(i), &normal(0.0, 1.0))?;
            sum += x;
        }

        // Simple likelihood
        ctx.observe(auto(), &normal(sum / self.dimension as f64, 0.1), 0.5)?;

        Ok(sum)
    }
}

fn bench_autodiff_context_creation(c: &mut Criterion) {
    let mut group = c.benchmark_group("autodiff_context");

    let engine = Arc::new(GradientEngine::new());

    for dim in [2, 8, 32] {
        group.bench_with_input(BenchmarkId::new("create_context", dim), &dim, |b, &_dim| {
            b.iter(|| {
                let ctx = engine.create_context::<SimpleNormalModel>();
                black_box(ctx);
            });
        });
    }

    group.finish();
}

fn bench_gradient_computation(c: &mut Criterion) {
    let mut group = c.benchmark_group("gradient_computation");

    let engine = Arc::new(GradientEngine::new());

    for dim in [2, 8, 32] {
        let model = SimpleNormalModel { dimension: dim };

        group.bench_with_input(BenchmarkId::new("compute_gradient", dim), &dim, |b, &dim| {
            b.iter_batched(
                || {
                    let mut ctx = engine.create_context::<SimpleNormalModel>();
                    ctx.set_params(&vec![0.1; dim]);
                    (ctx, model.clone())
                },
                |(mut ctx, model)| {
                    // Run the model
                    let _ = model.run(&mut ctx);

                    // Get gradients
                    let mut grad = vec![0.0; dim];
                    let log_prob = ctx.get_log_prob_and_gradient(&mut grad);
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

    // TreeBuilder creation doesn't depend on dimensions, just energy threshold
    group.bench_with_input(BenchmarkId::new("create", 1000), &1000.0, |b, &energy_threshold| {
        b.iter(|| {
            let builder = TreeBuilder::new(energy_threshold);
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
