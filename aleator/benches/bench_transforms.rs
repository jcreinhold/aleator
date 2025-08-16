//! Benchmarks for transform performance improvements

#![allow(clippy::indexing_slicing)]
#![allow(clippy::unwrap_used)]

use aleator::autodiff::compiler::native::{BatchTransforms, ScalarTransforms};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;

fn bench_sigmoid_single(c: &mut Criterion) {
    let mut group = c.benchmark_group("sigmoid_single");

    for &x in &[-2.0, -1.0, 0.0, 1.0, 2.0] {
        group.bench_with_input(BenchmarkId::new("native", x), &x, |b, &x| {
            b.iter(|| ScalarTransforms::sigmoid_fast(black_box(x)));
        });

        group.bench_with_input(BenchmarkId::new("std", x), &x, |b, &x| {
            b.iter(|| 1.0 / (1.0 + black_box(-x).exp()));
        });
    }

    group.finish();
}

fn bench_exp_batch(c: &mut Criterion) {
    let mut group = c.benchmark_group("exp_batch");

    for size in &[10, 100, 1000, 10000] {
        let inputs: Vec<f64> = (0..*size).map(|i| i as f64 * 0.01).collect();
        let mut outputs = vec![0.0; *size];

        group.bench_function(BenchmarkId::new("simd", size), |b| {
            b.iter(|| {
                BatchTransforms::exp_batch(black_box(&inputs), black_box(&mut outputs));
            });
        });

        group.bench_function(BenchmarkId::new("scalar_std", size), |b| {
            b.iter(|| {
                for (i, &x) in inputs.iter().enumerate() {
                    outputs[i] = black_box(x).exp();
                }
            });
        });
    }

    group.finish();
}

fn bench_sigmoid_batch(c: &mut Criterion) {
    let mut group = c.benchmark_group("sigmoid_batch");

    for size in &[10, 100, 1000, 10000] {
        let inputs: Vec<f64> = (0..*size).map(|i| (i as f64).mul_add(0.01, -5.0)).collect();
        let mut outputs = vec![0.0; *size];

        group.bench_function(BenchmarkId::new("simd", size), |b| {
            b.iter(|| {
                BatchTransforms::sigmoid_batch(black_box(&inputs), black_box(&mut outputs));
            });
        });

        group.bench_function(BenchmarkId::new("scalar_native", size), |b| {
            b.iter(|| {
                for (i, &x) in inputs.iter().enumerate() {
                    outputs[i] = ScalarTransforms::sigmoid_fast(black_box(x));
                }
            });
        });

        group.bench_function(BenchmarkId::new("scalar_std", size), |b| {
            b.iter(|| {
                for (i, &x) in inputs.iter().enumerate() {
                    outputs[i] = 1.0 / (1.0 + black_box(-x).exp());
                }
            });
        });
    }

    group.finish();
}

fn bench_transform_with_jacobian(c: &mut Criterion) {
    let mut group = c.benchmark_group("transform_with_jacobian");

    let x = 2.0;

    group.bench_function("exp_native", |b| {
        b.iter(|| ScalarTransforms::exp_with_jacobian(black_box(x)));
    });

    group.bench_function("sigmoid_native", |b| {
        b.iter(|| ScalarTransforms::sigmoid_with_jacobian(black_box(x)));
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_sigmoid_single,
    bench_exp_batch,
    bench_sigmoid_batch,
    bench_transform_with_jacobian
);
criterion_main!(benches);
