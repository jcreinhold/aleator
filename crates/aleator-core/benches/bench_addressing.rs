//! Benchmarks for different addressing modes.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use aleator_core::{IntoAddress, auto};
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;

fn bench_address_creation(c: &mut Criterion) {
    let mut group = c.benchmark_group("address_creation");

    // Benchmark auto addressing
    group.bench_function("auto", |b| {
        b.iter(|| black_box(auto()));
    });

    // Benchmark static string interning
    group.bench_function("static_string", |b| {
        b.iter(|| black_box("parameter".into_address()));
    });

    // Benchmark dynamic string interning
    group.bench_function("dynamic_string", |b| {
        let strings: Vec<String> = (0..100).map(|i| format!("param_{i}")).collect();
        let mut idx = 0;
        b.iter(|| {
            let addr = black_box(
                strings
                    .get(idx % 100)
                    .expect("Index should be valid due to modulo operation")
                    .clone()
                    .into_address(),
            );
            idx += 1;
            addr
        });
    });

    // Benchmark indexed addressing
    group.bench_function("indexed", |b| {
        let mut idx = 0;
        b.iter(|| {
            let addr = black_box(("base", idx).into_address());
            idx += 1;
            addr
        });
    });

    // Benchmark nested addresses (hierarchical models)
    group.bench_function("nested_hierarchical", |b| {
        let mut group_idx = 0;
        let mut item_idx = 0;
        b.iter(|| {
            let addr = black_box(format!("group_{group_idx}_item_{item_idx}").into_address());
            item_idx += 1;
            if item_idx >= 10 {
                item_idx = 0;
                group_idx += 1;
            }
            addr
        });
    });

    group.finish();
}

fn bench_address_comparison(c: &mut Criterion) {
    let mut group = c.benchmark_group("address_comparison");

    // Pre-create addresses
    let auto1 = auto();
    let auto2 = auto();
    let str1 = "param1".into_address();
    let str2 = "param2".into_address();

    group.bench_function("auto", |b| {
        b.iter(|| black_box(auto1 == auto2));
    });

    group.bench_function("string", |b| {
        b.iter(|| black_box(str1 == str2));
    });

    group.finish();
}

fn bench_mcmc_hot_path(c: &mut Criterion) {
    use aleator::metropolis_hastings::MCMCContext;
    use aleator_core::distributions::{bernoulli, beta};

    let mut group = c.benchmark_group("mcmc_hot_path");

    // Model using auto addresses
    group.bench_function("auto", |b| {
        b.iter(|| {
            let mut ctx = MCMCContext::new();
            let p = ctx.sample(auto(), &beta(2.0, 2.0)).unwrap();
            for i in 0..10 {
                let obs = if i < 7 { 1.0 } else { 0.0 };
                ctx.observe(("obs", i), &bernoulli(p), obs).unwrap();
            }
            black_box(ctx.log_prob())
        });
    });

    // Model using string addresses
    group.bench_function("string", |b| {
        b.iter(|| {
            let mut ctx = MCMCContext::new();
            let p = ctx.sample("bias", &beta(2.0, 2.0)).unwrap();
            for i in 0..10 {
                let obs = if i < 7 { 1.0 } else { 0.0 };
                ctx.observe(format!("obs_{i}"), &bernoulli(p), obs).unwrap();
            }
            black_box(ctx.log_prob())
        });
    });

    group.finish();
}

fn bench_scaling(c: &mut Criterion) {
    use aleator::metropolis_hastings::MCMCContext;
    use aleator_core::distributions::normal;

    let mut group = c.benchmark_group("address_scaling");

    for size in &[10, 100, 1000] {
        group.bench_with_input(BenchmarkId::new("auto", size), size, |b, &size| {
            b.iter(|| {
                let mut ctx = MCMCContext::new();
                for _ in 0..size {
                    ctx.sample(auto(), &normal(0.0, 1.0)).unwrap();
                }
                black_box(ctx.log_prob())
            });
        });

        group.bench_with_input(BenchmarkId::new("string", size), size, |b, &size| {
            b.iter(|| {
                let mut ctx = MCMCContext::new();
                for i in 0..size {
                    ctx.sample(format!("param_{i}"), &normal(0.0, 1.0)).unwrap();
                }
                black_box(ctx.log_prob())
            });
        });
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_address_creation,
    bench_address_comparison,
    bench_mcmc_hot_path,
    bench_scaling
);
criterion_main!(benches);
