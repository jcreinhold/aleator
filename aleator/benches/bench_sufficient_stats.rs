//! Benchmarks for sufficient statistics optimization.
//!
//! Demonstrates the performance improvement when using sufficient statistics
//! for exponential family distributions with many observations.

#![allow(clippy::arithmetic_side_effects)]

use aleator::autodiff::{SufficientStats, SufficientStatsCache};
use aleator_core::distributions::*;
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use std::hint::black_box;

/// Benchmark computing log probability naively vs with sufficient stats
fn bench_normal_log_prob(c: &mut Criterion) {
    let mut group = c.benchmark_group("normal_log_prob");

    for n_obs in [10, 100, 1000, 10000] {
        // Generate observations
        let observations: Vec<f64> = (0..n_obs)
            .map(|i| 2.0f64.mul_add((f64::from(i) * 0.01).sin(), 5.0))
            .collect();

        let mu = 5.0;
        let sigma = 2.0;
        let dist = normal(mu, sigma);

        // Benchmark naive computation
        group.bench_with_input(BenchmarkId::new("naive", n_obs), &observations, |b, obs| {
            b.iter(|| {
                let mut total = 0.0;
                for &o in obs {
                    total += black_box(dist.log_prob(o));
                }
                black_box(total)
            });
        });

        // Benchmark with sufficient statistics
        let stats = SufficientStats::normal(&observations);
        group.bench_with_input(BenchmarkId::new("sufficient_stats", n_obs), &stats, |b, s| {
            b.iter(|| black_box(s.log_prob(&[mu, sigma])));
        });
    }

    group.finish();
}

/// Benchmark Bernoulli log probability computation
fn bench_bernoulli_log_prob(c: &mut Criterion) {
    let mut group = c.benchmark_group("bernoulli_log_prob");

    for n_obs in [10, 100, 1000, 10000] {
        // Generate observations (70% success rate)
        let observations: Vec<f64> = (0..n_obs)
            .map(|i| if i < (n_obs * 7 / 10) { 1.0 } else { 0.0 })
            .collect();

        let p = 0.7;
        let dist = bernoulli(p);

        // Benchmark naive computation
        group.bench_with_input(BenchmarkId::new("naive", n_obs), &observations, |b, obs| {
            b.iter(|| {
                let mut total = 0.0;
                for &o in obs {
                    total += black_box(dist.log_prob(o));
                }
                black_box(total)
            });
        });

        // Benchmark with sufficient statistics
        let stats = SufficientStats::bernoulli(&observations);
        group.bench_with_input(BenchmarkId::new("sufficient_stats", n_obs), &stats, |b, s| {
            b.iter(|| black_box(s.log_prob(&[p])));
        });
    }

    group.finish();
}

/// Benchmark cache operations
fn bench_cache_operations(c: &mut Criterion) {
    let mut group = c.benchmark_group("cache_operations");

    // Create a cache with many entries
    let mut cache = SufficientStatsCache::new();

    // Populate cache with different sites
    for i in 0..100 {
        let observations = vec![1.0; 100];
        let stats = SufficientStats::normal(&observations);
        cache.insert(format!("site_{i}"), stats);
    }

    // Benchmark cache lookup
    group.bench_function("cache_lookup", |b| {
        b.iter(|| {
            for i in 0..100 {
                black_box(cache.get(&format!("site_{i}")));
            }
        });
    });

    // Benchmark cache insertion
    group.bench_function("cache_insert", |b| {
        b.iter(|| {
            let mut temp_cache = SufficientStatsCache::new();
            for i in 0..100 {
                let stats = SufficientStats::normal(&[1.0, 2.0, 3.0]);
                temp_cache.insert(format!("site_{i}"), stats);
            }
            black_box(temp_cache)
        });
    });

    group.finish();
}

/// Benchmark comparing different exponential family distributions
fn bench_exponential_family_comparison(c: &mut Criterion) {
    let mut group = c.benchmark_group("exponential_family");

    let n_obs = 1000;
    let observations: Vec<f64> = (0..n_obs).map(|i| f64::from(i).mul_add(0.01, 1.0)).collect();

    // Normal distribution
    let normal_stats = SufficientStats::normal(&observations);
    group.bench_function("normal", |b| b.iter(|| black_box(normal_stats.log_prob(&[5.0, 2.0]))));

    // Exponential distribution
    let exp_stats = SufficientStats::exponential(&observations);
    group.bench_function("exponential", |b| b.iter(|| black_box(exp_stats.log_prob(&[1.0]))));

    // Gamma distribution
    let gamma_stats = SufficientStats::gamma(&observations);
    group.bench_function("gamma", |b| b.iter(|| black_box(gamma_stats.log_prob(&[2.0, 2.0]))));

    // Poisson distribution (with integer-like observations)
    let poisson_obs: Vec<f64> = (0..n_obs).map(|i| f64::from(i % 10)).collect();
    let poisson_stats = SufficientStats::poisson(&poisson_obs);
    group.bench_function("poisson", |b| b.iter(|| black_box(poisson_stats.log_prob(&[5.0]))));

    group.finish();
}

/// Benchmark the speedup ratio for different observation counts
fn bench_speedup_ratio(c: &mut Criterion) {
    let mut group = c.benchmark_group("speedup_ratio");
    group.sample_size(50); // Reduce sample size for faster benchmarking

    println!("\n=== Sufficient Statistics Speedup Analysis ===\n");

    for n_obs in [10, 50, 100, 500, 1000, 5000] {
        let observations: Vec<f64> = (0..n_obs).map(|i| f64::from(i) * 0.1).collect();

        // Time naive approach
        let dist = normal(5.0, 2.0);
        let start = std::time::Instant::now();
        for _ in 0..1000 {
            let mut total = 0.0;
            for &o in &observations {
                total += dist.log_prob(o);
            }
            black_box(total);
        }
        let naive_time = start.elapsed();

        // Time sufficient stats approach
        let stats = SufficientStats::normal(&observations);
        let start = std::time::Instant::now();
        for _ in 0..1000 {
            black_box(stats.log_prob(&[5.0, 2.0]));
        }
        let stats_time = start.elapsed();

        let speedup = naive_time.as_secs_f64() / stats_time.as_secs_f64();

        println!(
            "n={:5}: naive={:8.3}ms, stats={:8.3}ms, speedup={:6.1}x",
            n_obs,
            naive_time.as_secs_f64() * 1000.0,
            stats_time.as_secs_f64() * 1000.0,
            speedup
        );
    }

    println!("\n===============================================\n");

    group.finish();
}

criterion_group!(
    benches,
    bench_normal_log_prob,
    bench_bernoulli_log_prob,
    bench_cache_operations,
    bench_exponential_family_comparison,
    bench_speedup_ratio
);
criterion_main!(benches);
