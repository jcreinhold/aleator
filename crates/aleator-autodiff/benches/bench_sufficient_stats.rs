//! Benchmarks for sufficient statistics optimization.
//!
//! Demonstrates the performance improvement when using sufficient statistics
//! for exponential family distributions with many observations.

#![allow(clippy::arithmetic_side_effects)]

use aleator_autodiff::SufficientStats;
use aleator_core::distributions::{normal, Distribution, bernoulli};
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
        let stats = SufficientStats::from_normal_observations(&observations);
        group.bench_with_input(BenchmarkId::new("sufficient_stats", n_obs), &stats, |b, s| {
            b.iter(|| {
                // Manually compute log-prob using sufficient stats
                if let SufficientStats::Normal {
                    count,
                    sum,
                    sum_of_squares,
                } = s
                {
                    let n = *count as f64;
                    let log_prob = (-0.5 * n).mul_add(
                        (2.0 * std::f64::consts::PI * sigma * sigma).ln(),
                        -((n * mu).mul_add(mu, sum_of_squares - 2.0 * mu * sum) / (2.0 * sigma * sigma)),
                    );
                    black_box(log_prob)
                } else {
                    black_box(0.0)
                }
            });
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
        let stats = SufficientStats::from_bernoulli_observations(&observations);
        group.bench_with_input(BenchmarkId::new("sufficient_stats", n_obs), &stats, |b, s| {
            b.iter(|| {
                // Manually compute log-prob using sufficient stats
                if let SufficientStats::Bernoulli { count, successes } = s {
                    let failures = count - successes;
                    let log_prob = (*successes as f64).mul_add(p.ln(), (failures as f64) * (1.0 - p).ln());
                    black_box(log_prob)
                } else {
                    black_box(0.0)
                }
            });
        });
    }

    group.finish();
}

// Cache operations benchmark removed - cache functionality not in new API

/// Benchmark comparing different exponential family distributions
fn bench_exponential_family_comparison(c: &mut Criterion) {
    let mut group = c.benchmark_group("exponential_family");

    let n_obs = 1000;
    let observations: Vec<f64> = (0..n_obs).map(|i| f64::from(i).mul_add(0.01, 1.0)).collect();

    // Normal distribution
    let normal_stats = SufficientStats::from_normal_observations(&observations);
    group.bench_function("normal", |b| {
        b.iter(|| {
            if let SufficientStats::Normal {
                count,
                sum,
                sum_of_squares,
            } = &normal_stats
            {
                let n = *count as f64;
                let mu = 5.0;
                let sigma = 2.0;
                let log_prob = (-0.5 * n).mul_add(
                    (2.0 * std::f64::consts::PI * sigma * sigma).ln(),
                    -((n * mu).mul_add(mu, sum_of_squares - 2.0 * mu * sum) / (2.0 * sigma * sigma)),
                );
                black_box(log_prob)
            } else {
                black_box(0.0)
            }
        });
    });

    // Exponential distribution (use Gamma with shape=1)
    // Note: Exponential(λ) = Gamma(1, λ)
    // Skipping as not directly supported in new API

    // Gamma distribution
    let gamma_stats = SufficientStats::from_gamma_observations(&observations);
    group.bench_function("gamma", |b| {
        b.iter(|| {
            if let SufficientStats::Gamma {
                count,
                sum,
                sum_of_logs,
            } = &gamma_stats
            {
                // Simplified computation for demo
                let n = *count as f64;
                let alpha = 2.0;
                let beta = 2.0_f64;
                // This is a simplified formula - actual would use lgamma
                let log_prob = n.mul_add(alpha * beta.ln(), (alpha - 1.0) * sum_of_logs) - beta * sum;
                black_box(log_prob)
            } else {
                black_box(0.0)
            }
        });
    });

    // Poisson distribution not supported in new API
    // Skipping Poisson benchmark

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
        let stats = SufficientStats::from_normal_observations(&observations);
        let start = std::time::Instant::now();
        for _ in 0..1000 {
            if let SufficientStats::Normal {
                count,
                sum,
                sum_of_squares,
            } = &stats
            {
                let n = *count as f64;
                let mu = 5.0;
                let sigma = 2.0;
                let log_prob = (-0.5 * n).mul_add(
                    (2.0 * std::f64::consts::PI * sigma * sigma).ln(),
                    -((n * mu).mul_add(mu, sum_of_squares - 2.0 * mu * sum) / (2.0 * sigma * sigma)),
                );
                black_box(log_prob);
            }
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
    bench_exponential_family_comparison,
    bench_speedup_ratio
);
criterion_main!(benches);
