//! Demonstration of sufficient statistics optimization.

use aleator::autodiff::SufficientStats;
use aleator_core::{Distribution, distributions::normal};
use std::time::Instant;

fn main() {
    println!("\n=== Sufficient Statistics Performance Demo ===\n");

    // Test with different numbers of observations
    for n_obs in [10, 100, 1000, 10000] {
        // Generate observations
        let observations: Vec<f64> = (0..n_obs)
            .map(|i| 2.0f64.mul_add((f64::from(i) * 0.01).sin(), 5.0))
            .collect();

        let mu = 5.0;
        let sigma = 2.0;
        let dist = normal(mu, sigma);

        // Number of iterations for timing
        let iterations = 10000;

        // Time naive approach
        let start = Instant::now();
        let mut total = 0.0;
        for _ in 0..iterations {
            for &obs in &observations {
                total += dist.log_prob(obs);
            }
        }
        let naive_time = start.elapsed();
        // Prevent optimization
        std::hint::black_box(total);

        // Compute sufficient statistics once
        let stats = SufficientStats::normal(&observations);

        // Time sufficient stats approach
        let start = Instant::now();
        let mut stats_total = 0.0;
        for _ in 0..iterations {
            stats_total += stats.log_prob(&[mu, sigma]).unwrap_or(0.0);
        }
        let stats_time = start.elapsed();
        // Prevent optimization
        std::hint::black_box(stats_total);

        let speedup = naive_time.as_secs_f64() / stats_time.as_secs_f64();

        println!("N={n_obs:5} observations:");
        println!("  Naive:      {:8.3} ms", naive_time.as_secs_f64() * 1000.0);
        println!("  Sufficient: {:8.3} ms", stats_time.as_secs_f64() * 1000.0);
        println!("  Speedup:    {speedup:8.1}x");
        println!();
    }

    println!("=== Key Insights ===");
    println!("- Sufficient statistics provide O(1) log-prob computation");
    println!("- Speedup increases linearly with number of observations");
    println!("- Ideal for MCMC with many repeated observations");
    println!("- Supports Normal, Bernoulli, Poisson, Exponential, Gamma distributions");
}
