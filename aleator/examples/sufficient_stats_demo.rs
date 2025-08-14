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
        let stats = SufficientStats::from_normal_observations(&observations);

        // Time sufficient stats approach
        // Note: The new API doesn't have a log_prob method on SufficientStats
        // This is just for demonstration - actual computation would be in compiled code
        let start = Instant::now();
        let mut stats_total = 0.0;
        for _ in 0..iterations {
            // Manually compute log-prob using sufficient stats for demonstration
            if let SufficientStats::Normal {
                count,
                sum,
                sum_of_squares,
            } = stats
            {
                let n = count as f64;
                let mean = sum / n;
                let _variance = mean.mul_add(-mean, sum_of_squares / n);
                // This is a simplified computation for demo purposes
                stats_total += (-0.5 * n).mul_add(
                    (2.0 * std::f64::consts::PI * sigma * sigma).ln(),
                    -((n * mu).mul_add(mu, (2.0 * mu).mul_add(-sum, sum_of_squares)) / (2.0 * sigma * sigma)),
                );
            }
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
