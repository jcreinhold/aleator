//! Profile raw distribution sampling performance

use aleator_core::backend::NativeBackend;
use aleator_core::distributions::{Distribution, bernoulli, beta, gamma, normal, uniform};
use aleator_core::sampling::new_rng;
use std::time::Instant;

fn profile_distribution<B: aleator_core::backend::ComputeBackend, D: Distribution<B>>(
    name: &str,
    dist: &D,
    n_samples: usize,
) {
    let mut rng = new_rng();

    // Warmup
    for _ in 0..1000 {
        let _ = dist.sample(&mut rng);
    }

    // Profile sampling
    let start = Instant::now();
    for _ in 0..n_samples {
        let _ = dist.sample(&mut rng);
    }
    let sample_time = start.elapsed();

    // Profile log_prob
    let value = dist.sample(&mut rng);
    let start = Instant::now();
    for _ in 0..n_samples {
        let _ = dist.log_prob(&value);
    }
    let log_prob_time = start.elapsed();

    let sample_rate = n_samples as f64 / sample_time.as_secs_f64();
    let log_prob_rate = n_samples as f64 / log_prob_time.as_secs_f64();

    println!("{name:<15} Sample: {sample_rate:.0} ops/sec, LogProb: {log_prob_rate:.0} ops/sec");
}

fn main() {
    println!("Distribution Sampling Performance");
    println!("================================");

    let backend = NativeBackend::<f64>::new();
    let n_samples = 1_000_000;

    println!("\nProfiling {n_samples} samples per distribution:");
    println!("{:<15} {:>20} {:>20}", "Distribution", "Sample Rate", "LogProb Rate");
    println!("{}", "-".repeat(55));

    // Profile each distribution
    profile_distribution("Normal", &normal(&backend, 0.0f64, 1.0f64), n_samples);
    profile_distribution("Beta", &beta(&backend, 2.0f64, 5.0f64), n_samples);
    profile_distribution("Gamma", &gamma(&backend, 2.0f64, 1.0f64), n_samples);
    profile_distribution("Bernoulli", &bernoulli(&backend, 0.7f64), n_samples);
    profile_distribution("Uniform", &uniform(&backend, 0.0f64, 1.0f64), n_samples);

    println!("\n✅ Distribution profiling complete!");
}
