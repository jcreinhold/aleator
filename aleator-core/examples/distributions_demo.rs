//! Example demonstrating the use of distributions with the unified backend.

#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_possible_truncation)]

use aleator_core::backend::NativeBackend;
use aleator_core::backend::TensorOps;
use aleator_core::distributions::{Distribution, bernoulli, beta, categorical, gamma, normal, uniform};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

fn main() {
    // Create a backend - in this case, the native Rust backend
    let backend = NativeBackend::<f64>::new();

    // Create a reproducible RNG
    let mut rng = ChaCha8Rng::seed_from_u64(42);

    println!("=== V2 Distribution Examples ===\n");

    // Normal distribution
    println!("Normal Distribution (mean=100, std=15):");
    let response_time_dist = normal(&backend, 100.0, 15.0);
    for i in 0..5 {
        let sample = response_time_dist.sample(&mut rng);
        println!("  Sample {}: {:.2} ms", i + 1, sample.as_scalar());
    }
    println!();

    // Uniform distribution
    println!("Uniform Distribution [0, 1):");
    let load_balancer_weight = uniform(&backend, 0.0, 1.0);
    for i in 0..5 {
        let weight = load_balancer_weight.sample(&mut rng);
        println!("  Weight {}: {:.4}", i + 1, weight.as_scalar());
    }
    println!();

    // Beta distribution
    println!("Beta Distribution (α=2, β=5) - Success rates:");
    let success_rate_dist = beta(&backend, 2.0, 5.0);
    for i in 0..5 {
        let rate = success_rate_dist.sample(&mut rng);
        println!("  Rate {}: {:.2}%", i + 1, rate.as_scalar() * 100.0);
    }
    println!();

    // Gamma distribution
    println!("Gamma Distribution (shape=2, rate=0.5) - Wait times:");
    let wait_time_dist = gamma(&backend, 2.0, 0.5);
    for i in 0..5 {
        let time = wait_time_dist.sample(&mut rng);
        println!("  Wait time {}: {:.2} seconds", i + 1, time.as_scalar());
    }
    println!();

    // Bernoulli distribution
    println!("Bernoulli Distribution (p=0.7) - Success/Failure:");
    let coin_flip = bernoulli(&backend, 0.7);
    let outcomes: Vec<_> = (0..10)
        .map(|_| {
            let outcome = coin_flip.sample(&mut rng);
            if (outcome.as_scalar() - 1.0).abs() < f64::EPSILON {
                "✓"
            } else {
                "✗"
            }
        })
        .collect();
    println!("  Outcomes: {}", outcomes.join(" "));
    println!();

    // Categorical distribution
    println!("Categorical Distribution - Server selection:");
    let server_probs = vec![0.5, 0.3, 0.15, 0.05]; // 4 servers with different capacities
    let server_selector = categorical(&backend, &server_probs);
    let mut server_counts = [0; 4];
    for _ in 0..100 {
        let server = server_selector.sample(&mut rng).as_scalar() as usize;
        server_counts[server] += 1;
    }
    println!("  Server distribution (100 requests):");
    for (i, count) in server_counts.iter().enumerate() {
        println!("    Server {}: {} requests", i + 1, count);
    }
    println!();

    // Demonstrating log probability calculations
    println!("Log Probability Examples:");
    let std_normal = normal(&backend, 0.0, 1.0);
    let zero = backend.scalar(0.0);
    let one = backend.scalar(1.0);

    println!(
        "  Standard Normal log_prob(0) = {:.6}",
        std_normal.log_prob(&zero).as_scalar()
    );
    println!(
        "  Standard Normal log_prob(1) = {:.6}",
        std_normal.log_prob(&one).as_scalar()
    );

    let fair_coin = bernoulli(&backend, 0.5);
    println!(
        "  Fair coin log_prob(heads) = {:.6}",
        fair_coin.log_prob(&one).as_scalar()
    );
    println!(
        "  Fair coin log_prob(tails) = {:.6}",
        fair_coin.log_prob(&zero).as_scalar()
    );
}
