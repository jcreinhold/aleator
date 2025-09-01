//! Direct test of RAM algorithm without MCMC infrastructure.
//!
//! This test directly exercises the RAM algorithm to isolate issues.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

// We need to import through the mcmc module since ram isn't directly public
use aleator_distributions::sampling::new_rng_seeded;
use aleator_math::{ParameterVector, ParameterVectorView};
use aleator_ram::prelude::*;

/// Simple 2D Gaussian target: -0.5 * (x^2 + y^2)
fn log_target(params: &[f64]) -> f64 {
    -0.5 * params.iter().map(|&x| x * x).sum::<f64>()
}

#[test]
fn test_ram_direct() {
    println!("=== Direct RAM Algorithm Test ===");

    let dim = 2;
    let mut rng = new_rng_seeded(42);

    // Test different initial step sizes
    for &step_size in &[0.01, 0.1, 0.5, 1.0, 2.38] {
        println!("\n--- Initial step_size: {step_size:.2} ---");

        let mut ram = RobustAdaptiveMetropolis::new(dim, step_size, None).unwrap();

        // Start at origin
        let mut current = ParameterVector::from_slice(&[0.0, 0.0]);
        let mut current_log_prob = log_target(current.as_slice());

        let mut accepted = 0;
        let n_iter = 1000;

        for i in 0..n_iter {
            let current_view = ParameterVectorView::new(&current);
            let proposed = ram.propose(&current_view, &mut rng).unwrap();
            let proposed_log_prob = log_target(proposed.as_slice());

            // Metropolis-Hastings acceptance
            let log_alpha = proposed_log_prob - current_log_prob;
            let accept = log_alpha >= 0.0 || rng.f64() < log_alpha.exp();

            if accept {
                current = proposed.clone();
                current_log_prob = proposed_log_prob;
                accepted += 1;
            }

            // Adapt
            let current_view_adapt = ParameterVectorView::new(&current);
            let proposed_view = ParameterVectorView::new(&proposed);
            ram.adapt(&current_view_adapt, &proposed_view, accept);

            // Print diagnostics every 100 iterations
            if (i + 1) % 100 == 0 {
                let acc_rate = f64::from(accepted) / f64::from(i + 1);
                println!("  Iteration {}: acceptance_rate={:.3}", i + 1, acc_rate);
            }
        }

        let final_acc_rate = f64::from(accepted) / f64::from(n_iter);
        println!("Final acceptance rate: {final_acc_rate:.3} (target: 0.234)");

        if final_acc_rate < 0.1 {
            println!("❌ Acceptance rate too low!");
        } else if final_acc_rate > 0.4 {
            println!("❌ Acceptance rate too high!");
        } else {
            println!("✅ Acceptance rate reasonable");
        }
    }
}
