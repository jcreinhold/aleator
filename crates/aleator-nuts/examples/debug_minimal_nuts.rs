//! Minimal test to debug NUTS sampler basic behavior

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator_autodiff::{GradientContext, api::Normal};
use aleator_core::{ContextError, Program, auto};
use aleator_nuts::{LogProbabilityModel, integration::NUTSAutodiffAdapter};

/// Simplest possible program: just N(0,1)
#[derive(Clone)]
struct MinimalProgram;

impl Program<GradientContext> for MinimalProgram {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        let dist = Normal::new(0.0, 1.0);
        let _x = ctx.sample(auto(), &dist)?;
        Ok(())
    }
}

fn main() {
    // Create adapter
    let program = MinimalProgram;
    let adapter = NUTSAutodiffAdapter::new(program, 1);

    // Manual gradient check at specific points
    println!("=== Manual Gradient Verification ===");

    let test_points = vec![0.0, 0.1, 0.5, 1.0, -0.5, -1.0];
    for x in test_points {
        let params = aleator_linalg::ParameterVector::from_slice(&[x]);
        match adapter.log_prob_and_gradient(&params) {
            Ok((log_p, grad)) => {
                let expected_log_p = (-0.5f64).mul_add((2.0 * std::f64::consts::PI).ln(), -(0.5 * x * x));
                let expected_grad = -x;

                println!(
                    "x={:6.2}: log_p={:8.5} (expected {:8.5}) | grad={:8.5} (expected {:8.5})",
                    x,
                    log_p,
                    expected_log_p,
                    grad.as_slice()[0],
                    expected_grad
                );

                if (log_p - expected_log_p).abs() > 1e-10 {
                    println!("  ❌ Log prob error: {:.2e}", (log_p - expected_log_p).abs());
                }
                if (grad.as_slice()[0] - expected_grad).abs() > 1e-10 {
                    println!(
                        "  ❌ Gradient error: {:.2e}",
                        (grad.as_slice()[0] - expected_grad).abs()
                    );
                }
            }
            Err(e) => println!("x={x:6.2}: ERROR: {e}"),
        }
    }

    println!("\n=== NUTS Sampling Test ===");

    // Test basic NUTS run
    let initial_pos = aleator_linalg::ParameterVector::from_slice(&[0.0]);
    let config = aleator_nuts::NutsConfig::default();

    match adapter.sample(initial_pos, 100, 1000, config) {
        Ok(results) => {
            let samples = results.samples();
            if samples.is_empty() {
                println!("❌ No samples returned");
                return;
            }

            // Compute basic statistics
            let values: Vec<f64> = samples.iter().map(|s| s.as_slice()[0]).collect();
            let mean = values.iter().sum::<f64>() / values.len() as f64;
            let variance = values.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / values.len() as f64;
            let std_dev = variance.sqrt();

            println!("Samples: {}", samples.len());
            println!("Mean: {mean:.6} (expected: 0.0)");
            println!("Std:  {std_dev:.6} (expected: 1.0)");

            // Check diagnostics
            let diagnostics = results.diagnostics();
            println!("Accept rate: {:.1}%", diagnostics.mean_accept_stat * 100.0);
            println!("Divergences: {}", diagnostics.n_divergent);
            println!("Mean tree depth: {:.1}", diagnostics.mean_tree_depth);

            if diagnostics.n_divergent > 0 {
                println!("❌ {} divergences detected", diagnostics.n_divergent);
            }

            if (mean.abs()) > 0.1 {
                println!("❌ Mean bias too large: {:.3}", mean.abs());
            }

            if (std_dev - 1.0).abs() > 0.15 {
                println!("❌ Standard deviation error too large: {:.3}", (std_dev - 1.0).abs());
            }
        }
        Err(e) => println!("❌ Sampling failed: {e}"),
    }
}
