#!/usr/bin/env rust-script
//! Test the new natural Value interface
//!
//! This demonstrates the improved UX where mathematical operations
//! can be used naturally without explicit context passing.

#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::no_effect_underscore_binding)]

use aleator_autodiff::{GradientContext, api::Value, api::distributions::normal};
use aleator_core::{ContextError, Program};

#[derive(Clone)]
struct GaussianModel {
    observation: f64,
}

impl Program<GradientContext> for GaussianModel {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        // Sample parameters using the natural interface
        let log_sigma = ctx.sample("log_sigma", &normal(0.0, 1.0))?;
        let mu = ctx.sample("mu", &normal(0.0, 1.0))?;

        // Natural mathematical expressions - no more `_ctx(ctx)?` noise!
        let sigma = log_sigma.exp(); // Instead of: log_sigma.exp_ctx(ctx)?
        let sigma_squared = sigma * sigma; // Natural operators work!

        // Complex mathematical expressions work naturally
        let precision = sigma_squared.recip(); // 1 / σ²
        let diff = mu - Value::immediate(self.observation);
        let _mahalanobis = diff * diff * precision;

        // Even trigonometric functions work naturally
        let _phase = (mu * Value::immediate(std::f64::consts::PI)).sin();

        // Observe with transformed values
        ctx.observe("obs", &normal(mu, sigma), self.observation)?;

        println!("✓ Natural interface working!");
        println!("  sigma = exp(log_sigma) computed naturally");
        println!("  sigma² = sigma * sigma using operator overloading");
        println!("  precision = 1/σ² using .recip() method");
        println!("  mahalanobis distance computed with natural operators");
        println!("  trigonometric phase = sin(μπ) works naturally");

        Ok(())
    }
}

fn main() {
    println!("Testing the new natural Value interface...\n");

    let model = GaussianModel { observation: 1.5 };
    let mut ctx = GradientContext::new_recording();

    // Test the recording functionality
    match ctx.record_program(|ctx| model.run(ctx)) {
        Ok(_) => {
            println!("\n✓ Recording mode succeeded!");

            // Build the graph to verify it was constructed correctly
            match ctx.build_graph() {
                Ok(graph) => {
                    println!("✓ Graph built successfully with {} parameters", graph.num_parameters);
                    println!("✓ Graph has {} nodes total", graph.nodes.len());
                }
                Err(e) => println!("✗ Graph building failed: {e}"),
            }
        }
        Err(e) => println!("✗ Recording failed: {e}"),
    }

    println!("\n🎉 Natural interface test completed!");
    println!("The new API allows writing mathematical expressions");
    println!("in natural Rust syntax without explicit context passing!");
}
