//! Test to compare `NUTSAutodiffAdapter` vs raw compiled function

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator_autodiff::{
    GradientContext,
    api::Normal,
    compiler::{DifferentiationAlgorithm, ReverseModeAlgorithm, ReverseModeConfig},
};
use aleator_core::{ContextError, Program, auto};
use aleator_linalg::ParameterVector;
use aleator_nuts::{
    LogProbabilityModel,
    integration::{NUTSAutodiffAdapter, program_recorder::record_program_to_graph},
};

/// Simple N(0,1) program
#[derive(Clone)]
struct SimpleNormal;

impl Program<GradientContext> for SimpleNormal {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        let dist = Normal::new(0.0, 1.0);
        let _x = ctx.sample(auto(), &dist)?;
        Ok(())
    }
}

fn main() {
    println!("=== Comparing NUTSAutodiffAdapter vs Raw Compiled Function ===");

    let program = SimpleNormal;

    // Create adapter
    let adapter = NUTSAutodiffAdapter::new(program.clone(), 1);

    // Also compile raw function
    let graph = record_program_to_graph(&program).expect("Failed to create graph");
    let config = ReverseModeConfig::default();
    let mut algorithm = ReverseModeAlgorithm::new(config);
    let compiled = algorithm.compile(graph).expect("Failed to compile");

    println!("Testing both approaches at different parameter values...\n");

    let test_points = vec![0.0, 0.1, 0.5, 1.0, -0.5, -1.0, 2.0, -2.0];

    for x in test_points {
        let params = ParameterVector::from_slice(&[x]);

        // Get results from adapter
        let (adapter_log_p, adapter_grad) = adapter.log_prob_and_gradient(&params).expect("Adapter failed");

        // Get results from raw compiled function
        let (compiled_log_p, compiled_grad_vec) = compiled.compute(&[x]);

        // Compare log probabilities
        let log_p_diff = (adapter_log_p - compiled_log_p).abs();
        let log_p_ok = log_p_diff < 1e-14;

        // Compare gradients
        let grad_diff = (adapter_grad.as_slice()[0] - compiled_grad_vec[0]).abs();
        let grad_ok = grad_diff < 1e-14;

        println!("x = {x:6.2}:");
        println!(
            "  Log prob:  adapter = {:12.8}, compiled = {:12.8}, diff = {:.2e} {}",
            adapter_log_p,
            compiled_log_p,
            log_p_diff,
            if log_p_ok { "✅" } else { "❌" }
        );
        println!(
            "  Gradient:  adapter = {:12.8}, compiled = {:12.8}, diff = {:.2e} {}",
            adapter_grad.as_slice()[0],
            compiled_grad_vec[0],
            grad_diff,
            if grad_ok { "✅" } else { "❌" }
        );

        if !log_p_ok || !grad_ok {
            println!("  ⚠️  MISMATCH DETECTED!");
        }
        println!();
    }

    println!("=== Summary ===");
    println!("If all results show ✅, then NUTSAutodiffAdapter is calling the compiled function correctly.");
    println!("If there are ❌, then there's an interface bug in the adapter.");
}
