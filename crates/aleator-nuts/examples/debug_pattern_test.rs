//! Test to debug `ComputationPattern` assignment and gradient flow

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator_autodiff::{GradientContext, api::Normal};
use aleator_core::{ContextError, Program, auto};
use aleator_nuts::integration::program_recorder::record_program_to_graph;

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
    println!("=== Debugging ComputationPattern Assignment ===");

    let program = SimpleNormal;
    match record_program_to_graph(&program) {
        Ok(graph) => {
            println!("✅ Graph created successfully");
            println!("Number of parameters: {}", graph.num_parameters);
            println!("Number of nodes: {}", graph.nodes.len());

            // Print the computation pattern
            match &graph.pattern {
                aleator_autodiff::compiler::shared::ir::ComputationPattern::DirectOutput { output_node } => {
                    println!("❌ Pattern: DirectOutput {{ output_node: {output_node:?} }}");
                    println!("   This means include_jacobian = false!");
                }
                aleator_autodiff::compiler::shared::ir::ComputationPattern::LogProbAccumulation { log_pdf_terms } => {
                    println!("✅ Pattern: LogProbAccumulation {{ log_pdf_terms: {log_pdf_terms:?} }}");
                    println!("   This means include_jacobian = true");
                }
            }

            // Print all nodes to understand the graph structure
            println!("\n=== Graph Structure ===");
            for (node_id, node) in &graph.nodes {
                match node {
                    aleator_autodiff::compiler::shared::ir::Node::Parameter { index, constraint } => {
                        println!("Parameter {node_id:?}: index={index}, constraint={constraint:?}");
                    }
                    aleator_autodiff::compiler::shared::ir::Node::Constant(val) => {
                        println!("Constant {node_id:?}: value={val}");
                    }
                    aleator_autodiff::compiler::shared::ir::Node::Operation { op, inputs } => {
                        println!("Operation {node_id:?}: op={op:?}, inputs={inputs:?}");
                    }
                }
            }

            // Now compile and test the actual gradient computation
            println!("\n=== Testing Compiled Gradient Function ===");

            use aleator_autodiff::compiler::{DifferentiationAlgorithm, ReverseModeAlgorithm, ReverseModeConfig};
            let config = ReverseModeConfig::default();
            let mut algorithm = ReverseModeAlgorithm::new(config);

            match algorithm.compile(graph) {
                Ok(compiled) => {
                    println!("✅ Compilation successful");

                    // Test at x=0 (should be log_p=-0.91894, grad=0)
                    let params = [0.0];
                    let (log_p, grads) = compiled.compute(&params);
                    let expected_log_p = -0.5 * (2.0 * std::f64::consts::PI).ln(); // -0.91894
                    let expected_grad = 0.0;

                    println!("At x=0.0:");
                    println!("  log_p = {log_p:.6} (expected {expected_log_p:.6})");
                    println!("  grad  = {:.6} (expected {:.6})", grads[0], expected_grad);

                    if (log_p - expected_log_p).abs() > 1e-10 {
                        println!("  ❌ Log prob ERROR: {:.2e}", (log_p - expected_log_p).abs());
                    } else {
                        println!("  ✅ Log prob correct");
                    }

                    if (grads[0] - expected_grad).abs() > 1e-10 {
                        println!("  ❌ Gradient ERROR: {:.2e}", (grads[0] - expected_grad).abs());
                    } else {
                        println!("  ✅ Gradient correct");
                    }

                    // Test at x=1 (should be log_p=-1.41894, grad=-1)
                    let params = [1.0];
                    let (log_p, grads) = compiled.compute(&params);
                    let expected_log_p = (-0.5f64).mul_add((2.0 * std::f64::consts::PI).ln(), -0.5); // -1.41894
                    let expected_grad = -1.0;

                    println!("\nAt x=1.0:");
                    println!("  log_p = {log_p:.6} (expected {expected_log_p:.6})");
                    println!("  grad  = {:.6} (expected {:.6})", grads[0], expected_grad);

                    if (log_p - expected_log_p).abs() > 1e-10 {
                        println!("  ❌ Log prob ERROR: {:.2e}", (log_p - expected_log_p).abs());
                    } else {
                        println!("  ✅ Log prob correct");
                    }

                    if (grads[0] - expected_grad).abs() > 1e-10 {
                        println!("  ❌ Gradient ERROR: {:.2e}", (grads[0] - expected_grad).abs());
                    } else {
                        println!("  ✅ Gradient correct");
                    }
                }
                Err(e) => {
                    println!("❌ Compilation failed: {e}");
                }
            }
        }
        Err(e) => {
            println!("❌ Failed to create graph: {e}");
        }
    }
}
