//! Example code - panics are acceptable for demonstration purposes
#![allow(clippy::expect_used)]

use aleator_autodiff::compiler::algorithms::DifferentiationAlgorithm;
use aleator_autodiff::compiler::algorithms::reverse_mode::{ReverseModeAlgorithm, ReverseModeConfig};
use aleator_autodiff::compiler::shared::ir::{Constraint, GraphBuilder, OpType};

fn main() {
    // Build a simple graph: y = 2*x
    let mut builder = GraphBuilder::new();
    let x = builder.add_parameter(0, Constraint::Unconstrained);
    let two = builder.add_constant(2.0);
    let y = builder.add_operation(OpType::Mul, vec![x, two]);
    builder.mark_as_direct_output(y);

    let graph = builder.build().expect("Failed to build graph");

    // Compile it
    let config = ReverseModeConfig::default();
    let mut slice = ReverseModeAlgorithm::new(config);
    let compiled = slice.compile(graph).expect("Failed to compile");

    // Test with x = 3.0
    let params = vec![3.0];
    let (value, gradients) = slice.execute(&compiled, &params).expect("Failed to execute");

    println!("f(3) = {value}");
    println!("f'(3) = {gradients:?}");

    // For y = 2*x, we expect:
    // - value = 6.0 (2 * 3)
    // - gradient = 2.0 (derivative of 2x is 2)

    assert!((value - 6.0).abs() < 1e-10, "Expected value 6.0, got {value}");

    let gradient = gradients.first().copied().unwrap_or(0.0);
    assert!((gradient - 2.0).abs() < 1e-10, "Expected gradient 2.0, got {gradient}");

    println!("✓ Compiler test passed!");
}
