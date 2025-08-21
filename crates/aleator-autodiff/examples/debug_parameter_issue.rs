//! Debug example to investigate parameter node issues
//! Example code - panics are acceptable for demonstration purposes
#![allow(clippy::expect_used)]

use aleator_autodiff::compiler::algorithms::DifferentiationAlgorithm;
use aleator_autodiff::compiler::algorithms::reverse_mode::{ReverseModeAlgorithm, ReverseModeConfig};
use aleator_autodiff::compiler::shared::ir::{Constraint, GraphBuilder, OpType};

fn main() {
    // First test: Simple parameter + constant
    println!("=== Test 1: Simple parameter + constant ===");
    let mut builder = GraphBuilder::new();
    let x_node = builder.add_parameter(0, Constraint::Unconstrained);
    let two = builder.add_constant(2.0);
    let result = builder.add_operation(OpType::Add, vec![x_node, two]);
    builder.mark_as_direct_output(result);

    let graph = builder.build().expect("Failed to build graph");

    println!("Graph has {} parameters", graph.num_parameters);
    println!("Graph has {} nodes", graph.nodes.len());
    for (id, node) in &graph.nodes {
        println!("  Node {id:?}: {node:?}");
    }

    let config = ReverseModeConfig::default();
    let mut slice = ReverseModeAlgorithm::new(config);
    let compiled = slice.compile(graph).expect("Failed to compile");

    let params = vec![1.0];
    let (value, gradients) = compiled.compute(&params);
    println!("Value: {value}, Gradient: {gradients:?}");

    // Second test: Reproduce the cancellation error test structure
    println!("\n=== Test 2: Cancellation error structure ===");
    let mut builder = GraphBuilder::new();
    let x = 1e8;
    let epsilon = 1e-8;

    let x_node = builder.add_parameter(0, Constraint::Unconstrained);
    let eps_const = builder.add_constant(epsilon);

    // Compute (x + ε)² - x²
    let x_plus_eps = builder.add_operation(OpType::Add, vec![x_node, eps_const]);
    let square1 = builder.add_operation(OpType::Mul, vec![x_plus_eps, x_plus_eps]);
    let square2 = builder.add_operation(OpType::Mul, vec![x_node, x_node]);
    let diff = builder.add_operation(OpType::Sub, vec![square1, square2]);

    builder.mark_as_direct_output(diff);

    let graph = builder.build().expect("Failed to build graph");

    println!("Graph has {} parameters", graph.num_parameters);
    println!("Graph has {} nodes", graph.nodes.len());
    for (id, node) in &graph.nodes {
        println!("  Node {id:?}: {node:?}");
    }

    let config = ReverseModeConfig::default();
    let mut slice = ReverseModeAlgorithm::new(config);

    println!("Attempting to compile...");
    match slice.compile(graph) {
        Ok(compiled) => {
            let params = vec![x];
            let (value, gradients) = compiled.compute(&params);
            println!("Success! Value: {value}, Gradient: {gradients:?}");
        }
        Err(e) => {
            println!("Compilation failed: {e:?}");
        }
    }
}
