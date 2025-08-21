//! Test if optimizer removes parameter nodes
//! Example code - panics are acceptable for demonstration purposes
#![allow(clippy::expect_used)]

use aleator_autodiff::compiler::algorithms::reverse_mode::GraphOptimizer;
use aleator_autodiff::compiler::shared::ir::{Constraint, GraphBuilder, OpType};

fn main() {
    // Build the exact same graph as the failing test
    let mut builder = GraphBuilder::new();
    let x_node = builder.add_parameter(0, Constraint::Unconstrained);
    let eps_const = builder.add_constant(1e-8);

    // Compute (x + ε)² - x²
    let x_plus_eps = builder.add_operation(OpType::Add, vec![x_node, eps_const]);
    let square1 = builder.add_operation(OpType::Mul, vec![x_plus_eps, x_plus_eps]);
    let square2 = builder.add_operation(OpType::Mul, vec![x_node, x_node]);
    let diff = builder.add_operation(OpType::Sub, vec![square1, square2]);

    // Mark as output
    builder.mark_as_direct_output(diff);

    let mut graph = builder.build().expect("Failed to build graph");

    println!("Before optimization:");
    println!("  Parameters: {:?}", graph.parameters().collect::<Vec<_>>());
    println!(
        "  Has NodeId(0)? {}",
        graph
            .nodes
            .contains_key(&aleator_autodiff::compiler::shared::ir::NodeId(0))
    );

    // Apply optimization
    let optimizer = GraphOptimizer::new();
    let stats = optimizer.optimize(&mut graph);

    println!("\nAfter optimization:");
    println!("  Stats: {stats:?}");
    println!("  Parameters: {:?}", graph.parameters().collect::<Vec<_>>());
    println!(
        "  Has NodeId(0)? {}",
        graph
            .nodes
            .contains_key(&aleator_autodiff::compiler::shared::ir::NodeId(0))
    );

    // Check the actual node
    if let Some(node) = graph.nodes.get(&aleator_autodiff::compiler::shared::ir::NodeId(0)) {
        println!("  NodeId(0) is: {node:?}");
    } else {
        println!("  NodeId(0) is MISSING!");
    }
}
