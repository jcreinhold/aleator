//! Debug topological order issue
//! Example code - panics are acceptable for demonstration purposes
#![allow(clippy::expect_used)]

use aleator_autodiff::compiler::shared::ir::{Constraint, GraphBuilder, OpType};

fn main() {
    let mut builder = GraphBuilder::new();
    let x_node = builder.add_parameter(0, Constraint::Unconstrained);
    let eps_const = builder.add_constant(1e-8);

    println!("x_node: {x_node:?}");
    println!("eps_const: {eps_const:?}");

    // Compute (x + ε)² - x²
    let x_plus_eps = builder.add_operation(OpType::Add, vec![x_node, eps_const]);
    println!("x_plus_eps: {x_plus_eps:?}");

    let square1 = builder.add_operation(OpType::Mul, vec![x_plus_eps, x_plus_eps]);
    println!("square1: {square1:?}");

    let square2 = builder.add_operation(OpType::Mul, vec![x_node, x_node]);
    println!("square2: {square2:?}");

    let diff = builder.add_operation(OpType::Sub, vec![square1, square2]);
    println!("diff: {diff:?}");

    builder.mark_as_direct_output(diff);

    let graph = builder.build().expect("Failed to build graph");

    println!("\nNodes in graph:");
    for (id, node) in &graph.nodes {
        println!("  {id:?}: {node:?}");
    }

    println!("\nTopological order:");
    let order = graph.topological_order().expect("Failed to get topological order");
    for id in &order {
        println!("  {id:?}");
    }
}
