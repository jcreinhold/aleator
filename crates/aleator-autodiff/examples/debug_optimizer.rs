//! Debug the optimizer issue with parameter elimination
//! Example code - panics are acceptable for demonstration purposes
#![allow(clippy::expect_used)]
#![allow(clippy::no_effect_underscore_binding)] // _x is for documentation

use aleator_autodiff::compiler::algorithms::reverse_mode::GraphOptimizer;
use aleator_autodiff::compiler::shared::ir::{Constraint, GraphBuilder, OpType};

fn main() {
    let _x = 1e8; // Value for testing, not used directly in graph construction
    let epsilon = 1e-8;

    let mut builder = GraphBuilder::new();
    let x_node = builder.add_parameter(0, Constraint::Unconstrained);
    let eps_const = builder.add_constant(epsilon);

    // Compute (x + ε)² - x²
    let x_plus_eps = builder.add_operation(OpType::Add, vec![x_node, eps_const]);
    let square1 = builder.add_operation(OpType::Mul, vec![x_plus_eps, x_plus_eps]);
    let square2 = builder.add_operation(OpType::Mul, vec![x_node, x_node]);
    let diff = builder.add_operation(OpType::Sub, vec![square1, square2]);

    builder.mark_as_direct_output(diff);

    let mut graph = builder.build().expect("Failed to build graph");

    println!("=== Before optimization ===");
    println!("Graph has {} parameters", graph.num_parameters);
    println!("Graph has {} nodes", graph.nodes.len());
    for (id, node) in &graph.nodes {
        println!("  Node {id:?}: {node:?}");
    }

    println!("\nDependencies:");
    for (id, deps) in &graph.dependencies {
        println!("  {id:?} depends on {deps:?}");
    }

    println!("\nRequired nodes:");
    let required = graph.required_nodes();
    println!("  {required:?}");
    println!(
        "  Is NodeId(0) required? {}",
        required.contains(&aleator_autodiff::compiler::shared::ir::NodeId(0))
    );

    // Now apply optimization
    let optimizer = GraphOptimizer::new();
    let stats = optimizer.optimize(&mut graph);

    println!("\n=== After optimization ===");
    println!("Optimization stats: {stats:?}");
    println!("Graph has {} parameters", graph.num_parameters);
    println!("Graph has {} nodes", graph.nodes.len());
    for (id, node) in &graph.nodes {
        println!("  Node {id:?}: {node:?}");
    }
}
