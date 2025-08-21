//! Demonstration of graph optimization benefits.
//!
//! This example shows how graph-level optimizations improve performance
//! and reduce computation complexity.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::unwrap_used)]

use aleator_autodiff::compiler::algorithms::reverse_mode::{GraphOptimizer, OptimizerConfig};
use aleator_autodiff::compiler::shared::ir::{Constraint, GraphBuilder, OpType};

fn main() {
    println!("Graph Optimization Demo");
    println!("=======================\n");

    // Test 1: Constant Folding
    println!("Test 1: Constant Folding");
    demonstrate_constant_folding();
    println!();

    // Test 2: Algebraic Simplification
    println!("Test 2: Algebraic Simplification");
    demonstrate_algebraic_simplification();
    println!();

    // Test 3: Common Subexpression Elimination
    println!("Test 3: Common Subexpression Elimination");
    demonstrate_cse();
    println!();

    // Test 4: Strength Reduction
    println!("Test 4: Strength Reduction");
    demonstrate_strength_reduction();
    println!();

    // Test 5: Dead Code Elimination
    println!("Test 5: Dead Code Elimination");
    demonstrate_dead_code_elimination();
    println!();

    // Test 6: Complete Optimization Pipeline
    println!("Test 6: Complete Optimization Pipeline");
    demonstrate_full_optimization();
}

fn demonstrate_constant_folding() {
    let mut builder = GraphBuilder::new();

    // Build a graph with constant expressions
    // y = (2 * 3) + (4 / 2) - 1
    let two = builder.add_constant(2.0);
    let three = builder.add_constant(3.0);
    let four = builder.add_constant(4.0);
    let one = builder.add_constant(1.0);

    let mul_result = builder.add_operation(OpType::Mul, vec![two, three]);
    let div_result = builder.add_operation(OpType::Div, vec![four, two]);
    let add_result = builder.add_operation(OpType::Add, vec![mul_result, div_result]);
    let final_result = builder.add_operation(OpType::Sub, vec![add_result, one]);

    builder.mark_as_direct_output(final_result);

    let mut graph = builder.build().unwrap();
    let initial_nodes = graph.nodes.len();

    println!("  Initial graph nodes: {initial_nodes}");

    let optimizer = GraphOptimizer::new();
    let stats = optimizer.optimize(&mut graph);

    println!("  After optimization: {} nodes", graph.nodes.len());
    println!("  Constants folded: {}", stats.constants_folded);
    println!("  Expected result: (2*3) + (4/2) - 1 = 6 + 2 - 1 = 7");
}

fn demonstrate_algebraic_simplification() {
    let mut builder = GraphBuilder::new();

    // Build a graph with algebraic identities
    // y = (x * 1) + (0 + x) - (x - x) + (x / 1)
    let x = builder.add_parameter(0, Constraint::Unconstrained);
    let zero = builder.add_constant(0.0);
    let one = builder.add_constant(1.0);

    let mul_by_one = builder.add_operation(OpType::Mul, vec![x, one]);
    let add_zero = builder.add_operation(OpType::Add, vec![zero, x]);
    let sub_self = builder.add_operation(OpType::Sub, vec![x, x]);
    let div_by_one = builder.add_operation(OpType::Div, vec![x, one]);

    let term1 = builder.add_operation(OpType::Add, vec![mul_by_one, add_zero]);
    let term2 = builder.add_operation(OpType::Sub, vec![term1, sub_self]);
    let result = builder.add_operation(OpType::Add, vec![term2, div_by_one]);

    builder.mark_as_direct_output(result);

    let mut graph = builder.build().unwrap();
    let initial_nodes = graph.nodes.len();

    println!("  Initial graph nodes: {initial_nodes}");

    let optimizer = GraphOptimizer::new();
    let stats = optimizer.optimize(&mut graph);

    println!("  After optimization: {} nodes", graph.nodes.len());
    println!("  Algebraic simplifications: {}", stats.algebraic_simplifications);
    println!("  Expression simplifies to: 3*x");
}

fn demonstrate_cse() {
    let mut builder = GraphBuilder::new();

    // Build a graph with repeated subexpressions
    // y = (x + 2) * (x + 2) + sin(x + 2)
    let x = builder.add_parameter(0, Constraint::Unconstrained);
    let two = builder.add_constant(2.0);

    // Same subexpression computed multiple times
    let x_plus_2_1 = builder.add_operation(OpType::Add, vec![x, two]);
    let x_plus_2_2 = builder.add_operation(OpType::Add, vec![x, two]);
    let x_plus_2_3 = builder.add_operation(OpType::Add, vec![x, two]);

    let product = builder.add_operation(OpType::Mul, vec![x_plus_2_1, x_plus_2_2]);
    let sine = builder.add_operation(OpType::Sin, vec![x_plus_2_3]);
    let result = builder.add_operation(OpType::Add, vec![product, sine]);

    builder.mark_as_direct_output(result);

    let mut graph = builder.build().unwrap();
    let initial_nodes = graph.nodes.len();

    println!("  Initial graph nodes: {initial_nodes}");
    println!("  Contains 3 identical (x+2) computations");

    let optimizer = GraphOptimizer::new();
    let stats = optimizer.optimize(&mut graph);

    println!("  After optimization: {} nodes", graph.nodes.len());
    println!("  CSE merges: {}", stats.cse_merges);
    println!("  Now computes (x+2) only once");
}

fn demonstrate_strength_reduction() {
    let mut builder = GraphBuilder::new();

    // Build a graph with operations that can be strength-reduced
    // y = x^2 + x^0.5 + x^1
    let x = builder.add_parameter(0, Constraint::Positive);
    let two = builder.add_constant(2.0);
    let half = builder.add_constant(0.5);
    let one = builder.add_constant(1.0);

    let x_squared = builder.add_operation(OpType::Pow, vec![x, two]);
    let x_sqrt = builder.add_operation(OpType::Pow, vec![x, half]);
    let x_to_one = builder.add_operation(OpType::Pow, vec![x, one]);

    let sum1 = builder.add_operation(OpType::Add, vec![x_squared, x_sqrt]);
    let result = builder.add_operation(OpType::Add, vec![sum1, x_to_one]);

    builder.mark_as_direct_output(result);

    let mut graph = builder.build().unwrap();
    let initial_nodes = graph.nodes.len();

    println!("  Initial graph with expensive pow operations");
    println!("  Graph nodes: {initial_nodes}");

    let optimizer = GraphOptimizer::new();
    let stats = optimizer.optimize(&mut graph);

    println!("  After optimization: {} nodes", graph.nodes.len());
    println!("  Strength reductions: {}", stats.strength_reductions);
    println!("  x^2 → x*x, x^0.5 → sqrt(x), x^1 → x");
}

fn demonstrate_dead_code_elimination() {
    let mut builder = GraphBuilder::new();

    // Build a graph with unused computations
    let x = builder.add_parameter(0, Constraint::Unconstrained);
    let y = builder.add_parameter(1, Constraint::Unconstrained);
    let two = builder.add_constant(2.0);

    // These computations are not used in the output
    let _unused1 = builder.add_operation(OpType::Mul, vec![x, y]);
    let _unused2 = builder.add_operation(OpType::Sin, vec![x]);
    let _unused3 = builder.add_operation(OpType::Exp, vec![y]);

    // Only this computation matters
    let result = builder.add_operation(OpType::Add, vec![x, two]);

    builder.mark_as_direct_output(result);

    let mut graph = builder.build().unwrap();
    let initial_nodes = graph.nodes.len();

    println!("  Initial graph with 3 unused computations");
    println!("  Graph nodes: {initial_nodes}");

    let optimizer = GraphOptimizer::new();
    let stats = optimizer.optimize(&mut graph);

    println!("  After optimization: {} nodes", graph.nodes.len());
    println!("  Dead nodes removed: {}", stats.dead_nodes_removed);
    println!("  Only nodes contributing to output remain");
}

fn demonstrate_full_optimization() {
    let mut builder = GraphBuilder::new();

    // Build a complex graph that benefits from multiple optimizations
    // y = ((x * 1) + 0)^2 + sin(x * 1) + cos(0 + x) + (2 * 3)
    let x = builder.add_parameter(0, Constraint::Unconstrained);
    let zero = builder.add_constant(0.0);
    let one = builder.add_constant(1.0);
    let two = builder.add_constant(2.0);
    let three = builder.add_constant(3.0);

    // Algebraic simplifications: x * 1 → x
    let x_times_one_1 = builder.add_operation(OpType::Mul, vec![x, one]);
    let x_times_one_2 = builder.add_operation(OpType::Mul, vec![x, one]);

    // Algebraic simplifications: x + 0 → x
    let x_plus_zero = builder.add_operation(OpType::Add, vec![x_times_one_1, zero]);
    let zero_plus_x = builder.add_operation(OpType::Add, vec![zero, x]);

    // Strength reduction: x^2 → x*x
    let x_squared = builder.add_operation(OpType::Pow, vec![x_plus_zero, two]);

    // Trigonometric functions
    let sin_x = builder.add_operation(OpType::Sin, vec![x_times_one_2]);
    let cos_x = builder.add_operation(OpType::Cos, vec![zero_plus_x]);

    // Constant folding: 2 * 3 → 6
    let constant_term = builder.add_operation(OpType::Mul, vec![two, three]);

    // Combine all terms
    let sum1 = builder.add_operation(OpType::Add, vec![x_squared, sin_x]);
    let sum2 = builder.add_operation(OpType::Add, vec![sum1, cos_x]);
    let result = builder.add_operation(OpType::Add, vec![sum2, constant_term]);

    builder.mark_as_direct_output(result);

    let graph = builder.build().unwrap();
    let initial_nodes = graph.nodes.len();

    println!("  Initial complex graph");
    println!("  Graph nodes: {initial_nodes}");

    // Test with different optimization levels
    println!("\n  With minimal optimization:");
    let mut graph_minimal = graph.clone();
    let optimizer_minimal = GraphOptimizer::with_config(OptimizerConfig::minimal());
    let stats_minimal = optimizer_minimal.optimize(&mut graph_minimal);
    println!("    Final nodes: {}", graph_minimal.nodes.len());
    println!("    Total optimizations: {}", stats_minimal.total_optimizations());

    println!("\n  With aggressive optimization:");
    let mut graph_aggressive = graph;
    let optimizer_aggressive = GraphOptimizer::with_config(OptimizerConfig::aggressive());
    let stats_aggressive = optimizer_aggressive.optimize(&mut graph_aggressive);
    println!("    Final nodes: {}", graph_aggressive.nodes.len());
    println!("    Total optimizations: {}", stats_aggressive.total_optimizations());
    println!("    - Constant folding: {}", stats_aggressive.constants_folded);
    println!("    - Dead code elimination: {}", stats_aggressive.dead_nodes_removed);
    println!("    - CSE merges: {}", stats_aggressive.cse_merges);
    println!(
        "    - Algebraic simplifications: {}",
        stats_aggressive.algebraic_simplifications
    );
    println!("    - Strength reductions: {}", stats_aggressive.strength_reductions);

    #[allow(clippy::arithmetic_side_effects)] // Safe: calculating percentage
    let reduction = ((initial_nodes - graph_aggressive.nodes.len()) as f64 / initial_nodes as f64) * 100.0;
    println!("\n  Graph size reduction: {reduction:.1}%");
}
