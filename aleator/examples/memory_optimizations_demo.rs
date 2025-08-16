//! Demonstration of memory allocation optimizations.
//!
//! This example shows how the enhanced `GraphBuilder` with pre-allocation
//! and `StackSlotPool` reduce allocation overhead in the autodiff compiler.

#![allow(clippy::unwrap_used)]

use aleator::autodiff::compiler::config::CompilerConfig;
use aleator::autodiff::compiler::graphs::{Constraint, GraphBuilder, ModelComplexity, NodeId, OpType};
use aleator::autodiff::compiler::jit::CraneliftGraphCompiler;
use std::time::Instant;

fn main() {
    println!("Memory Optimization Demonstration");
    println!("==================================\n");

    // Compare standard vs optimized graph building
    compare_graph_building();

    // Demonstrate stack slot pooling
    demonstrate_slot_pooling();
}

fn compare_graph_building() {
    println!("1. Graph Building Comparison");
    println!("----------------------------");

    let num_params = 100;
    let num_iterations = 100;

    // Graph builder without pre-allocation (baseline)
    let start = Instant::now();
    for _ in 0..num_iterations {
        let mut builder = GraphBuilder::with_capacity(0, 0); // No pre-allocation
        build_hierarchical_model(&mut builder, num_params);
        let _ = builder.build().unwrap();
    }
    let standard_time = start.elapsed();

    // Graph builder with pre-allocation hints
    let start = Instant::now();
    for _ in 0..num_iterations {
        let mut builder = GraphBuilder::with_hints(num_params, ModelComplexity::Hierarchical);
        build_hierarchical_model(&mut builder, num_params);
        let _ = builder.build().unwrap();
    }
    let optimized_time = start.elapsed();

    println!("  Without pre-allocation: {standard_time:?}");
    println!("  With pre-allocation:    {optimized_time:?}");
    println!(
        "  Speedup:           {:.2}x",
        standard_time.as_nanos() as f64 / optimized_time.as_nanos().max(1) as f64
    );
    println!();
}

fn build_hierarchical_model(builder: &mut GraphBuilder, num_params: usize) {
    // Add parameters
    for i in 0..num_params {
        builder.add_parameter(i, Constraint::Positive);
    }

    // Add hyperpriors
    for i in 0..num_params / 10 {
        let mu = builder.constant(0.0);
        let sigma = builder.constant(1.0);
        let param = NodeId(i);
        builder.operation(&OpType::NormalPriorLogPdf, &[param, mu, sigma]);
    }

    // Add likelihood terms
    for i in 0..num_params {
        let param = NodeId(i);
        let observed = builder.constant(1.0);
        builder.operation(&OpType::NormalLogPdf { observed: 0.0 }, &[param, observed]);
    }
}

fn demonstrate_slot_pooling() {
    println!("2. Stack Slot Pooling");
    println!("---------------------");

    // Create graphs with many transforms
    let mut graphs = Vec::new();
    for size in [10, 50, 100] {
        let mut builder = GraphBuilder::with_hints(size, ModelComplexity::Simple);

        // All parameters need transforms
        for i in 0..size {
            builder.add_parameter(
                i,
                if i % 2 == 0 {
                    Constraint::Positive
                } else {
                    Constraint::UnitInterval
                },
            );
        }

        // Add some operations
        if size >= 2 {
            let p0 = NodeId(0);
            let p1 = NodeId(1);
            let sum = builder.operation(&OpType::Add, &[p0, p1]);
            builder.set_direct_output(sum);
        }

        graphs.push((size, builder.build().unwrap()));
    }

    // Compile with native transforms (uses stack slot pool)
    let config = CompilerConfig::fast();

    println!("  Compiling models with stack slot pooling:");
    for (size, graph) in &graphs {
        // Create a new compiler for each graph to avoid duplicate definition errors
        let mut compiler = CraneliftGraphCompiler::new(&config);
        let start = Instant::now();
        let _ = compiler.compile(graph);
        let elapsed = start.elapsed();
        println!("    {size} parameters: {elapsed:?}");
    }

    println!("\n  Stack slot pooling benefits:");
    println!("  - Reuses stack slots across transform calls");
    println!("  - Reduces memory fragmentation");
    println!("  - Improves cache locality");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_optimized_builder_creates_valid_graph() {
        let mut builder = GraphBuilder::with_hints(10, ModelComplexity::Simple);

        for i in 0..10 {
            builder.add_parameter(i, Constraint::Unconstrained);
        }

        let p0 = NodeId(0);
        let p1 = NodeId(1);
        let sum = builder.operation(&OpType::Add, &[p0, p1]);
        builder.set_direct_output(sum);

        let graph = builder.build().unwrap();
        assert_eq!(graph.num_parameters(), 10);
    }

    #[test]
    fn test_model_complexity_estimates() {
        use aleator::autodiff::compiler::graphs::ModelComplexity;

        // Simple model should estimate ~5 nodes per parameter
        let (nodes, _) = ModelComplexity::Simple.estimate_sizes(10);
        assert!(nodes >= 50 && nodes <= 60);

        // Hierarchical should estimate ~15 nodes per parameter
        let (nodes, _) = ModelComplexity::Hierarchical.estimate_sizes(10);
        assert!(nodes >= 150 && nodes <= 170);

        // Complex should estimate ~30 nodes per parameter
        let (nodes, _) = ModelComplexity::Complex.estimate_sizes(10);
        assert!(nodes >= 300 && nodes <= 350);
    }
}
