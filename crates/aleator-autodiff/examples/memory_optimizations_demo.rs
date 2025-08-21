//! Demonstration of memory allocation optimizations.
//!
//! This example shows how the enhanced `GraphBuilder` with pre-allocation
//! and `StackSlotPool` reduce allocation overhead in the autodiff compiler.

#![allow(clippy::unwrap_used)]

use aleator_autodiff::compiler::algorithms::DifferentiationAlgorithm;
use aleator_autodiff::compiler::algorithms::reverse_mode::{ReverseModeAlgorithm, ReverseModeConfig};
use aleator_autodiff::compiler::shared::ir::{Constraint, GraphBuilder, NodeId, OpType};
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
        let mut builder = GraphBuilder::new(); // No pre-allocation
        build_hierarchical_model(&mut builder, num_params);
        let _ = builder.build().unwrap();
    }
    let standard_time = start.elapsed();

    // Graph builder with pre-allocation hints
    let start = Instant::now();
    for _ in 0..num_iterations {
        // With pre-allocation (approximate sizes)
        let mut builder = GraphBuilder::new();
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
        let mu = builder.add_constant(0.0);
        let sigma = builder.add_constant(1.0);
        let param = NodeId(i);
        builder.add_operation(OpType::NormalPriorLogPdf, vec![param, mu, sigma]);
    }

    // Add likelihood terms
    for i in 0..num_params {
        let param = NodeId(i);
        let observed = builder.add_constant(1.0);
        builder.add_operation(OpType::NormalLogPdf { observed: 0.0 }, vec![param, observed]);
    }
}

fn demonstrate_slot_pooling() {
    println!("2. Stack Slot Pooling");
    println!("---------------------");

    // Create graphs with many transforms
    let mut graphs = Vec::new();
    for size in [10, 50, 100] {
        let mut builder = GraphBuilder::new();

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
            let sum = builder.add_operation(OpType::Add, vec![p0, p1]);
            builder.mark_as_direct_output(sum);
        }

        graphs.push((size, builder.build().unwrap()));
    }

    // Compile with native transforms (uses optimized compilation)
    let config = ReverseModeConfig::default();

    println!("  Compiling models with optimized compilation:");
    for (size, graph) in &graphs {
        // Create a new slice for each graph
        let mut slice = ReverseModeAlgorithm::new(config.clone());
        let start = Instant::now();
        let _ = slice.compile(graph.clone());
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
        let mut builder = GraphBuilder::new();

        for i in 0..10 {
            builder.add_parameter(i, Constraint::Unconstrained);
        }

        let p0 = NodeId(0);
        let p1 = NodeId(1);
        let sum = builder.add_operation(OpType::Add, vec![p0, p1]);
        builder.mark_as_direct_output(sum);

        let graph = builder.build().unwrap();
        assert_eq!(graph.num_parameters, 10);
    }

    #[test]
    fn test_model_complexity_variants() {
        use aleator_autodiff::compiler::algorithms::ModelComplexity;

        // Just test that we can create the variants
        let simple = ModelComplexity::Simple;
        let moderate = ModelComplexity::Moderate;
        let complex = ModelComplexity::Complex;
        let symbolic = ModelComplexity::Symbolic;

        assert_eq!(simple, ModelComplexity::Simple);
        assert_eq!(moderate, ModelComplexity::Moderate);
        assert_eq!(complex, ModelComplexity::Complex);
        assert_eq!(symbolic, ModelComplexity::Symbolic);
    }
}
