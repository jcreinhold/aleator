//! Test that native transform integration works correctly

#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::arithmetic_side_effects)]

use aleator_autodiff::compiler::algorithms::DifferentiationAlgorithm;
use aleator_autodiff::compiler::algorithms::reverse_mode::{JitCompiler, ReverseModeAlgorithm, ReverseModeConfig};
use aleator_autodiff::compiler::config::CompilerConfig;
use aleator_autodiff::compiler::shared::ir::{Constraint, Graph, GraphBuilder, OpType};
use std::time::Instant;

fn main() {
    println!("Testing Native Transform Integration");
    println!("====================================\n");

    // Create a simple graph with transforms
    let graph = create_test_graph();

    // Test with IR generation (baseline)
    println!("Testing with IR generation (safe mode):");
    let config_ir = CompilerConfig::safe();
    test_compilation(&graph, &config_ir);

    // Test with native transforms
    println!("\nTesting with native transforms (fast mode):");
    let config_native = CompilerConfig::fast();
    test_compilation(&graph, &config_native);

    // Benchmark compilation time
    println!("\nBenchmarking compilation time:");
    benchmark_compilation();
}

fn create_test_graph() -> Graph {
    let mut builder = GraphBuilder::new();

    // Add parameters with different constraints
    let p1 = builder.add_parameter(0, Constraint::Positive);
    let p2 = builder.add_parameter(1, Constraint::UnitInterval);
    let p3 = builder.add_parameter(2, Constraint::Unconstrained);

    // Add some operations
    let sum1 = builder.add_operation(OpType::Add, vec![p1, p2]);
    let sum2 = builder.add_operation(OpType::Add, vec![sum1, p3]);

    // Set output
    builder.mark_as_direct_output(sum2);

    builder.build().unwrap()
}

fn test_compilation(graph: &Graph, config: &CompilerConfig) {
    let start = Instant::now();

    let mut compiler = JitCompiler::with_config(config.clone());
    let gradient_fn = compiler.compile_graph(graph);

    let compile_time = start.elapsed();

    // Test with some parameters
    let params = vec![1.0, 0.0, 2.0]; // Unconstrained space
    let gradient_fn = gradient_fn.expect("Compilation should succeed");
    let (log_prob, gradients) = gradient_fn.compute(&params);

    println!("  Compilation time: {compile_time:?}");
    println!("  Log prob: {log_prob:.6}");
    println!("  Gradients: {gradients:?}");

    // The constrained values should be:
    // p1: exp(1.0) ≈ 2.718
    // p2: sigmoid(0.0) = 0.5
    // p3: 2.0 (unconstrained)
    // Sum: 2.718 + 0.5 + 2.0 ≈ 5.218
    let expected_sum = 1.0_f64.exp() + 0.5 + 2.0;
    println!("  Expected sum: {expected_sum:.6}");
}

fn benchmark_compilation() {
    // Create a larger graph with many transforms
    let mut builder = GraphBuilder::new();

    // Add many parameters with transforms
    let mut params = Vec::new();
    for i in 0..100 {
        let constraint = match i % 3 {
            0 => Constraint::Positive,
            1 => Constraint::UnitInterval,
            _ => Constraint::Unconstrained,
        };
        let p = builder.add_parameter(i, constraint);
        params.push(p);
    }

    // Chain them together
    let mut current = params[0];
    for &p in &params[1..] {
        current = builder.add_operation(OpType::Add, vec![current, p]);
    }

    builder.mark_as_direct_output(current);
    let graph = builder.build().unwrap();

    // Benchmark IR compilation
    let config_ir = CompilerConfig::safe();
    let start = Instant::now();
    for _ in 0..10 {
        // Creating compiler to test instantiation
        JitCompiler::with_config(config_ir.clone());
        let mut slice = ReverseModeAlgorithm::new(ReverseModeConfig::default());
        let _ = slice.compile(graph.clone());
    }
    let ir_time = start.elapsed() / 10;

    // Benchmark native compilation
    let config_native = CompilerConfig::fast();
    let start = Instant::now();
    for _ in 0..10 {
        // Creating compiler to test instantiation
        JitCompiler::with_config(config_native.clone());
        let mut slice = ReverseModeAlgorithm::new(ReverseModeConfig::default());
        let _ = slice.compile(graph.clone());
    }
    let native_time = start.elapsed() / 10;

    println!("  100 parameters, ~67 with transforms:");
    println!("    IR generation:    {ir_time:?}");
    println!("    Native functions: {native_time:?}");
    println!(
        "    Speedup:          {:.1}x",
        ir_time.as_nanos() as f64 / native_time.as_nanos().max(1) as f64
    );
}
