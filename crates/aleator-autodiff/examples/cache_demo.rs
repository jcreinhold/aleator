//! Demonstration of function caching benefits for parallel chains.
//!
//! This example shows how caching compiled functions improves performance
//! when running multiple MCMC chains with the same model structure.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::unwrap_used)]

use std::sync::Arc;
use std::thread;
use std::time::Instant;

use aleator_autodiff::compiler::algorithms::reverse_mode::JitCompiler;
use aleator_autodiff::compiler::config::CompilerConfig;
use aleator_autodiff::compiler::shared::ir::{Constraint, GraphBuilder, OpType};
use aleator_autodiff::runtime::cache::FunctionCache;

fn main() {
    println!("Function Cache Performance Demo");
    println!("================================\n");

    // Build a moderately complex model
    let graph = build_example_model();

    // Test 1: Without cache (each chain compiles independently)
    println!("Test 1: Without cache (4 parallel chains)");
    let start = Instant::now();
    run_parallel_chains_without_cache(&graph, 4);
    let without_cache_time = start.elapsed();
    println!("Time without cache: {without_cache_time:.2?}\n");

    // Test 2: With shared cache
    println!("Test 2: With shared cache (4 parallel chains)");
    let start = Instant::now();
    run_parallel_chains_with_cache(&graph, 4);
    let with_cache_time = start.elapsed();
    println!("Time with cache: {with_cache_time:.2?}\n");

    // Calculate speedup
    let speedup = without_cache_time.as_secs_f64() / with_cache_time.as_secs_f64();
    println!("Speedup from caching: {speedup:.2}x");

    // Test 3: Cache statistics
    println!("\nTest 3: Cache statistics demo");
    demonstrate_cache_stats();
}

fn build_example_model() -> aleator_autodiff::compiler::shared::ir::Graph {
    let mut builder = GraphBuilder::new();

    // Build a hierarchical model with 10 parameters
    // y = a * x₁ + b * x₂ + ... + noise
    let mut sum = builder.add_constant(0.0);

    for i in 0..10 {
        let param = builder.add_parameter(i, Constraint::Unconstrained);
        let coef = builder.add_constant((i + 1) as f64);
        let term = builder.add_operation(OpType::Mul, vec![param, coef]);
        sum = builder.add_operation(OpType::Add, vec![sum, term]);
    }

    // Add some nonlinearity
    let transformed = builder.add_operation(OpType::Tanh, vec![sum]);
    builder.mark_as_direct_output(transformed);

    builder.build().expect("Failed to build graph")
}

fn run_parallel_chains_without_cache(graph: &aleator_autodiff::compiler::shared::ir::Graph, num_chains: usize) {
    let graph = Arc::new(graph.clone());
    let mut handles = vec![];

    for chain_id in 0..num_chains {
        let graph = Arc::clone(&graph);
        let handle = thread::spawn(move || {
            // Each chain creates its own compiler (no cache sharing)
            let config = CompilerConfig::fast();
            let mut compiler = JitCompiler::without_cache(config);

            // Compile the model (will compile every time)
            let compiled = compiler.compile_graph(&graph).expect("Failed to compile");

            // Simulate some gradient evaluations
            let params = vec![1.0; graph.num_parameters];
            for _ in 0..100 {
                let (_log_prob, _grads) = compiled.compute(&params);
            }

            println!("  Chain {chain_id} completed (compiled independently)");
        });
        handles.push(handle);
    }

    for handle in handles {
        handle.join().unwrap();
    }
}

fn run_parallel_chains_with_cache(graph: &aleator_autodiff::compiler::shared::ir::Graph, num_chains: usize) {
    let graph = Arc::new(graph.clone());
    let cache = Arc::new(FunctionCache::new());
    let mut handles = vec![];

    for chain_id in 0..num_chains {
        let graph = Arc::clone(&graph);
        let cache = Arc::clone(&cache);
        let handle = thread::spawn(move || {
            // All chains share the same cache
            let config = CompilerConfig::fast();
            let mut compiler = JitCompiler::with_shared_cache(config, cache);

            // Compile the model (only first chain actually compiles)
            let compiled = compiler.compile_graph(&graph).expect("Failed to compile");

            // Simulate some gradient evaluations
            let params = vec![1.0; graph.num_parameters];
            for _ in 0..100 {
                let (_log_prob, _grads) = compiled.compute(&params);
            }

            if let Some(stats) = compiler.cache_stats() {
                if chain_id == num_chains - 1 {
                    println!(
                        "  Chain {} completed (hits: {}, misses: {})",
                        chain_id, stats.hits, stats.misses
                    );
                } else {
                    println!("  Chain {chain_id} completed");
                }
            }
        });
        handles.push(handle);
    }

    for handle in handles {
        handle.join().unwrap();
    }
}

fn demonstrate_cache_stats() {
    let cache = Arc::new(FunctionCache::new());
    let config = CompilerConfig::fast();

    // Create multiple similar models
    for i in 0..5 {
        let graph = build_model_variant(i);
        let mut compiler = JitCompiler::with_shared_cache(config.clone(), Arc::clone(&cache));

        // First compilation of each variant
        let _ = compiler.compile_graph(&graph).unwrap();

        // Second compilation (should hit cache)
        let _ = compiler.compile_graph(&graph).unwrap();
    }

    // Get final statistics
    let stats = cache.stats();
    println!("\nCache Statistics:");
    println!("  Total hits: {}", stats.hits);
    println!("  Total misses: {}", stats.misses);
    println!(
        "  Hit rate: {:.1}%",
        100.0 * stats.hits as f64 / (stats.hits + stats.misses) as f64
    );
    println!("  Current size: {} bytes", stats.current_size_bytes);
    println!("  Peak size: {} bytes", stats.peak_size_bytes);
    println!("  Evictions: {}", stats.evictions);
}

fn build_model_variant(variant: usize) -> aleator_autodiff::compiler::shared::ir::Graph {
    let mut builder = GraphBuilder::new();

    // Build slightly different models
    let x = builder.add_parameter(0, Constraint::Unconstrained);
    let c = builder.add_constant((variant + 1) as f64);
    let y = builder.add_operation(OpType::Mul, vec![x, c]);

    // Add variant-specific operations
    let result = match variant % 3 {
        0 => builder.add_operation(OpType::Exp, vec![y]),
        1 => builder.add_operation(OpType::Tanh, vec![y]),
        _ => builder.add_operation(OpType::Sigmoid, vec![y]),
    };

    builder.mark_as_direct_output(result);
    builder.build().expect("Failed to build graph")
}
