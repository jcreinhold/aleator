//! Tests for memory allocation optimizations.
//!
//! This file tests the enhanced `GraphBuilder` with pre-allocation and `StackSlotPool`
//! to ensure they provide correct functionality and performance benefits.

#![allow(clippy::unwrap_used)] // Tests can use unwrap

use aleator::autodiff::compiler::config::CompilerConfig;
use aleator::autodiff::compiler::graphs::{Constraint, GraphBuilder, ModelComplexity, NodeId, OpType};
use aleator::autodiff::compiler::jit::{CraneliftGraphCompiler, StackSlotPool};

#[test]
fn test_preallocation_reduces_reallocations() {
    // Create two builders - one without hints, one with hints
    let mut standard = GraphBuilder::with_capacity(0, 0); // Start with no pre-allocation
    let mut optimized = GraphBuilder::with_hints(100, ModelComplexity::Hierarchical);

    // Add many nodes to both
    for i in 0..100 {
        standard.add_parameter(i, Constraint::Positive);
        optimized.add_parameter(i, Constraint::Positive);
    }

    // Add operations
    for i in 0..50 {
        let p0 = NodeId(i * 2);
        let p1 = NodeId(i * 2 + 1);
        standard.operation(&OpType::Add, &[p0, p1]);
        optimized.operation(&OpType::Add, &[p0, p1]);
    }

    // Check capacity before building
    assert!(
        optimized.graph.nodes.capacity() >= 1500,
        "Optimized builder should pre-allocate for hierarchical model"
    );

    let standard_graph = standard.build().unwrap();
    let optimized_graph = optimized.build().unwrap();

    // Both should produce identical graphs
    assert_eq!(standard_graph.nodes.len(), optimized_graph.nodes.len());
    assert_eq!(standard_graph.num_parameters, optimized_graph.num_parameters);
}

#[test]
fn test_model_complexity_estimates_are_reasonable() {
    // Test that complexity estimates are in the right ballpark
    let test_cases = vec![
        (ModelComplexity::Simple, 10, 50, 60), // 5 nodes per param
        (ModelComplexity::Simple, 100, 500, 600),
        (ModelComplexity::Hierarchical, 10, 150, 170), // 15 nodes per param
        (ModelComplexity::Hierarchical, 100, 1500, 1600),
        (ModelComplexity::Complex, 10, 300, 350), // 30 nodes per param
        (ModelComplexity::Complex, 100, 3000, 3200),
    ];

    for (complexity, num_params, min_nodes, max_nodes) in test_cases {
        let (nodes, _edges) = complexity.estimate_sizes(num_params);
        assert!(
            nodes >= min_nodes && nodes <= max_nodes,
            "Complexity {complexity:?} with {num_params} params estimated {nodes} nodes, expected {min_nodes}-{max_nodes}"
        );
    }
}

#[test]
fn test_stack_slot_pool_reuses_slots() {
    use cranelift::prelude::*;
    use cranelift_jit::{JITBuilder, JITModule};
    use cranelift_module::Module;

    // Setup Cranelift
    let mut flag_builder = settings::builder();
    flag_builder.set("use_colocated_libcalls", "false").unwrap();
    flag_builder.set("is_pic", "false").unwrap();
    let isa_builder = cranelift_native::builder().unwrap();
    let isa = isa_builder.finish(settings::Flags::new(flag_builder)).unwrap();

    let builder = JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());
    let module = JITModule::new(builder);

    let mut ctx = module.make_context();
    ctx.func.signature.params.push(AbiParam::new(types::F64));
    ctx.func.signature.returns.push(AbiParam::new(types::F64));

    let mut func_ctx = FunctionBuilderContext::new();
    let mut builder = FunctionBuilder::new(&mut ctx.func, &mut func_ctx);

    let entry = builder.create_block();
    builder.switch_to_block(entry);

    // Test pool reuse
    let mut pool = StackSlotPool::new();

    // Acquire several pairs
    let pairs: Vec<_> = (0..5).map(|_| pool.acquire_pair(&mut builder)).collect();

    // Release them all
    for pair in &pairs {
        pool.release_pair(*pair);
    }

    // Acquire again - should reuse the same slots
    let reused_pair = pool.acquire_pair(&mut builder);
    assert!(pairs.contains(&reused_pair), "Pool should reuse released slots");
}

#[test]
fn test_optimized_builder_produces_valid_graphs() {
    let mut builder = GraphBuilder::with_hints(10, ModelComplexity::Simple);

    // Build a simple model
    for i in 0..10 {
        builder.add_parameter(i, Constraint::Unconstrained);
    }

    // Add priors
    for i in 0..10 {
        let param = NodeId(i);
        let mu = builder.constant(0.0);
        let sigma = builder.constant(1.0);
        builder.operation(&OpType::NormalPriorLogPdf, &[param, mu, sigma]);
    }

    // Add likelihood
    let observed = builder.constant(1.0);
    for i in 0..10 {
        let param = NodeId(i);
        builder.operation(&OpType::NormalLogPdf { observed: 0.0 }, &[param, observed]);
    }

    let graph = builder.build().unwrap();

    // Verify graph structure
    assert_eq!(graph.num_parameters, 10);
    assert!(graph.nodes.len() > 20); // At least params + priors + likelihood

    // Can compile the graph
    let config = CompilerConfig::fast();
    let mut compiler = CraneliftGraphCompiler::new(&config);
    let compiled = compiler.compile(&graph);

    // Can execute
    let params = vec![0.0; 10];
    let (log_prob, gradients) = compiled.compute(&params);

    // Sanity check results
    assert!(log_prob.is_finite());
    assert_eq!(gradients.len(), 10);
    assert!(gradients.iter().all(|g| g.is_finite()));
}

#[test]
fn test_capacity_estimation_prevents_reallocation() {
    // Test that our capacity estimation actually prevents reallocations
    let mut builder = GraphBuilder::with_hints(20, ModelComplexity::Simple);

    let initial_capacity = builder.graph.nodes.capacity();

    // Add expected number of nodes for a simple model
    for i in 0..20 {
        builder.add_parameter(i, Constraint::Positive);
    }

    // Add some operations (within expected range)
    for i in 0..10 {
        let p0 = NodeId(i * 2);
        let p1 = NodeId(i * 2 + 1);
        builder.operation(&OpType::Add, &[p0, p1]);
    }

    // Capacity should not have changed
    assert_eq!(
        builder.graph.nodes.capacity(),
        initial_capacity,
        "Capacity changed, indicating reallocation occurred"
    );
}

#[test]
fn test_different_complexity_levels_allocate_appropriately() {
    // Test that different complexity levels actually allocate different amounts
    let simple = GraphBuilder::with_hints(100, ModelComplexity::Simple);
    let hierarchical = GraphBuilder::with_hints(100, ModelComplexity::Hierarchical);
    let complex = GraphBuilder::with_hints(100, ModelComplexity::Complex);

    let simple_capacity = simple.graph.nodes.capacity();
    let hierarchical_capacity = hierarchical.graph.nodes.capacity();
    let complex_capacity = complex.graph.nodes.capacity();

    // Capacities should increase with complexity
    assert!(
        simple_capacity < hierarchical_capacity,
        "Hierarchical should allocate more than simple"
    );
    assert!(
        hierarchical_capacity < complex_capacity,
        "Complex should allocate more than hierarchical"
    );

    // Verify rough ratios (15/5 = 3x, 30/5 = 6x)
    assert!(hierarchical_capacity >= simple_capacity * 2);
    assert!(complex_capacity >= simple_capacity * 4);
}
