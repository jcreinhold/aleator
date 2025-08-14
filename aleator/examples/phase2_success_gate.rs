//! Phase 2 Success Gate Verification
//!
//! This example demonstrates that we can successfully build computation graphs
//! for dependent models - the key requirement for Phase 2.

use aleator::autodiff::graph::{
    Constraint, Distribution, GraphBuilder, OpType, RecordingContext,
    recording::distributions::{gamma, normal},
};

fn main() {
    println!("=== Phase 2 Success Gate Verification ===\n");

    // Test 1: Basic dependent model with GraphBuilder
    println!("Test 1: Building graph for dependent model (sigma = 1/sqrt(tau))");
    {
        let mut builder = GraphBuilder::new();

        // mu ~ Normal(0, 10)
        let mu = builder.parameter(Constraint::Unconstrained, Distribution::Normal { mean: 0.0, std: 10.0 });

        // tau ~ Gamma(2, 2)
        let tau = builder.parameter(Constraint::Positive, Distribution::Gamma { shape: 2.0, rate: 2.0 });

        // sigma = 1 / sqrt(tau) - the dependent computation
        let tau_sqrt = builder.operation(OpType::Sqrt, vec![tau]);
        let one = builder.constant(1.0);
        let sigma = builder.operation(OpType::Div, vec![one, tau_sqrt]);

        // observe y ~ Normal(mu, sigma)
        let _obs = builder.operation(OpType::NormalLogPdf { observed: 1.75 }, vec![mu, sigma]);

        let graph = builder.build().expect("Should build graph");

        println!("  ✓ Graph built successfully!");
        println!("    - Parameters: {}", graph.num_parameters());
        println!("    - Total nodes: {}", graph.topological_order().unwrap().len());
        println!("    - Output nodes: {}", graph.output_nodes().len());

        // Verify dependency ordering
        let order = graph.topological_order().unwrap();
        let tau_pos = order.iter().position(|&n| n == tau).unwrap();
        let sigma_pos = order.iter().position(|&n| n == sigma).unwrap();
        assert!(tau_pos < sigma_pos, "Dependencies not correctly ordered!");
        println!("    - Dependency ordering verified: tau comes before sigma");
    }

    println!();

    // Test 2: Natural syntax with RecordingContext
    println!("Test 2: Using natural mathematical syntax with RecordingContext");
    {
        let ctx = RecordingContext::new().shared();

        // Sample parameters
        let mu = RecordingContext::sample_with_context(&ctx, "mu", normal(0.0, 10.0)).expect("Should sample mu");
        let tau = RecordingContext::sample_with_context(&ctx, "tau", gamma(2.0, 2.0)).expect("Should sample tau");

        // Natural mathematical expression
        let sigma = 1.0 / &tau.sqrt();
        println!("  ✓ Natural syntax works: sigma = 1.0 / tau.sqrt()");

        // Observe
        RecordingContext::observe_value(&ctx, "y", "Normal", vec![mu, sigma], 1.75).expect("Should observe");

        let graph = RecordingContext::build_from_shared(ctx).expect("Should build graph");

        println!("  ✓ Graph from RecordingContext built successfully!");
        println!("    - Parameters: {}", graph.num_parameters());
        println!("    - Total nodes: {}", graph.topological_order().unwrap().len());
    }

    println!();

    // Test 3: Complex dependent operations
    println!("Test 3: Complex mathematical expressions");
    {
        let ctx = RecordingContext::new().shared();

        let a = RecordingContext::sample_with_context(&ctx, "a", normal(0.0, 1.0)).unwrap();
        let b = RecordingContext::sample_with_context(&ctx, "b", gamma(2.0, 2.0)).unwrap();

        // Chain of operations
        let c = &a * &b;
        let d = &c + 1.0;
        let e = d.sqrt();
        let f = 2.0 / &e;
        let result = f.exp();

        println!("  ✓ Complex expression: exp(2 / sqrt(a * b + 1))");

        RecordingContext::observe_value(&ctx, "obs", "Normal", vec![result, b], 3.14).unwrap();

        let graph = RecordingContext::build_from_shared(ctx).unwrap();
        println!("    - Graph has {} nodes", graph.topological_order().unwrap().len());
    }

    println!();
    println!("========================================");
    println!("✅ PHASE 2 SUCCESS GATE: PASSED!");
    println!("========================================");
    println!();
    println!("Summary:");
    println!("1. ✓ Can build graphs for dependent models");
    println!("2. ✓ Natural mathematical syntax works");
    println!("3. ✓ Complex operations are supported");
    println!("4. ✓ Topological ordering preserves dependencies");
    println!();
    println!("The graph infrastructure is ready for Phase 3: Recording Context");
}
