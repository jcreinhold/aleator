//! Test that we can build a computation graph for dependent models.
//!
//! This is the Phase 2 success gate - we must be able to represent
//! models where parameters depend on other parameters, like sigma = 1/sqrt(tau).

use aleator::autodiff::graph::{Constraint, Distribution, GraphBuilder, OpType, RecordingContext};

#[test]
fn test_dependent_model_graph_construction() {
    // This is the model that broke the direct compiler:
    // mu ~ Normal(0, 10)
    // tau ~ Gamma(2, 2)
    // sigma = 1 / sqrt(tau)
    // y ~ Normal(mu, sigma) with y = 1.75

    let mut builder = GraphBuilder::new();

    // mu ~ Normal(0, 10)
    let mu = builder.parameter(Constraint::Unconstrained, Distribution::Normal { mean: 0.0, std: 10.0 });

    // tau ~ Gamma(2, 2)
    let tau = builder.parameter(Constraint::Positive, Distribution::Gamma { shape: 2.0, rate: 2.0 });

    // sigma = 1 / sqrt(tau) - this is the dependent computation
    let tau_sqrt = builder.operation(OpType::Sqrt, vec![tau]);
    let one = builder.constant(1.0);
    let sigma = builder.operation(OpType::Div, vec![one, tau_sqrt]);

    // observe y ~ Normal(mu, sigma) with y = 1.75
    let _obs = builder.operation(OpType::NormalLogPdf { observed: 1.75 }, vec![mu, sigma]);

    // Build and validate the graph
    let graph = builder.build().expect("Graph should build successfully");

    // Verify graph structure
    assert_eq!(graph.num_parameters(), 2, "Should have 2 parameters (mu and tau)");

    // Check topological ordering - this ensures dependencies are respected
    let order = graph
        .topological_order()
        .expect("Should produce valid topological order");

    // Find positions in the topological order
    let mu_pos = order.iter().position(|&n| n == mu).expect("mu should be in order");
    let tau_pos = order.iter().position(|&n| n == tau).expect("tau should be in order");
    let tau_sqrt_pos = order
        .iter()
        .position(|&n| n == tau_sqrt)
        .expect("tau_sqrt should be in order");
    let sigma_pos = order
        .iter()
        .position(|&n| n == sigma)
        .expect("sigma should be in order");

    // Verify dependency order
    assert!(tau_pos < tau_sqrt_pos, "tau must come before sqrt(tau)");
    assert!(tau_sqrt_pos < sigma_pos, "sqrt(tau) must come before 1/sqrt(tau)");
    assert!(mu_pos < order.len(), "mu must be in the topological order");
    assert!(sigma_pos < order.len() - 1, "sigma must come before the observation");

    // Verify we have the right number of output nodes (priors + observation)
    assert_eq!(
        graph.output_nodes().len(),
        3,
        "Should have 3 output nodes (2 priors + 1 observation)"
    );

    println!("✓ Successfully built computation graph for dependent model");
    println!("  - Parameters: {}", graph.num_parameters());
    println!("  - Total nodes: {}", order.len());
    println!("  - Output nodes: {}", graph.output_nodes().len());
}

#[test]
fn test_recording_context_dependent_model() {
    use aleator::autodiff::graph::recording::distributions::*;

    // Test using the RecordingContext with Value types
    let ctx = RecordingContext::new().shared();

    // mu ~ Normal(0, 10)
    let mu = RecordingContext::sample_with_context(&ctx, "mu", normal(0.0, 10.0)).expect("Should sample mu");

    // tau ~ Gamma(2, 2)
    let tau = RecordingContext::sample_with_context(&ctx, "tau", gamma(2.0, 2.0)).expect("Should sample tau");

    // sigma = 1 / sqrt(tau) - using natural mathematical operations
    let sigma = 1.0 / &tau.sqrt();

    // observe y ~ Normal(mu, sigma) with y = 1.75
    RecordingContext::observe_value(&ctx, "y", "Normal", vec![mu, sigma], 1.75).expect("Should observe y");

    // Build the graph
    let graph = RecordingContext::build_from_shared(ctx).expect("Should build graph");

    // Verify the graph
    assert_eq!(graph.num_parameters(), 2, "Should have 2 parameters");
    assert_eq!(graph.output_nodes().len(), 3, "Should have 3 output nodes");

    // Verify topological order exists (no cycles)
    let order = graph
        .topological_order()
        .expect("Should produce valid topological order");
    assert!(
        order.len() >= 6,
        "Should have at least 6 nodes (2 params, 1, sqrt, div, obs)"
    );

    println!("✓ Successfully built graph using RecordingContext");
    println!("  - Used natural syntax: sigma = 1.0 / tau.sqrt()");
    println!("  - Graph has {} nodes in topological order", order.len());
}

#[test]
fn test_complex_dependent_operations() {
    use aleator::autodiff::graph::recording::distributions::*;

    let ctx = RecordingContext::new().shared();

    // Test multiple dependent operations
    let a = RecordingContext::sample_with_context(&ctx, "a", normal(0.0, 1.0)).expect("Should sample a");
    let b = RecordingContext::sample_with_context(&ctx, "b", gamma(2.0, 2.0)).expect("Should sample b");

    // Complex dependent computations
    let c = &a * &b; // a * b
    let d = &c + 1.0; // a * b + 1
    let e = d.sqrt(); // sqrt(a * b + 1)
    let f = 2.0 / &e; // 2 / sqrt(a * b + 1)
    let g = &f.exp(); // exp(2 / sqrt(a * b + 1))
    let h = g - &a; // exp(2 / sqrt(a * b + 1)) - a

    // Use the final result in an observation
    RecordingContext::observe_value(&ctx, "obs", "Normal", vec![h, b], 3.14).expect("Should observe");

    let graph = RecordingContext::build_from_shared(ctx).expect("Should build graph");

    // The graph should handle all these dependencies
    assert_eq!(graph.num_parameters(), 2);
    let order = graph
        .topological_order()
        .expect("Should produce valid topological order");

    // We should have many intermediate nodes
    assert!(order.len() >= 10, "Should have many nodes for complex computation");

    println!("✓ Successfully built graph for complex dependent operations");
    println!("  - Total nodes in graph: {}", order.len());
}

#[test]
fn test_hierarchical_model_graph() {
    use aleator::autodiff::graph::recording::distributions::*;

    // Test a hierarchical model with shared parameters
    let ctx = RecordingContext::new().shared();

    // Group-level parameters
    let group_mean =
        RecordingContext::sample_with_context(&ctx, "group_mean", normal(0.0, 5.0)).expect("Should sample group mean");
    let group_scale =
        RecordingContext::sample_with_context(&ctx, "group_scale", gamma(2.0, 2.0)).expect("Should sample group scale");

    // Individual effects that depend on group parameters
    let mut effects = Vec::new();
    for i in 0..3 {
        // Each effect depends on the group parameters
        // In reality, we'd sample from Normal(group_mean, group_scale)
        // For now, we'll create a dependent computation
        let effect_raw = RecordingContext::sample_with_context(&ctx, &format!("effect_{i}"), normal(0.0, 1.0))
            .expect("Should sample effect");

        // Transform: effect = group_mean + group_scale * effect_raw
        let scaled = &group_scale * &effect_raw;
        let effect = &group_mean + &scaled;
        effects.push(effect.clone());

        // Observe data for this individual
        let one = RecordingContext::constant(&ctx, 1.0);

        RecordingContext::observe_value(&ctx, &format!("y_{i}"), "Normal", vec![effect, one], 1.5 + f64::from(i))
            .expect("Should observe");
    }

    let graph = RecordingContext::build_from_shared(ctx).expect("Should build graph");

    // Should have 5 parameters (group_mean, group_scale, 3 effects)
    assert_eq!(graph.num_parameters(), 5);

    // Should have many nodes due to the hierarchical structure
    let order = graph
        .topological_order()
        .expect("Should produce valid topological order");
    assert!(order.len() >= 15, "Should have many nodes for hierarchical model");

    println!("✓ Successfully built graph for hierarchical model");
    println!("  - Parameters: {}", graph.num_parameters());
    println!("  - Total nodes: {}", order.len());
}

fn main() {
    println!("Running Phase 2 Success Gate tests...\n");

    test_dependent_model_graph_construction();
    println!();

    test_recording_context_dependent_model();
    println!();

    test_complex_dependent_operations();
    println!();

    test_hierarchical_model_graph();
    println!();

    println!("✅ Phase 2 Success Gate PASSED!");
    println!("   We can successfully build computation graphs for dependent models.");
}
