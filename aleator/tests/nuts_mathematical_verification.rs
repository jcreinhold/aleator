//! Mathematical verification tests for NUTS with direct compiler.
//!
//! These tests verify that the gradients computed by our direct compiler
//! are mathematically correct and that NUTS produces statistically valid results.

use aleator::autodiff::GradientContext;
use aleator::nuts::{Nuts, NutsAlgorithmConfig};
use aleator_core::{Context, ContextError, Program, auto, distributions::normal};

#[derive(Clone)]
struct SimpleNormalModel {
    observed_value: f64,
}

impl Program<GradientContext> for SimpleNormalModel {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
        // Sample mu from standard normal prior
        let mu = ctx.sample(auto(), &normal(0.0, 1.0))?;

        // Observe data point from Normal(mu, 1.0)
        ctx.observe(auto(), &normal(mu, 1.0), self.observed_value)?;

        Ok(mu)
    }
}

#[derive(Clone)]
struct HierarchicalModel {
    observations: Vec<f64>,
}

impl Program<GradientContext> for HierarchicalModel {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
        // Hyperprior: global mean
        let global_mu = ctx.sample(auto(), &normal(0.0, 10.0))?;

        // Prior precision (inverse variance)
        let log_tau = ctx.sample(auto(), &normal(0.0, 1.0))?;
        let tau = log_tau.exp();
        let sigma = (1.0 / tau).sqrt();

        // Likelihood for observations
        for (i, &obs) in self.observations.iter().enumerate() {
            ctx.observe(format!("obs_{i}"), &normal(global_mu, sigma), obs)?;
        }

        Ok(global_mu)
    }
}

#[test]
fn test_simple_normal_mathematical_correctness() {
    println!("Testing simple normal model mathematical correctness...");

    let nuts = Nuts::new(0.1).expect("Failed to create NUTS sampler");
    let model = SimpleNormalModel { observed_value: 2.0 };

    let config = NutsAlgorithmConfig::new()
        .chains(4)
        .warmup(200)
        .samples(1000)
        .sequential(true);

    let result = nuts.sample(&model, &config).expect("NUTS sampling failed");

    // For Normal(0,1) prior and Normal(mu,1) likelihood with observed value 2.0:
    // Posterior is Normal((0*1 + 2*1)/(1+1), 1/(1+1)) = Normal(1.0, 0.5)
    let posterior_mean = result.samples.iter().sum::<f64>() / result.samples.len() as f64;
    let expected_mean = 1.0;
    let expected_std = (0.5_f64).sqrt(); // sqrt(1/(1+1))

    println!("Posterior mean: {posterior_mean:.4} (expected: {expected_mean:.4})");
    println!("Expected std: {expected_std:.4}");

    // Check that posterior mean is within 3 standard errors of expected
    let standard_error = expected_std / (result.samples.len() as f64).sqrt();
    let error = (posterior_mean - expected_mean).abs();
    let z_score = error / standard_error;

    println!("Standard error: {standard_error:.4}, Z-score: {z_score:.2}");

    // Should be very unlikely to exceed 3 standard errors (p < 0.003)
    assert!(
        z_score < 3.0,
        "Posterior mean {posterior_mean} too far from expected {expected_mean} (Z-score: {z_score:.2})"
    );

    // Check that we have reasonable acceptance/convergence
    assert!(
        result.diagnostics.n_divergent < result.samples.len() / 10,
        "Too many divergent transitions: {}",
        result.diagnostics.n_divergent
    );

    println!("✓ Simple normal model test passed");
}

#[test]
fn test_hierarchical_model_convergence() {
    println!("Testing hierarchical model convergence...");

    let nuts = Nuts::new(0.1).expect("Failed to create NUTS sampler");

    // Generate synthetic data from Normal(5.0, 2.0)
    let observations = vec![4.2, 6.8, 3.9, 7.1, 5.5, 4.8, 6.2, 5.9, 4.5, 6.0];
    let data_mean = observations.iter().sum::<f64>() / observations.len() as f64;
    let model = HierarchicalModel { observations };

    let config = NutsAlgorithmConfig::new()
        .chains(2)
        .warmup(300)
        .samples(500)
        .sequential(true);

    let result = nuts.sample(&model, &config).expect("NUTS sampling failed");

    let posterior_mean = result.samples.iter().sum::<f64>() / result.samples.len() as f64;

    println!("Data mean: {data_mean:.4}");
    println!("Posterior mean: {posterior_mean:.4}");

    // With strong likelihood and weak prior, posterior should be close to data mean
    let error = (posterior_mean - data_mean).abs();
    assert!(
        error < 0.5,
        "Posterior mean {posterior_mean} too far from data mean {data_mean} (error: {error:.3})"
    );

    // Check NUTS diagnostics
    println!("Mean tree depth: {:.2}", result.diagnostics.mean_tree_depth);
    println!("Divergent transitions: {}", result.diagnostics.n_divergent);

    assert!(
        result.diagnostics.mean_tree_depth > 1.0 && result.diagnostics.mean_tree_depth < 8.0,
        "Unusual tree depth: {:.2}",
        result.diagnostics.mean_tree_depth
    );

    assert!(
        result.diagnostics.n_divergent < result.samples.len() / 20,
        "Too many divergent transitions: {}",
        result.diagnostics.n_divergent
    );

    println!("✓ Hierarchical model test passed");
}

#[test]
fn test_gradient_computation_consistency() {
    println!("Testing gradient computation consistency...");

    use aleator::autodiff::graph::{Compiler, record_program_with_dimension};

    let model = SimpleNormalModel { observed_value: 1.5 };

    // Record program to trace
    let (graph, dimension) = record_program_with_dimension(&model, 0).expect("Failed to record program");

    println!("Graph has {} nodes and {} parameters", graph.num_nodes(), dimension);

    println!("Output nodes: {:?}", graph.output_nodes());

    // Print all nodes for debugging
    for i in 0..graph.num_nodes() {
        use aleator::autodiff::graph::node::NodeId;
        let node_id = NodeId(i);
        if let Some(node) = graph.get_node(node_id) {
            println!("Node {}: {:?}", i, node);
        }
    }

    // Check topological order
    let order = graph.topological_order().expect("Failed to get topological order");
    println!("Topological order: {:?}", order);

    // Compile the graph
    let mut compiler = Compiler::new();
    let compiled = compiler.compile(&graph).expect("Failed to compile graph");

    // Test gradient consistency at multiple points
    let test_points = vec![0.0, 0.5, 1.0, 1.5, -0.5, -1.0];

    for &param_val in &test_points {
        let params = vec![param_val];
        let (log_prob, gradients) = compiled.compute(&params);

        println!(
            "At μ={:.2}: log_prob={:.4}, gradient={:.4}",
            param_val, log_prob, gradients[0]
        );

        // For Normal(0,1) prior and Normal(μ,1) likelihood with observed 1.5:
        // log p(μ) = -0.5*μ² + log p(1.5|μ) = -0.5*μ² - 0.5*(1.5-μ)²
        // d/dμ log p(μ) = -μ + (1.5-μ) = 1.5 - 2μ
        let expected_gradient = 2.0f64.mul_add(-param_val, 1.5);
        let gradient_error = (gradients[0] - expected_gradient).abs();

        println!("  Expected gradient: {expected_gradient:.4}, Error: {gradient_error:.6}");

        // Debug: Break down the expected gradient components
        let prior_grad_expected = -param_val; // ∂/∂μ(-0.5μ²) = -μ  
        let likelihood_grad_expected = 1.5 - param_val; // ∂/∂μ(-(1.5-μ)²/2) = (1.5-μ)
        println!(
            "  Expected prior gradient: {prior_grad_expected:.4}, likelihood gradient: {likelihood_grad_expected:.4}"
        );

        // Allow small numerical errors
        assert!(
            gradient_error < 0.01,
            "Gradient error too large at μ={}: expected {:.4}, got {:.4} (error: {:.6})",
            param_val,
            expected_gradient,
            gradients[0],
            gradient_error
        );

        // Verify log probability and gradients are finite
        assert!(log_prob.is_finite(), "Log probability should be finite");
        assert!(gradients[0].is_finite(), "Gradient should be finite");
    }

    println!("✓ Gradient computation consistency test passed");
}

#[test]
fn test_performance_characteristics() {
    println!("Testing performance characteristics...");

    let nuts = Nuts::new(0.1).expect("Failed to create NUTS sampler");
    let model = SimpleNormalModel { observed_value: 2.0 };

    let config = NutsAlgorithmConfig::new()
        .chains(1)
        .warmup(150)
        .samples(1000)
        .sequential(true);

    let start = std::time::Instant::now();
    let result = nuts.sample(&model, &config).expect("NUTS sampling failed");
    let elapsed = start.elapsed();

    let samples_per_sec = result.samples.len() as f64 / elapsed.as_secs_f64();

    println!(
        "Generated {} samples in {:.3}s ({:.1} samples/sec)",
        result.samples.len(),
        elapsed.as_secs_f64(),
        samples_per_sec
    );

    // Should achieve reasonable performance (>100 samples/sec for simple model)
    assert!(
        samples_per_sec > 100.0,
        "Performance too slow: {samples_per_sec:.1} samples/sec"
    );

    // Check memory stability - run multiple times to check for leaks
    for i in 0..5 {
        let _result = nuts.sample(&model, &config).expect("NUTS sampling failed");
        println!("  Iteration {}: OK", i + 1);
    }

    println!("✓ Performance characteristics test passed");
}
