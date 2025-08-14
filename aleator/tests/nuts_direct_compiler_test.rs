//! Test NUTS integration with direct compiler.

use aleator::autodiff::GradientContext;
use aleator::nuts::{Nuts, NutsAlgorithmConfig};
use aleator_core::{Context, ContextError, Program, auto, distributions::normal};

#[derive(Clone)]
struct SimpleNormalModel;

impl Program<GradientContext> for SimpleNormalModel {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
        // Sample mu from standard normal prior
        let mu = ctx.sample(auto(), &normal(0.0, 1.0))?;

        // Observe data point from Normal(mu, 1.0)
        ctx.observe(auto(), &normal(mu, 1.0), 1.5)?;

        Ok(mu)
    }
}

#[test]
fn test_nuts_with_direct_compiler() {
    // Create NUTS sampler
    let nuts = Nuts::new(0.1).expect("Failed to create NUTS sampler");

    // Configure for quick test
    let config = NutsAlgorithmConfig::new()
        .chains(1)
        .warmup(150) // Minimum required by NUTS
        .samples(10)
        .sequential(true);

    // Create model
    let model = SimpleNormalModel;

    // Run sampling with direct compiler
    let result = nuts.sample(&model, &config);

    // Verify it doesn't crash and produces reasonable results
    match result {
        Ok(samples) => {
            println!("NUTS with direct compiler succeeded!");
            println!("Collected {} samples", samples.samples.len());
            println!(
                "Sample mean: {:.3}",
                samples.samples.iter().sum::<f64>() / samples.samples.len() as f64
            );

            // Basic sanity checks
            assert_eq!(samples.samples.len(), 10);
            assert_eq!(samples.chains.len(), 1);
            assert!(samples.elapsed_secs > 0.0);

            // Check samples are finite
            for sample in &samples.samples {
                assert!(sample.is_finite(), "Sample should be finite");
            }
        }
        Err(e) => {
            panic!("NUTS sampling failed: {e}");
        }
    }
}

#[test]
fn test_program_recording_integration() {
    use aleator::autodiff::graph::{Compiler, record_program_with_dimension};

    let model = SimpleNormalModel;

    // Test that program recording works
    let (graph, dimension) = record_program_with_dimension(&model, 0).expect("Failed to record program");

    println!(
        "Recorded graph with {} nodes and {} parameters",
        graph.num_nodes(),
        dimension
    );

    // Should have 1 parameter (mu)
    assert_eq!(dimension, 1);
    // Graph should have multiple nodes for parameters and operations
    assert!(graph.num_nodes() > 0);

    // Test that compilation works
    let mut compiler = Compiler::new();
    let compiled = compiler.compile(&graph).expect("Failed to compile graph");

    // Test gradient computation
    let params = vec![0.5];
    let (log_prob, gradients) = compiled.compute(&params);

    println!("Log prob: {log_prob}, Gradient: {gradients:?}");

    // Verify results are finite
    assert!(log_prob.is_finite());
    assert_eq!(gradients.len(), 1);
    assert!(gradients[0].is_finite());
}

#[test]
fn test_multiple_chains() {
    let nuts = Nuts::new(0.1).expect("Failed to create NUTS sampler");

    let config = NutsAlgorithmConfig::new()
        .chains(2)
        .warmup(150) // Minimum required by NUTS
        .samples(5)
        .sequential(true); // Run sequentially for reproducible test

    let model = SimpleNormalModel;
    let result = nuts.sample(&model, &config).expect("Sampling failed");

    // Should have 2 chains with 5 samples each = 10 total samples
    assert_eq!(result.chains.len(), 2);
    assert_eq!(result.samples.len(), 10);

    // Each chain should have 5 samples
    for chain in &result.chains {
        assert_eq!(chain.len(), 5);
    }
}
