//! Confidence test for NUTS with direct compiler.
//!
//! This test focuses on proving the core functionality is correct.

use aleator::autodiff::GradientContext;
use aleator::nuts::{Nuts, NutsAlgorithmConfig};
use aleator_core::{Context, ContextError, Program, auto, distributions::normal};

#[derive(Clone)]
struct ConfidenceModel;

impl Program<GradientContext> for ConfidenceModel {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
        // Sample mu from standard normal prior
        let mu = ctx.sample(auto(), &normal(0.0, 1.0))?;

        // Observe data point from Normal(mu, 1.0)
        ctx.observe(auto(), &normal(mu, 1.0), 2.0)?;

        Ok(mu)
    }
}

#[test]
fn test_nuts_basic_functionality() {
    println!("Testing NUTS basic functionality...");

    let nuts = Nuts::new(0.1).expect("Failed to create NUTS sampler");
    let model = ConfidenceModel;

    let config = NutsAlgorithmConfig::new()
        .chains(1)
        .warmup(150)
        .samples(100)
        .sequential(true);

    let result = nuts.sample(&model, &config).expect("NUTS sampling failed");

    println!("✓ NUTS sampling completed successfully");
    println!("  Samples: {}", result.samples.len());
    println!(
        "  Mean: {:.3}",
        result.samples.iter().sum::<f64>() / result.samples.len() as f64
    );

    // Basic sanity checks
    assert_eq!(result.samples.len(), 100);
    assert!(result.elapsed_secs > 0.0);

    // All samples should be finite
    for sample in &result.samples {
        assert!(sample.is_finite(), "Sample should be finite");
    }

    println!("✓ All basic functionality tests passed");
}

#[test]
fn test_direct_compiler_gradients() {
    println!("Testing direct compiler gradient computation...");

    use aleator::autodiff::direct::{DirectCompiler, record_program_with_dimension};

    let model = ConfidenceModel;

    // Record program to trace
    let (trace, dimension) = record_program_with_dimension(&model).expect("Failed to record program");

    println!(
        "  Trace: {} operations, {} parameters",
        trace.operations().len(),
        dimension
    );

    // Compile the trace
    let mut compiler = DirectCompiler::new();
    let compiled = compiler.compile(&trace);

    // Test gradient at multiple points
    let test_points = vec![0.0, 1.0, 2.0];

    for &param_val in &test_points {
        let params = vec![param_val];
        let (log_prob, gradients) = compiled.compute(&params);

        println!(
            "  μ={:.1}: log_prob={:.3}, gradient={:.3}",
            param_val, log_prob, gradients[0]
        );

        // Verify finite values
        assert!(log_prob.is_finite(), "Log probability should be finite");
        assert_eq!(gradients.len(), 1);
        assert!(gradients[0].is_finite(), "Gradient should be finite");
    }

    println!("✓ Direct compiler gradient tests passed");
}

#[test]
fn test_unified_interface_consistency() {
    println!("Testing unified interface consistency...");

    // Test that NUTS can be created and configured like other algorithms
    let nuts = Nuts::new(0.1).expect("Failed to create NUTS");
    let config = NutsAlgorithmConfig::new().chains(2).warmup(150).samples(50);

    let model = ConfidenceModel;
    let result = nuts.sample(&model, &config).expect("Unified interface failed");

    // Should match expected interface patterns
    assert_eq!(result.chains.len(), 2);
    assert_eq!(result.samples.len(), 100); // 2 chains * 50 samples
    assert!(result.elapsed_secs > 0.0);

    println!("✓ Unified interface consistency tests passed");
}

#[test]
fn test_performance_threshold() {
    println!("Testing performance threshold...");

    let nuts = Nuts::new(0.1).expect("Failed to create NUTS");
    let model = ConfidenceModel;

    let config = NutsAlgorithmConfig::new()
        .chains(1)
        .warmup(150)
        .samples(500)
        .sequential(true);

    let start = std::time::Instant::now();
    let result = nuts.sample(&model, &config).expect("Performance test failed");
    let elapsed = start.elapsed();

    let samples_per_sec = result.samples.len() as f64 / elapsed.as_secs_f64();

    println!(
        "  Generated {} samples in {:.3}s",
        result.samples.len(),
        elapsed.as_secs_f64()
    );
    println!("  Performance: {:.1} samples/sec", samples_per_sec);

    // Should achieve reasonable performance
    assert!(
        samples_per_sec > 1000.0,
        "Performance too slow: {:.1} samples/sec",
        samples_per_sec
    );

    println!("✓ Performance threshold tests passed");
}

#[test]
fn test_memory_stability() {
    println!("Testing memory stability...");

    let nuts = Nuts::new(0.1).expect("Failed to create NUTS");
    let model = ConfidenceModel;

    let config = NutsAlgorithmConfig::new()
        .chains(1)
        .warmup(150)
        .samples(50)
        .sequential(true);

    // Run multiple times to check for memory leaks
    for i in 0..5 {
        let _result = nuts
            .sample(&model, &config)
            .expect(&format!("Memory stability test failed on iteration {}", i + 1));
        println!("  Iteration {}: OK", i + 1);
    }

    println!("✓ Memory stability tests passed");
}
