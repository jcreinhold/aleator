//! Test for Uniform distribution support in the direct compiler.

use aleator::autodiff::direct::{DirectCompiler, DirectTrace};
use aleator_core::auto;

#[test]
fn test_uniform_distribution() {
    // Create a simple Uniform model
    let mut trace = DirectTrace::new();

    // x ~ Uniform(0, 1)
    let x_idx = trace.sample(auto(), "Uniform", vec![0.0, 1.0], None);

    // observe(0.7 ~ Uniform(x, 1))
    trace.observe(auto(), "Uniform", vec![x_idx], 0.7);

    // Compile the trace
    let mut compiler = DirectCompiler::new();
    let compiled = compiler.compile(&trace);

    // Test with different parameter values
    let test_cases = vec![
        (vec![0.3], "x=0.3"), // 0.7 is in [0.3, 1]
        (vec![0.5], "x=0.5"), // 0.7 is in [0.5, 1]
        (vec![0.6], "x=0.6"), // 0.7 is in [0.6, 1]
    ];

    for (params, description) in test_cases {
        let (log_prob, gradients) = compiled.compute(&params);

        println!("{}: log_prob={}, grad={:?}", description, log_prob, gradients);

        // Verify results are finite
        assert!(log_prob.is_finite(), "log_prob should be finite for {}", description);
        assert!(
            gradients[0].is_finite(),
            "gradient should be finite for {}",
            description
        );

        // For Uniform(x, 1), width = 1 - x
        // log_prob = -log(1 - x)
        // d/dx log_prob = 1/(1 - x)
        let expected_log_prob = -(1.0 - params[0]).ln();
        let _expected_grad = 1.0 / (1.0 - params[0]);

        // Check that values are approximately correct
        assert!(
            (log_prob - expected_log_prob).abs() < 0.1,
            "log_prob mismatch: got {}, expected {}",
            log_prob,
            expected_log_prob
        );

        // Gradient should be positive (narrowing the interval increases density)
        assert!(gradients[0] > 0.0, "gradient should be positive");
    }
}

#[test]
fn test_uniform_with_both_bounds() {
    // Create a model with both bounds as parameters
    let mut trace = DirectTrace::new();

    // min ~ Uniform(0, 0.5)
    let min_idx = trace.sample(auto(), "Uniform", vec![0.0, 0.5], None);
    // max ~ Uniform(0.5, 1)
    let max_idx = trace.sample(auto(), "Uniform", vec![0.5, 1.0], None);

    // observe(0.4 ~ Uniform(min, max))
    trace.observe(auto(), "Uniform", vec![min_idx, max_idx], 0.4);

    // Compile the trace
    let mut compiler = DirectCompiler::new();
    let compiled = compiler.compile(&trace);

    // Test with parameters that make 0.4 valid (min < 0.4 < max)
    let params = vec![0.2, 0.7]; // min=0.2, max=0.7
    let (log_prob, gradients) = compiled.compute(&params);

    println!("Uniform with both bounds:");
    println!("  params: {:?}", params);
    println!("  log_prob: {}", log_prob);
    println!("  gradients: {:?}", gradients);

    assert!(log_prob.is_finite());
    assert!(gradients.iter().all(|g| g.is_finite()));

    // For Uniform(min, max), width = max - min
    // d/dmin log_prob = 1/width (positive - narrowing from below increases density)
    // d/dmax log_prob = -1/width (negative - widening from above decreases density)
    assert!(gradients[0] > 0.0, "min gradient should be positive");
    assert!(gradients[1] < 0.0, "max gradient should be negative");
}
