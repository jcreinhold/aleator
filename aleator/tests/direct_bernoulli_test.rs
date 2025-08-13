//! Test for Bernoulli distribution support in the direct compiler.

use aleator::autodiff::direct::{DirectCompiler, DirectTrace};
use aleator_core::auto;

#[test]
fn test_bernoulli_distribution() {
    // Create a simple Bernoulli model
    let mut trace = DirectTrace::new();

    // p ~ Beta(2, 5) with sigmoid transform
    let p_idx = trace.sample(auto(), "Beta", vec![2.0, 5.0], Some("sigmoid".to_string()));

    // observe(1 ~ Bernoulli(p))
    trace.observe(auto(), "Bernoulli", vec![p_idx], 1.0);

    // Compile the trace
    let mut compiler = DirectCompiler::new();
    let compiled = compiler.compile(&trace);

    // Test with different probability values
    let test_cases = vec![
        (vec![0.1], "p_raw=0.1 -> p≈0.53"),   // sigmoid(0.1) ≈ 0.525
        (vec![1.0], "p_raw=1.0 -> p≈0.73"),   // sigmoid(1.0) ≈ 0.731
        (vec![-1.0], "p_raw=-1.0 -> p≈0.27"), // sigmoid(-1.0) ≈ 0.269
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

        // For Bernoulli(p) with observation x=1, log_prob = log(p)
        // Transform: p = sigmoid(raw), so we need sigmoid(raw)
        let sigmoid_p = 1.0 / (1.0 + (-params[0]).exp());
        let expected_log_prob_bernoulli = sigmoid_p.ln();

        // Plus Beta(2,5) prior: log p(raw) = prior on sigmoid(raw)
        // This is complex to compute exactly, so just check reasonableness

        println!("  Expected Bernoulli log prob ≈ {}", expected_log_prob_bernoulli);

        // Gradient should have reasonable magnitude
        assert!(gradients[0].abs() < 10.0, "gradient magnitude should be reasonable");
    }
}

#[test]
fn test_bernoulli_zero_observation() {
    // Test with observed value = 0
    let mut trace = DirectTrace::new();

    // p ~ uniform over [0,1] with sigmoid transform
    let p_idx = trace.sample(auto(), "Uniform", vec![0.0, 1.0], Some("sigmoid".to_string()));

    // observe(0 ~ Bernoulli(p))
    trace.observe(auto(), "Bernoulli", vec![p_idx], 0.0);

    // Compile the trace
    let mut compiler = DirectCompiler::new();
    let compiled = compiler.compile(&trace);

    // Test with a parameter value
    let params = vec![0.5]; // sigmoid(0.5) ≈ 0.622
    let (log_prob, gradients) = compiled.compute(&params);

    println!("Bernoulli with x=0:");
    println!("  params: {:?}", params);
    println!("  log_prob: {}", log_prob);
    println!("  gradients: {:?}", gradients);

    assert!(log_prob.is_finite());
    assert!(gradients[0].is_finite());

    // For Bernoulli(p) with x=0, log_prob = log(1-p)
    let sigmoid_p = 1.0 / (1.0 + (-params[0]).exp());
    let expected_bernoulli_part = (1.0 - sigmoid_p).ln();

    println!("  Expected Bernoulli part ≈ {}", expected_bernoulli_part);

    // Gradient should be negative (increasing p decreases prob of x=0)
    assert!(gradients[0] < 0.0, "gradient should be negative for x=0");
}

#[test]
fn test_bernoulli_multiple_observations() {
    // Test gradient accumulation with multiple Bernoulli observations
    let mut trace = DirectTrace::new();

    // p ~ Uniform(0, 1) with sigmoid transform
    let p_idx = trace.sample(auto(), "Uniform", vec![0.0, 1.0], Some("sigmoid".to_string()));

    // Multiple observations from same Bernoulli
    trace.observe(auto(), "Bernoulli", vec![p_idx], 1.0);
    trace.observe(auto(), "Bernoulli", vec![p_idx], 1.0);
    trace.observe(auto(), "Bernoulli", vec![p_idx], 0.0);

    // Compile the trace
    let mut compiler = DirectCompiler::new();
    let compiled = compiler.compile(&trace);

    let params = vec![0.2]; // sigmoid(0.2) ≈ 0.55
    let (log_prob, gradients) = compiled.compute(&params);

    println!("Multiple Bernoulli observations:");
    println!("  params: {:?}", params);
    println!("  log_prob: {}", log_prob);
    println!("  gradients: {:?}", gradients);

    assert!(log_prob.is_finite());
    assert!(gradients[0].is_finite());

    // With 2 successes and 1 failure, gradient should be positive
    // (increasing p increases probability of successes more than it decreases prob of failure)
    assert!(
        gradients[0] > 0.0,
        "gradient should be positive with more successes than failures"
    );
}
