//! Test for the direct compiler with transform support.

use aleator::autodiff::direct::{DirectCompiler, DirectTrace};
use aleator_core::auto;

#[test]
fn test_direct_compiler_gamma_distribution() {
    // Create trace for: alpha ~ Gamma(2, 1); observe(3.0 ~ Gamma(alpha, 1))
    let mut trace = DirectTrace::new();

    // Sample alpha from Gamma(2, 1) with exp transform
    let alpha_idx = trace.sample(auto(), "Gamma", vec![2.0, 1.0], Some("exp".to_string()));

    // Observe 3.0 from Gamma(alpha, 1)
    trace.observe(auto(), "Gamma", vec![alpha_idx], 3.0);

    // Compile the trace
    let mut compiler = DirectCompiler::new();
    let compiled = compiler.compile(&trace);

    // Test at a specific point (unconstrained space)
    // exp(0.5) ≈ 1.65 for the constrained value
    let (log_prob, gradients) = compiled.compute(&[0.5]);

    println!("Gamma test:");
    println!("  Unconstrained param: 0.5");
    println!("  Constrained param (exp(0.5)): {}", 0.5_f64.exp());
    println!("  Log prob: {}", log_prob);
    println!("  Gradient: {}", gradients[0]);

    // Basic sanity check - log prob should be finite
    assert!(log_prob.is_finite());
    assert!(gradients[0].is_finite());
}

#[test]
fn test_direct_compiler_beta_distribution() {
    // Create trace for: p ~ Beta(2, 5); observe(0.3 ~ Bernoulli(p))
    let mut trace = DirectTrace::new();

    // Sample p from Beta(2, 5) with sigmoid transform
    let p_idx = trace.sample(auto(), "Beta", vec![2.0, 5.0], Some("sigmoid".to_string()));

    // For simplicity, observe from another Beta (Bernoulli would need discrete support)
    // Note: This is just testing the compilation, not a real model
    trace.observe(auto(), "Beta", vec![p_idx], 0.3);

    // Compile the trace
    let mut compiler = DirectCompiler::new();
    let compiled = compiler.compile(&trace);

    // Test at a specific point (unconstrained space)
    // sigmoid(0.0) = 0.5 for the constrained value
    let (log_prob, gradients) = compiled.compute(&[0.0]);

    println!("\nBeta test:");
    println!("  Unconstrained param: 0.0");
    println!("  Constrained param (sigmoid(0.0)): {}", 1.0 / (1.0 + 1.0));
    println!("  Log prob: {}", log_prob);
    println!("  Gradient: {}", gradients[0]);

    // Basic sanity check
    assert!(log_prob.is_finite());
    assert!(gradients[0].is_finite());
}

#[test]
fn test_direct_compiler_mixed_transforms() {
    // Create trace with both exp and sigmoid transforms
    let mut trace = DirectTrace::new();

    // Sample from Gamma with exp transform
    let sigma_idx = trace.sample(auto(), "Gamma", vec![3.0, 2.0], Some("exp".to_string()));

    // Sample from Beta with sigmoid transform
    let _p_idx = trace.sample(auto(), "Beta", vec![2.0, 2.0], Some("sigmoid".to_string()));

    // Observe from Normal using the Gamma parameter as sigma
    // We'll use a constant mu=0 by not having a mu parameter
    trace.observe(auto(), "Normal", vec![sigma_idx], 1.5);

    // Compile the trace
    let mut compiler = DirectCompiler::new();
    let compiled = compiler.compile(&trace);

    // Test at specific points
    let (log_prob, gradients) = compiled.compute(&[0.3, -0.5]);

    println!("\nMixed transforms test:");
    println!("  Gamma unconstrained: 0.3, constrained: {}", 0.3_f64.exp());
    println!(
        "  Beta unconstrained: -0.5, constrained: {}",
        1.0 / (1.0 + (-(-0.5_f64)).exp())
    );
    println!("  Log prob: {}", log_prob);
    println!("  Gradients: {:?}", gradients);

    assert!(log_prob.is_finite());
    assert!(gradients.iter().all(|g| g.is_finite()));
}
