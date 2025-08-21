//! Test hierarchical model log probabilities are computed correctly

#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]

use aleator::autodiff::GradientContext;
use aleator::autodiff::api::distributions::normal;
use aleator::autodiff::compiler::{DifferentiationAlgorithm, ReverseModeAlgorithm, ReverseModeConfig};
use aleator::nuts::integration::program_recorder::record_program_to_graph as record_program_to_trace;
use aleator_core::{ContextError, Program};

/// Simple hierarchical model: v ~ N(0,1), x ~ N(0, exp(v))
#[derive(Clone)]
struct SimpleHierarchical;

impl Program<GradientContext> for SimpleHierarchical {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
        // Root parameter with N(0,1) prior
        let v = ctx.sample("v", &normal(0.0, 1.0))?;

        // Hierarchical parameter conditioned on v
        let scale = v.exp(None);
        let _x = ctx.sample("x", &normal(0.0, scale))?;

        Ok(0.0)
    }
}

#[test]
fn test_hierarchical_log_prob() {
    println!("\n=== Testing Hierarchical Model Log Probability ===\n");

    let model = SimpleHierarchical;
    let trace = record_program_to_trace(&model).expect("Failed to trace");
    let config = ReverseModeConfig::default();
    let mut slice = ReverseModeAlgorithm::new(config);
    let compiled = slice.compile(trace).expect("Failed to compile");

    // Test at v=0.5, x=1.0
    let v = 0.5;
    let x = 1.0;
    let params = vec![v, x];

    let (log_prob, gradients) = compiled.compute(&params);

    // Expected log probability calculation:
    // log p(v) = -0.5 * v² - 0.5 * log(2π)
    let log_p_v = (-0.5 * v).mul_add(v, -(0.5 * (2.0 * std::f64::consts::PI).ln()));

    // log p(x|v) = -0.5 * (x/σ)² - log(σ) - 0.5 * log(2π)
    // where σ = exp(v)
    let sigma = v.exp();
    let log_p_x_given_v = 0.5f64.mul_add(
        -(2.0 * std::f64::consts::PI).ln(),
        (-0.5 * (x / sigma)).mul_add(x / sigma, -sigma.ln()),
    );

    // Total log probability
    let expected_log_prob = log_p_v + log_p_x_given_v;

    println!("Parameters: v={v}, x={x}");
    println!("  σ = exp(v) = {sigma:.6}");
    println!();
    println!("Expected components:");
    println!("  log p(v) = {log_p_v:.10}");
    println!("  log p(x|v) = {log_p_x_given_v:.10}");
    println!("  Total = {expected_log_prob:.10}");
    println!();
    println!("Computed:");
    println!("  Total log prob = {log_prob:.10}");
    println!("  Difference = {:.10}", log_prob - expected_log_prob);

    if (log_prob - expected_log_prob).abs() > 1e-7 {
        println!("  ❌ MISMATCH!");
        panic!("Log probability mismatch: expected {expected_log_prob}, got {log_prob}");
    } else {
        println!("  ✓ Correct!");
    }

    // Also check gradients
    println!("\nGradients:");

    // Expected gradient w.r.t. v:
    // ∂/∂v [log p(v) + log p(x|v)]
    // = -v + ∂/∂v[-0.5*(x/exp(v))² - v]
    // = -v + x²*exp(-2v) - 1
    let expected_grad_v = (x * x).mul_add((-2.0 * v).exp(), -v) - 1.0;

    // Expected gradient w.r.t. x:
    // ∂/∂x [log p(x|v)] = -x/σ²
    let expected_grad_x = -x / (sigma * sigma);

    println!(
        "  ∂/∂v: computed = {:.10}, expected = {:.10}",
        gradients[0], expected_grad_v
    );
    println!(
        "  ∂/∂x: computed = {:.10}, expected = {:.10}",
        gradients[1], expected_grad_x
    );

    let grad_v_error = (gradients[0] - expected_grad_v).abs();
    let grad_x_error = (gradients[1] - expected_grad_x).abs();

    if grad_v_error > 1e-7 || grad_x_error > 1e-7 {
        println!("  ❌ Gradient mismatch!");
        assert!(
            grad_v_error <= 1e-7,
            "Gradient w.r.t. v mismatch: expected {}, got {}",
            expected_grad_v,
            gradients[0]
        );
        assert!(
            grad_x_error <= 1e-7,
            "Gradient w.r.t. x mismatch: expected {}, got {}",
            expected_grad_x,
            gradients[1]
        );
    } else {
        println!("  ✓ Gradients correct!");
    }
}

/// Test with multiple hierarchical levels
#[derive(Clone)]
struct DeepHierarchical;

impl Program<GradientContext> for DeepHierarchical {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
        // Root: a ~ N(0, 1)
        let a = ctx.sample("a", &normal(0.0, 1.0))?;

        // Level 1: b ~ N(a, 1)
        let _b = ctx.sample("b", &normal(a, 1.0))?;

        // Level 2: c ~ N(0, exp(a))
        let scale = a.exp(None);
        let _c = ctx.sample("c", &normal(0.0, scale))?;

        Ok(0.0)
    }
}

#[test]
fn test_deep_hierarchical() {
    println!("\n=== Testing Deep Hierarchical Model ===\n");

    let model = DeepHierarchical;
    let trace = record_program_to_trace(&model).expect("Failed to trace");
    let config = ReverseModeConfig::default();
    let mut slice = ReverseModeAlgorithm::new(config);
    let compiled = slice.compile(trace).expect("Failed to compile");

    let a = 0.3;
    let b = 0.5;
    let c = -0.2;
    let params = vec![a, b, c];

    let (log_prob, _gradients) = compiled.compute(&params);

    // Expected log probabilities
    let log_p_a = (-0.5 * a).mul_add(a, -(0.5 * (2.0 * std::f64::consts::PI).ln()));
    let log_p_b_given_a = (-0.5 * (b - a)).mul_add(b - a, -(0.5 * (2.0 * std::f64::consts::PI).ln()));
    let sigma_c = a.exp();
    let log_p_c_given_a = 0.5f64.mul_add(
        -(2.0 * std::f64::consts::PI).ln(),
        (-0.5 * (c / sigma_c)).mul_add(c / sigma_c, -sigma_c.ln()),
    );

    let expected = log_p_a + log_p_b_given_a + log_p_c_given_a;

    println!("Parameters: a={a}, b={b}, c={c}");
    println!("Expected:");
    println!("  log p(a) = {log_p_a:.10}");
    println!("  log p(b|a) = {log_p_b_given_a:.10}");
    println!("  log p(c|a) = {log_p_c_given_a:.10}");
    println!("  Total = {expected:.10}");
    println!();
    println!("Computed: {log_prob:.10}");
    println!("Difference: {:.10}", log_prob - expected);

    assert!(
        (log_prob - expected).abs() < 1e-5,
        "Deep hierarchical log probability mismatch"
    );
    println!("✓ Deep hierarchical model correct!");
}
