//! Debug test for funnel gradient issue

#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator::autodiff::GradientContext;
use aleator::autodiff::api::distributions::normal;
use aleator::autodiff::compiler::{DifferentiationAlgorithm, ReverseModeAlgorithm, ReverseModeConfig};
use aleator::nuts::integration::program_recorder::record_program_to_graph as record_program_to_trace;
use aleator_core::{ContextError, Program, auto};

#[derive(Clone)]
struct DebugFunnel;

impl Program<GradientContext> for DebugFunnel {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
        // v ~ N(0, 1) - this should be parameter 0
        let v = ctx.sample(auto(), &normal(0.0, 1.0))?;

        // x1 ~ N(0, exp(v)) - this should be parameter 1
        let scale = v.exp(None);
        let _x1 = ctx.sample(auto(), &normal(0.0, scale))?;

        // x2 ~ N(0, exp(v)) - this should be parameter 2
        let _x2 = ctx.sample(auto(), &normal(0.0, scale))?;

        Ok(0.0)
    }
}

#[test]
fn test_funnel_gradient_debug() {
    println!("=== Debugging Funnel Gradient Issue ===\n");

    let model = DebugFunnel;

    // Trace the program to understand the structure
    let trace = record_program_to_trace(&model).expect("Failed to trace program");

    println!("Trace has {} parameters", trace.num_parameters);

    // Compile the graph
    let config = ReverseModeConfig::default();
    let mut slice = ReverseModeAlgorithm::new(config);
    let compiled = slice.compile(trace).expect("Failed to compile");

    // Test at position [1.0, 0.5, -0.5]
    let params = vec![1.0, 0.5, -0.5];
    println!("\nTesting at position: {params:?}");

    let (log_prob, gradients) = compiled.compute(&params);

    println!("Log probability: {log_prob:.10}");
    println!(
        "Gradients: [{:.10}, {:.10}, {:.10}]",
        gradients[0], gradients[1], gradients[2]
    );

    // Compute numerical gradients
    println!("\nNumerical gradients:");
    let h = 1e-6;
    for i in 0..3 {
        let mut params_plus = params.clone();
        let mut params_minus = params.clone();
        params_plus[i] += h;
        params_minus[i] -= h;

        let (lp_plus, _) = compiled.compute(&params_plus);
        let (lp_minus, _) = compiled.compute(&params_minus);

        let numerical = (lp_plus - lp_minus) / (2.0 * h);
        println!(
            "  Param {}: numerical = {:.10}, autodiff = {:.10}, diff = {:.2e}",
            i,
            numerical,
            gradients[i],
            (numerical - gradients[i]).abs()
        );
    }

    // Compute analytical gradients
    println!("\nAnalytical gradients:");
    let v = params[0];
    let x1 = params[1];
    let x2 = params[2];

    // Gradient w.r.t. v
    let grad_v_prior = -v;
    let grad_v_x1 = (x1 * x1).mul_add((-2.0 * v).exp(), -1.0);
    let grad_v_x2 = (x2 * x2).mul_add((-2.0 * v).exp(), -1.0);
    let grad_v_total = grad_v_prior + grad_v_x1 + grad_v_x2;

    // Gradient w.r.t. x1 and x2
    let sigma_sq = (2.0 * v).exp();
    let grad_x1 = -x1 / sigma_sq;
    let grad_x2 = -x2 / sigma_sq;

    println!("  d/dv components:");
    println!("    from prior: {grad_v_prior:.10}");
    println!("    from x1:    {grad_v_x1:.10}");
    println!("    from x2:    {grad_v_x2:.10}");
    println!("    total:      {grad_v_total:.10}");
    println!("  d/dx1: {grad_x1:.10}");
    println!("  d/dx2: {grad_x2:.10}");

    // Compare
    println!("\nComparison:");
    println!(
        "  Param 0 (v):  autodiff = {:.10}, analytical = {:.10}",
        gradients[0], grad_v_total
    );
    println!(
        "  Param 1 (x1): autodiff = {:.10}, analytical = {:.10}",
        gradients[1], grad_x1
    );
    println!(
        "  Param 2 (x2): autodiff = {:.10}, analytical = {:.10}",
        gradients[2], grad_x2
    );

    // Check if autodiff matches analytical (JIT may have small precision differences)
    let tol = 1e-6;
    assert!(
        (gradients[0] - grad_v_total).abs() < tol,
        "Gradient mismatch for v: {} vs {}",
        gradients[0],
        grad_v_total
    );
    assert!(
        (gradients[1] - grad_x1).abs() < tol,
        "Gradient mismatch for x1: {} vs {}",
        gradients[1],
        grad_x1
    );
    assert!(
        (gradients[2] - grad_x2).abs() < tol,
        "Gradient mismatch for x2: {} vs {}",
        gradients[2],
        grad_x2
    );

    println!("\nAll gradients match analytical values! ✓");
}
