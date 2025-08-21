//! Investigate why numerical gradient differs from analytical

#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator::autodiff::GradientContext;
use aleator::autodiff::api::distributions::normal;
use aleator::autodiff::compiler::{DifferentiationAlgorithm, ReverseModeAlgorithm, ReverseModeConfig};
use aleator::nuts::integration::program_recorder::record_program_to_graph as record_program_to_trace;
use aleator_core::{ContextError, Program, auto};

#[derive(Clone)]
struct FunnelForInvestigation;

impl Program<GradientContext> for FunnelForInvestigation {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
        let v = ctx.sample(auto(), &normal(0.0, 1.0))?;
        let scale = v.exp(None);
        let _x1 = ctx.sample(auto(), &normal(0.0, scale))?;
        let _x2 = ctx.sample(auto(), &normal(0.0, scale))?;
        Ok(0.0)
    }
}

#[test]
fn investigate_numerical_gradient_issue() {
    println!("=== Investigating Numerical Gradient Issue ===\n");

    let model = FunnelForInvestigation;
    let trace = record_program_to_trace(&model).expect("Failed to trace");
    let config = ReverseModeConfig::default();
    let mut slice = ReverseModeAlgorithm::new(config);
    let compiled = slice.compile(trace).expect("Failed to compile");

    let v = 1.0;
    let x1 = 0.5;
    let x2 = -0.5;
    let params = vec![v, x1, x2];

    // Get the log probability at the test point
    let (log_prob_center, gradients) = compiled.compute(&params);
    println!("At position [{v}, {x1}, {x2}]:");
    println!("  Log prob: {log_prob_center:.10}");
    println!("  Autodiff gradient w.r.t. v: {:.10}", gradients[0]);

    // Now let's manually compute the numerical gradient for v
    println!("\nDetailed numerical gradient computation for v:");

    let h = 1e-6;

    // Forward step: v + h
    let params_plus = vec![v + h, x1, x2];
    let (log_prob_plus, _) = compiled.compute(&params_plus);
    println!("  At v + h = {:.10}:", v + h);
    println!("    Log prob: {log_prob_plus:.10}");

    // Backward step: v - h
    let params_minus = vec![v - h, x1, x2];
    let (log_prob_minus, _) = compiled.compute(&params_minus);
    println!("  At v - h = {:.10}:", v - h);
    println!("    Log prob: {log_prob_minus:.10}");

    // Compute numerical gradient
    let numerical_grad = (log_prob_plus - log_prob_minus) / (2.0 * h);
    println!(
        "\n  Numerical gradient: ({:.10} - {:.10}) / {:.10}",
        log_prob_plus,
        log_prob_minus,
        2.0 * h
    );
    println!(
        "                    = {:.10} / {:.10}",
        log_prob_plus - log_prob_minus,
        2.0 * h
    );
    println!("                    = {numerical_grad:.10}");

    // Let's also compute what we expect analytically
    println!("\nExpected analytical computation:");

    // For v + h
    let v_plus = v + h;
    let log_p_v_plus = (-0.5 * v_plus).mul_add(v_plus, -(0.5 * (2.0 * std::f64::consts::PI).ln()));
    let sigma_plus = v_plus.exp();
    let log_p_x1_plus = 0.5f64.mul_add(
        -(2.0 * std::f64::consts::PI).ln(),
        -0.5 * x1 * x1 / (sigma_plus * sigma_plus) - sigma_plus.ln(),
    );
    let log_p_x2_plus = 0.5f64.mul_add(
        -(2.0 * std::f64::consts::PI).ln(),
        -0.5 * x2 * x2 / (sigma_plus * sigma_plus) - sigma_plus.ln(),
    );
    let expected_plus = log_p_v_plus + log_p_x1_plus + log_p_x2_plus;

    // For v - h
    let v_minus = v - h;
    let log_p_v_minus = (-0.5 * v_minus).mul_add(v_minus, -(0.5 * (2.0 * std::f64::consts::PI).ln()));
    let sigma_minus = v_minus.exp();
    let log_p_x1_minus = 0.5f64.mul_add(
        -(2.0 * std::f64::consts::PI).ln(),
        -0.5 * x1 * x1 / (sigma_minus * sigma_minus) - sigma_minus.ln(),
    );
    let log_p_x2_minus = 0.5f64.mul_add(
        -(2.0 * std::f64::consts::PI).ln(),
        -0.5 * x2 * x2 / (sigma_minus * sigma_minus) - sigma_minus.ln(),
    );
    let expected_minus = log_p_v_minus + log_p_x1_minus + log_p_x2_minus;

    let expected_numerical = (expected_plus - expected_minus) / (2.0 * h);

    println!("  Expected log_prob at v+h: {expected_plus:.10}");
    println!("  Expected log_prob at v-h: {expected_minus:.10}");
    println!("  Expected numerical gradient: {expected_numerical:.10}");

    // Compare what we got vs what we expected
    println!("\nDiscrepancy analysis:");
    println!(
        "  Actual log_prob(v+h) - Expected: {:.10}",
        log_prob_plus - expected_plus
    );
    println!(
        "  Actual log_prob(v-h) - Expected: {:.10}",
        log_prob_minus - expected_minus
    );

    if (log_prob_plus - expected_plus).abs() > 1e-10 || (log_prob_minus - expected_minus).abs() > 1e-10 {
        println!("\n⚠️ The compiled model is NOT computing the expected log probabilities!");
        println!("This suggests there's an issue with how the autodiff graph is being constructed or evaluated.");
    }

    // Check the analytical gradient formula
    let analytical_grad = (x2 * x2).mul_add((-2.0 * v).exp(), (x1 * x1).mul_add((-2.0 * v).exp(), -v) - 1.0) - 1.0;
    println!("\nAnalytical gradient (direct formula): {analytical_grad:.10}");
    println!("Autodiff gradient:                     {:.10}", gradients[0]);
    println!(
        "Difference:                            {:.10}",
        (analytical_grad - gradients[0]).abs()
    );
}
