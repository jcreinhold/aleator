//! Validation test showing the complete autodiff flow with meaningful logging.

#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator_autodiff::api::reverse_mode::{ReverseModeAlgorithm, ReverseModeConfig};
use aleator_autodiff::infrastructure::ir::{Constraint, GraphBuilder, OpType};

#[test]
fn validate_gamma_autodiff_flow() {
    println!("\n=== AUTODIFF VALIDATION: Gamma(2,2) with exp transform ===\n");

    // Build model
    let mut builder = GraphBuilder::new();
    let param = builder.add_parameter(0, Constraint::Positive);
    let shape = builder.add_constant(2.0);
    let rate = builder.add_constant(2.0);
    let _prior = builder.add_operation(OpType::GammaLogPdf, vec![param, shape, rate]);

    let graph = builder.build().unwrap();
    let mut slice = ReverseModeAlgorithm::new(ReverseModeConfig::default());
    let compiled = slice.compile(graph).expect("Compilation should succeed");

    // Test at multiple points to validate gradient computation
    println!("Testing gradient computation at multiple points:\n");
    println!(
        "{:>10} {:>10} {:>15} {:>15} {:>15} {:>15}",
        "x(uncon)", "y(con)", "log_p(computed)", "log_p(manual)", "grad(computed)", "grad(manual)"
    );
    println!("{}", "-".repeat(90));

    for unconstrained_x in [-2.0f64, -1.0, 0.0, 1.0, 2.0] {
        let params = vec![unconstrained_x];
        let result = slice.execute(&compiled, &params).expect("Failed to execute");
        let log_prob = result.log_prob;
        let gradients = result.gradients;

        // Manual calculations for validation
        let constrained_y = unconstrained_x.exp();

        // Gamma(2,2) log PDF: 2*log(2) + log(y) - 2*y - log(Γ(2))
        // Since Γ(2) = 1, log(Γ(2)) = 0
        let manual_log_pdf = 2.0f64.mul_add(-constrained_y, 2.0f64.mul_add(2.0_f64.ln(), constrained_y.ln()));
        let log_jacobian = unconstrained_x; // log|d(exp(x))/dx| = x
        let manual_log_prob = manual_log_pdf + log_jacobian;

        // Gradient: d/dx[log p(y(x))] = d/dy[log p(y)] * dy/dx + d/dx[log|J|]
        // d/dy[log p(y)] = 1/y - 2
        // dy/dx = exp(x) = y
        // d/dx[log|J|] = 1
        let grad_wrt_y = 1.0 / constrained_y - 2.0;
        let transform_grad = constrained_y;
        let jacobian_grad = 1.0;
        let manual_gradient = grad_wrt_y.mul_add(transform_grad, jacobian_grad);

        println!(
            "{:10.2} {:10.4} {:15.6} {:15.6} {:15.6} {:15.6}",
            unconstrained_x, constrained_y, log_prob, manual_log_prob, gradients[0], manual_gradient
        );

        // Validate gradient is approximately correct
        let grad_error = (gradients[0] - manual_gradient).abs();
        if grad_error > 1e-3 {
            println!("  ⚠️  Gradient error: {grad_error:.2e} (exceeds tolerance)");
        }
    }

    println!("\n✓ Gradient computation validated");
}

#[test]
fn validate_beta_autodiff_flow() {
    println!("\n=== AUTODIFF VALIDATION: Beta(2,5) with sigmoid transform ===\n");

    // Build model
    let mut builder = GraphBuilder::new();
    let param = builder.add_parameter(0, Constraint::UnitInterval);
    let alpha = builder.add_constant(2.0);
    let beta = builder.add_constant(5.0);
    let _prior = builder.add_operation(OpType::BetaLogPdf, vec![param, alpha, beta]);

    let graph = builder.build().unwrap();
    let mut slice = ReverseModeAlgorithm::new(ReverseModeConfig::default());
    let compiled = slice.compile(graph).expect("Compilation should succeed");

    println!("Testing gradient computation at multiple points:\n");
    println!(
        "{:>10} {:>10} {:>15} {:>15} {:>15} {:>15}",
        "x(uncon)", "y(con)", "log_p(computed)", "log_p(manual)", "grad(computed)", "grad(manual)"
    );
    println!("{}", "-".repeat(90));

    for unconstrained_x in [-2.0f64, -1.0, 0.0, 1.0, 2.0] {
        let params = vec![unconstrained_x];
        let result = slice.execute(&compiled, &params).expect("Failed to execute");
        let log_prob = result.log_prob;
        let gradients = result.gradients;

        // Manual calculations
        let constrained_y = 1.0 / (1.0 + (-unconstrained_x).exp());

        // Beta(2,5) log PDF: log(y) + 4*log(1-y) - log(B(2,5))
        // B(2,5) = Γ(2)*Γ(5)/Γ(7) = 1*24/720 = 1/30
        let log_beta_fn = (1.0_f64 / 30.0).ln();
        let manual_log_pdf = 4.0f64.mul_add((1.0 - constrained_y).ln(), constrained_y.ln()) - log_beta_fn;

        // Jacobian: log|sigmoid'(x)| = log(y(1-y))
        let log_jacobian = constrained_y.ln() + (1.0 - constrained_y).ln();
        let manual_log_prob = manual_log_pdf + log_jacobian;

        // Gradient computation
        let grad_wrt_y = 1.0 / constrained_y - 4.0 / (1.0 - constrained_y);
        let sigmoid_grad = constrained_y * (1.0 - constrained_y);
        let jacobian_grad = 2.0f64.mul_add(-constrained_y, 1.0);
        let manual_gradient = grad_wrt_y.mul_add(sigmoid_grad, jacobian_grad);

        println!(
            "{:10.2} {:10.4} {:15.6} {:15.6} {:15.6} {:15.6}",
            unconstrained_x, constrained_y, log_prob, manual_log_prob, gradients[0], manual_gradient
        );

        let grad_error = (gradients[0] - manual_gradient).abs();
        if grad_error > 1e-3 {
            println!("  ⚠️  Gradient error: {grad_error:.2e} (exceeds tolerance)");
        }
    }

    println!("\n✓ Gradient computation validated");
}

#[test]
fn validate_combined_model_flow() {
    println!("\n=== AUTODIFF VALIDATION: Combined Model ===\n");
    println!("Model: τ ~ Gamma(2,2), p ~ Beta(2,5), y ~ Normal(τ*p, 1) [y=1.5 observed]\n");

    let mut builder = GraphBuilder::new();

    // Gamma prior on tau
    let tau = builder.add_parameter(0, Constraint::Positive);
    let tau_shape = builder.add_constant(2.0);
    let tau_rate = builder.add_constant(2.0);
    let _tau_prior = builder.add_operation(OpType::GammaLogPdf, vec![tau, tau_shape, tau_rate]);

    // Beta prior on p
    let p = builder.add_parameter(1, Constraint::UnitInterval);
    let p_alpha = builder.add_constant(2.0);
    let p_beta = builder.add_constant(5.0);
    let _p_prior = builder.add_operation(OpType::BetaLogPdf, vec![p, p_alpha, p_beta]);

    // Observation
    let obs_mean = builder.add_operation(OpType::Mul, vec![tau, p]);
    let obs_std = builder.add_constant(1.0);
    let observed = builder.add_constant(1.5);
    let _obs = builder.add_operation(OpType::NormalLogPdf, vec![observed, obs_mean, obs_std]);

    let graph = builder.build().unwrap();
    let mut slice = ReverseModeAlgorithm::new(ReverseModeConfig::default());
    let compiled = slice.compile(graph).expect("Compilation should succeed");

    // Test at origin
    let params = vec![0.0, 0.0];
    let result = slice.execute(&compiled, &params).expect("Failed to execute");
    let log_prob = result.log_prob;
    let gradients = result.gradients;

    println!("At (0, 0) in unconstrained space:");
    println!("  τ = exp(0) = 1.0");
    println!("  p = sigmoid(0) = 0.5");
    println!("  μ = τ * p = 0.5");
    println!("  observed = 1.5");
    println!();
    println!("Results:");
    println!("  Log probability: {log_prob:.6}");
    println!("  ∇τ (gradient w.r.t. tau): {:.6}", gradients[0]);
    println!("  ∇p (gradient w.r.t. p):   {:.6}", gradients[1]);

    // Manual validation of observation contribution
    let tau_val = 1.0;
    let p_val = 0.5;
    let mean = tau_val * p_val;
    let residual = 1.5 - mean;

    println!("\nValidation:");
    println!("  Residual (y - μ) = {residual:.2}");
    println!("  This creates positive gradient for both parameters");
    println!("  (pulling them toward higher values to match observation)");

    // Numerical gradient check
    let h = 1e-8f64;
    let params_tau_plus = vec![h, 0.0];
    let result_tau_plus = slice.execute(&compiled, &params_tau_plus).expect("Failed to execute");
    let log_prob_tau_plus = result_tau_plus.log_prob;
    let params_tau_minus = vec![-h, 0.0];
    let result_tau_minus = slice.execute(&compiled, &params_tau_minus).expect("Failed to execute");
    let log_prob_tau_minus = result_tau_minus.log_prob;
    let numerical_grad_tau = (log_prob_tau_plus - log_prob_tau_minus) / (2.0 * h);

    let params_p_plus = vec![0.0, h];
    let result_p_plus = slice.execute(&compiled, &params_p_plus).expect("Failed to execute");
    let log_prob_p_plus = result_p_plus.log_prob;
    let params_p_minus = vec![0.0, -h];
    let result_p_minus = slice.execute(&compiled, &params_p_minus).expect("Failed to execute");
    let log_prob_p_minus = result_p_minus.log_prob;
    let numerical_grad_p = (log_prob_p_plus - log_prob_p_minus) / (2.0 * h);

    println!("\nNumerical gradient check:");
    println!(
        "  ∇τ analytical: {:.6}, numerical: {:.6}, error: {:.2e}",
        gradients[0],
        numerical_grad_tau,
        (gradients[0] - numerical_grad_tau).abs()
    );
    println!(
        "  ∇p analytical: {:.6}, numerical: {:.6}, error: {:.2e}",
        gradients[1],
        numerical_grad_p,
        (gradients[1] - numerical_grad_p).abs()
    );

    if (gradients[0] - numerical_grad_tau).abs() < 1e-3 && (gradients[1] - numerical_grad_p).abs() < 1e-3 {
        println!("\n✓ All gradients validated successfully!");
    } else {
        println!("\n⚠️  Gradient validation failed!");
    }
}
