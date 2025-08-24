//! Debug test to understand the Jacobian issue.

#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]

use aleator_autodiff::api::reverse_mode::{ReverseModeAlgorithm, ReverseModeConfig};
use aleator_autodiff::infrastructure::ir::{Constraint, GraphBuilder, OpType};

#[test]
fn debug_simple_gamma() {
    let mut builder = GraphBuilder::new();

    // Set up a parameter with Positive constraint (exp transform)
    let param = builder.add_parameter(0, Constraint::Positive);
    let shape = builder.add_constant(2.0);
    let rate = builder.add_constant(2.0);

    // Add Gamma prior
    let _prior = builder.add_operation(OpType::GammaLogPdf, vec![param, shape, rate]);

    let graph = builder.build().unwrap();
    let config = ReverseModeConfig::default();
    let mut slice = ReverseModeAlgorithm::new(config);
    let compiled = slice.compile(graph).expect("Failed to compile");

    // Test at various points
    for unconstrained_x in [-2.0f64, -1.0, 0.0, 1.0, 2.0] {
        let params = vec![unconstrained_x];
        let result = slice.execute(&compiled, &params).expect("Failed to execute");
        let log_prob = result.log_prob;
        let gradients = result.gradients;

        let constrained_y = unconstrained_x.exp();

        // Manual calculation
        // Gamma(2,2) log PDF: α*log(β) - log(Γ(α)) + (α-1)*log(x) - β*x
        // = 2*log(2) - log(Γ(2)) + 1*log(y) - 2*y
        // = 2*log(2) - 0 + log(y) - 2*y  (since Γ(2) = 1)
        let manual_log_pdf = 2.0f64.mul_add(-constrained_y, 2.0f64.mul_add(2.0_f64.ln(), constrained_y.ln()));

        // Jacobian adjustment: log|dy/dx| = log(exp(x)) = x
        let log_jacobian = unconstrained_x;
        let manual_log_prob = manual_log_pdf + log_jacobian;

        // Manual gradient calculation
        // d/dx[log p(y(x))] = d/dy[log p(y)] * dy/dx + d/dx[log|J|]
        // d/dy[log p(y)] = (α-1)/y - β = 1/y - 2
        let grad_wrt_y = 1.0 / constrained_y - 2.0;
        // dy/dx = exp(x) = y
        let transform_grad = constrained_y;
        // d/dx[log|J|] = d/dx[x] = 1
        let jacobian_grad = 1.0;
        let manual_gradient = grad_wrt_y.mul_add(transform_grad, jacobian_grad);

        println!("\nx = {unconstrained_x:.2}, y = exp(x) = {constrained_y:.4}");
        println!("  Computed log prob: {log_prob:.6}");
        println!("  Manual log prob:   {manual_log_prob:.6}");
        println!("  Log prob error:    {:.2e}", (log_prob - manual_log_prob).abs());
        println!("  Computed gradient: {:.6}", gradients[0]);
        println!("  Manual gradient:   {manual_gradient:.6}");
        println!("  Gradient error:    {:.2e}", (gradients[0] - manual_gradient).abs());

        if !gradients[0].is_finite() {
            println!("  WARNING: Non-finite gradient!");
            println!("  grad_wrt_y = {grad_wrt_y:.6}");
            println!("  transform_grad = {transform_grad:.6}");
            println!("  jacobian_grad = {jacobian_grad:.6}");
        }
    }
}
