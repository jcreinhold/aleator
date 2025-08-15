//! Debug test for transformed parameter gradients.

#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator::autodiff::compiler::graphs::{Constraint, GraphBuilder, OpType};
use aleator::autodiff::compiler::jit::CraneliftGraphCompiler;

#[test]
fn test_gamma_transform_gradient() {
    // Test Gamma prior with exp transform
    let mut builder = GraphBuilder::new();

    // Set up a parameter with Positive constraint (exp transform)
    let param = builder.add_parameter(0, Constraint::Positive);
    let shape = builder.constant(2.0);
    let rate = builder.constant(2.0);

    // Add Gamma prior
    let _prior = builder.operation(&OpType::GammaPriorLogPdf, &[param, shape, rate]);

    let graph = builder.build().unwrap();
    let mut compiler = CraneliftGraphCompiler::default();
    let compiled = compiler.compile(&graph);

    // Test at origin in unconstrained space (x = 0.0)
    // This maps to exp(0.0) = 1.0 in constrained space
    let params = vec![0.0];
    let (log_prob, gradients) = compiled.compute(&params);

    println!("Gamma with exp transform:");
    println!("  Unconstrained param: 0.0");
    println!("  Constrained param: exp(0.0) = 1.0");
    println!("  Log prob: {log_prob}");
    println!("  Gradient: {}", gradients[0]);

    assert!(log_prob.is_finite(), "Log prob should be finite");
    assert!(gradients[0].is_finite(), "Gradient should be finite");
}

#[test]
fn test_beta_transform_gradient() {
    // Test Beta prior with sigmoid transform
    let mut builder = GraphBuilder::new();

    // Set up a parameter with UnitInterval constraint (sigmoid transform)
    let param = builder.add_parameter(0, Constraint::UnitInterval);
    let alpha = builder.constant(2.0);
    let beta = builder.constant(5.0);

    // Add Beta prior
    let _prior = builder.operation(&OpType::BetaPriorLogPdf, &[param, alpha, beta]);

    let graph = builder.build().unwrap();
    let mut compiler = CraneliftGraphCompiler::default();
    let compiled = compiler.compile(&graph);

    // Test at origin in unconstrained space (x = 0.0)
    // This maps to sigmoid(0.0) = 0.5 in constrained space
    let params = vec![0.0];
    let (log_prob, gradients) = compiled.compute(&params);

    println!("Beta with sigmoid transform:");
    println!("  Unconstrained param: 0.0");
    println!("  Constrained param: sigmoid(0.0) = 0.5");
    println!("  Log prob: {log_prob}");
    println!("  Gradient: {}", gradients[0]);

    assert!(log_prob.is_finite(), "Log prob should be finite");
    assert!(gradients[0].is_finite(), "Gradient should be finite");
}

#[test]
fn test_combined_transforms() {
    // Test both Gamma and Beta together
    let mut builder = GraphBuilder::new();

    // Add Gamma prior on first parameter (exp transform)
    let tau = builder.add_parameter(0, Constraint::Positive);
    let tau_shape = builder.constant(2.0);
    let tau_rate = builder.constant(2.0);
    let _tau_prior = builder.operation(&OpType::GammaPriorLogPdf, &[tau, tau_shape, tau_rate]);

    // Add Beta prior on second parameter (sigmoid transform)
    let p = builder.add_parameter(1, Constraint::UnitInterval);
    let p_alpha = builder.constant(2.0);
    let p_beta = builder.constant(5.0);
    let _p_prior = builder.operation(&OpType::BetaPriorLogPdf, &[p, p_alpha, p_beta]);

    let graph = builder.build().unwrap();
    let mut compiler = CraneliftGraphCompiler::default();
    let compiled = compiler.compile(&graph);

    // Test at origin in unconstrained space
    let params = vec![0.0, 0.0];
    let (log_prob, gradients) = compiled.compute(&params);

    println!("Combined Gamma and Beta:");
    println!("  Log prob: {log_prob}");
    println!("  Gamma gradient: {}", gradients[0]);
    println!("  Beta gradient: {}", gradients[1]);

    assert!(log_prob.is_finite(), "Log prob should be finite");
    assert!(gradients[0].is_finite(), "Gamma gradient should be finite");
    assert!(gradients[1].is_finite(), "Beta gradient should be finite");
}
