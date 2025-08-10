//! Mathematical correctness tests for automatic differentiation.
//!
//! This test suite uses finite difference approximations to verify that our
//! analytical gradients are mathematically correct. The finite difference method
//! provides a numerical ground truth that we can compare against.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::float_cmp
)]

use aleator::autodiff::compilation::engine::AutoDiffEngine;
use aleator::autodiff::compilation::graph::Transform;
use aleator::autodiff::compilation::graph_builder::GraphBuilder;
use aleator_core::math::digamma;
use approx::assert_relative_eq;

/// Small step size for finite difference approximation.
const EPSILON: f64 = 1e-8;

/// Tolerance for gradient comparison (accounts for numerical errors in finite diff).
const GRADIENT_TOLERANCE: f64 = 1e-6;

/// Compute finite difference approximation of a gradient.
///
/// Uses central differences: f'(x) ≈ (f(x+h) - f(x-h)) / 2h
fn finite_difference<F>(f: F, x: f64) -> f64
where
    F: Fn(f64) -> f64,
{
    let h = EPSILON;
    (f(x + h) - f(x - h)) / (2.0 * h)
}

/// Normal distribution log PDF.
fn normal_log_pdf(x: f64, mu: f64, sigma: f64) -> f64 {
    if sigma <= 0.0 {
        return f64::NEG_INFINITY;
    }
    let diff = x - mu;
    (-0.5f64).mul_add((2.0 * std::f64::consts::PI).ln(), -sigma.ln()) - 0.5 * (diff * diff) / (sigma * sigma)
}

/// Gamma distribution log PDF.
fn gamma_log_pdf(x: f64, alpha: f64, beta: f64) -> f64 {
    if x <= 0.0 || alpha <= 0.0 || beta <= 0.0 {
        return f64::NEG_INFINITY;
    }
    beta.mul_add(
        -x,
        (alpha - 1.0).mul_add(x.ln(), alpha.mul_add(beta.ln(), -aleator_core::math::log_gamma(alpha))),
    )
}

/// Beta distribution log PDF.
fn beta_log_pdf(x: f64, alpha: f64, beta: f64) -> f64 {
    if x <= 0.0 || x >= 1.0 || alpha <= 0.0 || beta <= 0.0 {
        return f64::NEG_INFINITY;
    }
    (beta - 1.0).mul_add(
        (1.0 - x).ln(),
        (alpha - 1.0).mul_add(
            x.ln(),
            aleator_core::math::log_gamma(alpha + beta)
                - aleator_core::math::log_gamma(alpha)
                - aleator_core::math::log_gamma(beta),
        ),
    )
}

/// Uniform distribution log PDF.
fn uniform_log_pdf(x: f64, min: f64, max: f64) -> f64 {
    if x < min || x > max || max <= min {
        return f64::NEG_INFINITY;
    }
    -(max - min).ln()
}

/// Bernoulli distribution log PDF.
fn bernoulli_log_pdf(x: f64, p: f64) -> f64 {
    if p <= 0.0 || p >= 1.0 {
        return f64::NEG_INFINITY;
    }
    if (x - 1.0).abs() < f64::EPSILON {
        p.ln()
    } else if x.abs() < f64::EPSILON {
        (1.0 - p).ln()
    } else {
        f64::NEG_INFINITY
    }
}

#[test]
fn test_normal_gradients_finite_difference() {
    let x = 2.0;
    let mu = 1.0;
    let sigma = 1.5;

    // Build graph for testing
    let mut builder = GraphBuilder::new();
    let x_node = builder.add_constant(x);
    let mu_node = builder.add_parameter(0, Transform::Identity, false);
    let sigma_node = builder.add_parameter(1, Transform::Identity, false);
    let _log_pdf = builder.normal_log_pdf(x_node, mu_node, sigma_node);

    let graph = builder.build().unwrap();
    let mut engine = AutoDiffEngine::new(graph).unwrap();

    let (_log_prob, gradients) = engine.forward_and_backward(&[mu, sigma]).unwrap();

    // Compute finite difference approximations
    let mu_grad_fd = finite_difference(|m| normal_log_pdf(x, m, sigma), mu);
    let sigma_grad_fd = finite_difference(|s| normal_log_pdf(x, mu, s), sigma);

    // Compare analytical and finite difference gradients
    assert_relative_eq!(gradients[0], mu_grad_fd, epsilon = GRADIENT_TOLERANCE);
    assert_relative_eq!(gradients[1], sigma_grad_fd, epsilon = GRADIENT_TOLERANCE);

    // Also test gradient w.r.t. x
    let mut builder = GraphBuilder::new();
    let x_node = builder.add_parameter(0, Transform::Identity, false);
    let mu_node = builder.add_constant(mu);
    let sigma_node = builder.add_constant(sigma);
    let _log_pdf = builder.normal_log_pdf(x_node, mu_node, sigma_node);

    let graph = builder.build().unwrap();
    let mut engine = AutoDiffEngine::new(graph).unwrap();

    let (_log_prob, gradients) = engine.forward_and_backward(&[x]).unwrap();
    let x_grad_fd = finite_difference(|x_val| normal_log_pdf(x_val, mu, sigma), x);

    assert_relative_eq!(gradients[0], x_grad_fd, epsilon = GRADIENT_TOLERANCE);
}

#[test]
fn test_gamma_gradients_finite_difference() {
    let x = 2.5;
    let alpha = 2.0;
    let beta = 1.5;

    // Build graph for testing alpha and beta gradients
    let mut builder = GraphBuilder::new();
    let x_node = builder.add_constant(x);
    let alpha_node = builder.add_parameter(0, Transform::Identity, false);
    let beta_node = builder.add_parameter(1, Transform::Identity, false);
    let _log_pdf = builder.gamma_log_pdf(x_node, alpha_node, beta_node);

    let graph = builder.build().unwrap();
    let mut engine = AutoDiffEngine::new(graph).unwrap();

    let (_log_prob, gradients) = engine.forward_and_backward(&[alpha, beta]).unwrap();

    // Compute finite difference approximations
    let alpha_grad_fd = finite_difference(|a| gamma_log_pdf(x, a, beta), alpha);
    let beta_grad_fd = finite_difference(|b| gamma_log_pdf(x, alpha, b), beta);

    assert_relative_eq!(gradients[0], alpha_grad_fd, epsilon = GRADIENT_TOLERANCE);
    assert_relative_eq!(gradients[1], beta_grad_fd, epsilon = GRADIENT_TOLERANCE);
}

#[test]
fn test_beta_gradients_finite_difference() {
    let x = 0.3;
    let alpha = 2.0;
    let beta = 3.0;

    // Build graph for testing
    let mut builder = GraphBuilder::new();
    let x_node = builder.add_constant(x);
    let alpha_node = builder.add_parameter(0, Transform::Identity, false);
    let beta_node = builder.add_parameter(1, Transform::Identity, false);
    let _log_pdf = builder.beta_log_pdf(x_node, alpha_node, beta_node);

    let graph = builder.build().unwrap();
    let mut engine = AutoDiffEngine::new(graph).unwrap();

    let (_log_prob, gradients) = engine.forward_and_backward(&[alpha, beta]).unwrap();

    // Compute finite difference approximations
    let alpha_grad_fd = finite_difference(|a| beta_log_pdf(x, a, beta), alpha);
    let beta_grad_fd = finite_difference(|b| beta_log_pdf(x, alpha, b), beta);

    assert_relative_eq!(gradients[0], alpha_grad_fd, epsilon = GRADIENT_TOLERANCE);
    assert_relative_eq!(gradients[1], beta_grad_fd, epsilon = GRADIENT_TOLERANCE);
}

#[test]
fn test_uniform_gradients_finite_difference() {
    let x = 0.5;
    let min = 0.0;
    let max = 1.0;

    // Build graph for testing
    let mut builder = GraphBuilder::new();
    let x_node = builder.add_constant(x);
    let min_node = builder.add_parameter(0, Transform::Identity, false);
    let max_node = builder.add_parameter(1, Transform::Identity, false);
    let _log_pdf = builder.uniform_log_pdf(x_node, min_node, max_node);

    let graph = builder.build().unwrap();
    let mut engine = AutoDiffEngine::new(graph).unwrap();

    let (_log_prob, gradients) = engine.forward_and_backward(&[min, max]).unwrap();

    // Compute finite difference approximations
    let min_grad_fd = finite_difference(|m| uniform_log_pdf(x, m, max), min);
    let max_grad_fd = finite_difference(|m| uniform_log_pdf(x, min, m), max);

    assert_relative_eq!(gradients[0], min_grad_fd, epsilon = GRADIENT_TOLERANCE);
    assert_relative_eq!(gradients[1], max_grad_fd, epsilon = GRADIENT_TOLERANCE);
}

#[test]
fn test_bernoulli_gradient_finite_difference() {
    let x = 1.0; // Success
    let p = 0.6;

    // Build graph for testing
    let mut builder = GraphBuilder::new();
    let x_node = builder.add_constant(x);
    let p_node = builder.add_parameter(0, Transform::Identity, false);
    let _log_pdf = builder.bernoulli_log_prob(x_node, p_node);

    let graph = builder.build().unwrap();
    let mut engine = AutoDiffEngine::new(graph).unwrap();

    let (_log_prob, gradients) = engine.forward_and_backward(&[p]).unwrap();

    // Compute finite difference approximation
    let p_grad_fd = finite_difference(|p_val| bernoulli_log_pdf(x, p_val), p);

    assert_relative_eq!(gradients[0], p_grad_fd, epsilon = GRADIENT_TOLERANCE);

    // Test for failure case
    let x = 0.0;
    let mut builder = GraphBuilder::new();
    let x_node = builder.add_constant(x);
    let p_node = builder.add_parameter(0, Transform::Identity, false);
    let _log_pdf = builder.bernoulli_log_prob(x_node, p_node);

    let graph = builder.build().unwrap();
    let mut engine = AutoDiffEngine::new(graph).unwrap();

    let (_log_prob, gradients) = engine.forward_and_backward(&[p]).unwrap();
    let p_grad_fd = finite_difference(|p_val| bernoulli_log_pdf(x, p_val), p);

    assert_relative_eq!(gradients[0], p_grad_fd, epsilon = GRADIENT_TOLERANCE);
}

#[test]
fn test_transform_derivatives_finite_difference() {
    // Test Exp transform
    let u = 0.5;
    let mut builder = GraphBuilder::new();
    let param = builder.add_parameter(0, Transform::Exp, true);
    let mu = builder.add_constant(0.0);
    let sigma = builder.add_constant(1.0);
    let _log_pdf = builder.normal_log_pdf(param, mu, sigma);

    let graph = builder.build().unwrap();
    let mut engine = AutoDiffEngine::new(graph).unwrap();

    let (_log_prob, gradients) = engine.forward_and_backward(&[u]).unwrap();

    // Finite difference for exp transform
    let grad_fd = finite_difference(
        |u_val| {
            let constrained = u_val.exp();
            normal_log_pdf(constrained, 0.0, 1.0)
        },
        u,
    );

    assert_relative_eq!(gradients[0], grad_fd, epsilon = GRADIENT_TOLERANCE);

    // Test Sigmoid transform
    let u = 0.0;
    let mut builder = GraphBuilder::new();
    let param = builder.add_parameter(0, Transform::Sigmoid, true);
    let x_node = builder.add_constant(1.0);
    let _log_pdf = builder.bernoulli_log_prob(x_node, param);

    let graph = builder.build().unwrap();
    let mut engine = AutoDiffEngine::new(graph).unwrap();

    let (_log_prob, gradients) = engine.forward_and_backward(&[u]).unwrap();

    // Finite difference for sigmoid transform
    let grad_fd = finite_difference(
        |u_val| {
            let constrained = 1.0 / (1.0 + (-u_val).exp());
            bernoulli_log_pdf(1.0, constrained)
        },
        u,
    );

    assert_relative_eq!(gradients[0], grad_fd, epsilon = GRADIENT_TOLERANCE);
}

#[test]
fn test_chain_rule_correctness() {
    // Test a complex composition: f(g(h(x))) where
    // h(x) = x^2, g(y) = exp(y), f(z) = log(z)
    // So the full function is log(exp(x^2)) = x^2
    // And the derivative should be 2x

    let x = 1.5;

    let mut builder = GraphBuilder::new();
    let x_node = builder.add_parameter(0, Transform::Identity, false);

    // h(x) = x^2
    let x_squared = builder.mul(x_node, x_node);

    // g(h(x)) = exp(x^2)
    let exp_x_squared = builder.exp(x_squared);

    // f(g(h(x))) = log(exp(x^2)) = x^2
    let result = builder.log(exp_x_squared);

    // Add a normal distribution to create a log probability
    let mu = builder.add_constant(0.0);
    let sigma = builder.add_constant(1.0);
    let _log_pdf = builder.normal_log_pdf(result, mu, sigma);

    let graph = builder.build().unwrap();
    let mut engine = AutoDiffEngine::new(graph).unwrap();

    let (_log_prob, gradients) = engine.forward_and_backward(&[x]).unwrap();

    // The gradient of Normal(x^2; 0, 1) w.r.t. x is:
    // ∂log_pdf/∂x = ∂log_pdf/∂(x^2) * ∂(x^2)/∂x = -(x^2 - 0)/1 * 2x = -2x^3
    let expected_grad = -2.0 * x * x * x;

    assert_relative_eq!(gradients[0], expected_grad, epsilon = GRADIENT_TOLERANCE);
}

#[test]
fn test_arithmetic_operations_gradients() {
    // Test gradients of basic arithmetic operations
    let a = 2.0;
    let b = 3.0;

    // Test addition: f(a, b) = a + b
    let mut builder = GraphBuilder::new();
    let a_node = builder.add_parameter(0, Transform::Identity, false);
    let b_node = builder.add_parameter(1, Transform::Identity, false);
    let sum = builder.add(a_node, b_node);
    let mu = builder.add_constant(0.0);
    let sigma = builder.add_constant(1.0);
    let _log_pdf = builder.normal_log_pdf(sum, mu, sigma);

    let graph = builder.build().unwrap();
    let mut engine = AutoDiffEngine::new(graph).unwrap();

    let (_log_prob, gradients) = engine.forward_and_backward(&[a, b]).unwrap();

    // For Normal(a+b; 0, 1), ∂log_pdf/∂a = ∂log_pdf/∂b = -(a+b)
    let expected_grad = -(a + b);
    assert_relative_eq!(gradients[0], expected_grad, epsilon = GRADIENT_TOLERANCE);
    assert_relative_eq!(gradients[1], expected_grad, epsilon = GRADIENT_TOLERANCE);

    // Test multiplication: f(a, b) = a * b
    let mut builder = GraphBuilder::new();
    let a_node = builder.add_parameter(0, Transform::Identity, false);
    let b_node = builder.add_parameter(1, Transform::Identity, false);
    let prod = builder.mul(a_node, b_node);
    let mu = builder.add_constant(0.0);
    let sigma = builder.add_constant(1.0);
    let _log_pdf = builder.normal_log_pdf(prod, mu, sigma);

    let graph = builder.build().unwrap();
    let mut engine = AutoDiffEngine::new(graph).unwrap();

    let (_log_prob, gradients) = engine.forward_and_backward(&[a, b]).unwrap();

    // For Normal(a*b; 0, 1), ∂log_pdf/∂a = -a*b * b, ∂log_pdf/∂b = -a*b * a
    assert_relative_eq!(gradients[0], -(a * b) * b, epsilon = GRADIENT_TOLERANCE);
    assert_relative_eq!(gradients[1], -(a * b) * a, epsilon = GRADIENT_TOLERANCE);
}

#[test]
fn test_numerical_stability_edge_cases() {
    // Test gradients near boundary conditions

    // Test Beta distribution near x = 0 and x = 1
    let mut builder = GraphBuilder::new();
    let x_near_zero = 1e-10;
    let x_node = builder.add_constant(x_near_zero);
    let alpha_node = builder.add_parameter(0, Transform::Identity, false);
    let beta_node = builder.add_parameter(1, Transform::Identity, false);
    let _log_pdf = builder.beta_log_pdf(x_node, alpha_node, beta_node);

    let graph = builder.build().unwrap();
    let mut engine = AutoDiffEngine::new(graph).unwrap();

    let (_log_prob, gradients) = engine.forward_and_backward(&[2.0, 3.0]).unwrap();

    // Gradients should be finite even near boundaries
    assert!(gradients[0].is_finite());
    assert!(gradients[1].is_finite());

    // Test Gamma distribution with very small x
    let mut builder = GraphBuilder::new();
    let x_small = 1e-10;
    let x_node = builder.add_constant(x_small);
    let alpha_node = builder.add_parameter(0, Transform::Identity, false);
    let beta_node = builder.add_parameter(1, Transform::Identity, false);
    let _log_pdf = builder.gamma_log_pdf(x_node, alpha_node, beta_node);

    let graph = builder.build().unwrap();
    let mut engine = AutoDiffEngine::new(graph).unwrap();

    let (_log_prob, gradients) = engine.forward_and_backward(&[2.0, 1.0]).unwrap();

    // Gradients should handle edge cases gracefully
    assert!(gradients[0].is_finite() || gradients[0] == 0.0);
    assert!(gradients[1].is_finite() || gradients[1] == 0.0);
}

#[test]
fn test_sufficient_statistics_normal() {
    // Test that sufficient statistics give same gradient as individual observations
    let mu = 0.5;
    let sigma = 1.2;
    let observations = vec![1.0, 2.0, 1.5, 0.5, 1.2];

    // Method 1: Individual observations
    let mut builder = GraphBuilder::new();
    let mu_node = builder.add_parameter(0, Transform::Identity, false);
    let sigma_node = builder.add_parameter(1, Transform::Identity, false);

    let mut log_pdf_sum = None;
    for &obs in &observations {
        let x_node = builder.add_constant(obs);
        let log_pdf = builder.normal_log_pdf(x_node, mu_node, sigma_node);
        log_pdf_sum = Some(match log_pdf_sum {
            None => log_pdf,
            Some(sum) => builder.add(sum, log_pdf),
        });
    }

    let graph = builder.build().unwrap();
    let mut engine = AutoDiffEngine::new(graph).unwrap();

    let (_log_prob1, gradients1) = engine.forward_and_backward(&[mu, sigma]).unwrap();

    // Method 2: Sufficient statistics
    let sum: f64 = observations.iter().sum();
    let sum_sq: f64 = observations.iter().map(|x| x * x).sum();
    let count = observations.len();

    // The gradient formulas we derived
    let n = count as f64;
    let sigma_sq = sigma * sigma;
    let mu_grad_expected = n.mul_add(-mu, sum) / sigma_sq;
    let sigma_grad_expected = -n / sigma + (n * mu).mul_add(mu, (2.0 * mu).mul_add(-sum, sum_sq)) / (sigma_sq * sigma);

    // Compare with our computed gradients
    assert_relative_eq!(gradients1[0], mu_grad_expected, epsilon = GRADIENT_TOLERANCE);
    assert_relative_eq!(gradients1[1], sigma_grad_expected, epsilon = GRADIENT_TOLERANCE);
}

#[test]
fn test_digamma_gradient_correctness() {
    // Test that our digamma-based gradients are correct
    // For Gamma(x | α, β), ∂log_pdf/∂α involves digamma(α)

    let x: f64 = 2.0;
    let alpha: f64 = 3.0;
    let beta: f64 = 1.0;

    // Analytical gradient using digamma
    let alpha_grad_analytical = beta.ln() + x.ln() - digamma(alpha);

    // Finite difference approximation
    let alpha_grad_fd = finite_difference(|a| gamma_log_pdf(x, a, beta), alpha);

    // They should match closely
    assert_relative_eq!(alpha_grad_analytical, alpha_grad_fd, epsilon = 1e-5);
}
