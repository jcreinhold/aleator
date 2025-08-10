//! Mathematical correctness tests for distribution gradients.
//!
//! Verifies that the autodiff system computes correct gradients for all distributions
//! by comparing against hand-derived analytical gradients.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::float_cmp
)]

use aleator::autodiff::compilation::{engine::AutoDiffEngine, graph::Transform, graph_builder::GraphBuilder};
use approx::assert_relative_eq;

/// Test Normal distribution gradients.
#[test]
fn test_normal_distribution_gradients() {
    let mut builder = GraphBuilder::new();

    // Create computation: log p(x | μ, σ) for Normal distribution
    let x = builder.add_constant(1.5);
    let mu = builder.add_parameter(0, Transform::Identity, false);
    let sigma = builder.add_parameter(1, Transform::Exp, true); // σ > 0

    let _log_pdf = builder.normal_log_pdf(x, mu, sigma);

    let graph = builder.build().expect("Failed to build graph");
    let mut engine = AutoDiffEngine::new(graph).expect("Failed to create engine");

    // Test with μ=1.0, σ=exp(0.5)≈1.649
    let params = vec![1.0, 0.5];
    let (log_prob, gradients) = engine.forward_and_backward(&params).expect("Failed to compute");

    // Analytical gradients for Normal(x=1.5 | μ=1.0, σ=exp(0.5))
    let sigma_val = 0.5_f64.exp();
    let diff = 1.5 - 1.0;

    // ∂log p/∂μ = (x - μ) / σ²
    let expected_grad_mu = diff / (sigma_val * sigma_val);

    // ∂log p/∂log(σ) = σ * ∂log p/∂σ = σ * (((x - μ)² / σ³) - (1/σ))
    //                 = ((x - μ)² / σ²) - 1
    let expected_grad_log_sigma = (diff * diff) / (sigma_val * sigma_val) - 1.0;

    println!("Normal distribution test:");
    println!("  log p(1.5 | μ=1.0, σ=exp(0.5)) = {log_prob}");
    println!("  ∂/∂μ = {} (expected: {})", gradients[0], expected_grad_mu);
    println!("  ∂/∂log(σ) = {} (expected: {})", gradients[1], expected_grad_log_sigma);

    assert_relative_eq!(gradients[0], expected_grad_mu, epsilon = 1e-10);
    assert_relative_eq!(gradients[1], expected_grad_log_sigma, epsilon = 1e-10);
}

/// Test Gamma distribution gradients.
#[test]
fn test_gamma_distribution_gradients() {
    let mut builder = GraphBuilder::new();

    // Create computation: log p(x | α, β) for Gamma distribution
    let x = builder.add_constant(2.0);
    let alpha = builder.add_parameter(0, Transform::Exp, true); // α > 0
    let beta = builder.add_parameter(1, Transform::Exp, true); // β > 0

    let _log_pdf = builder.gamma_log_pdf(x, alpha, beta);

    let graph = builder.build().expect("Failed to build graph");
    let mut engine = AutoDiffEngine::new(graph).expect("Failed to create engine");

    // Test with α=exp(1.0)≈2.718, β=exp(0.5)≈1.649
    let params = vec![1.0, 0.5];
    let (log_prob, gradients) = engine.forward_and_backward(&params).expect("Failed to compute");

    let alpha_val = 1.0_f64.exp();
    let beta_val = 0.5_f64.exp();
    let x_val: f64 = 2.0;

    // Using digamma approximation for ψ(α)
    // For α ≈ 2.718: ψ(α) ≈ ln(α) - 1/(2α) ≈ 0.816
    let digamma_alpha = alpha_val.ln() - 0.5 / alpha_val;

    // ∂log p/∂log(α) = α * ∂log p/∂α = α * (ln(β) + ln(x) - ψ(α))
    let expected_grad_log_alpha = alpha_val * (beta_val.ln() + x_val.ln() - digamma_alpha);

    // ∂log p/∂log(β) = β * ∂log p/∂β = β * (α/β - x)
    let expected_grad_log_beta = beta_val.mul_add(-x_val, alpha_val);

    println!("Gamma distribution test:");
    println!("  log p(2.0 | α=exp(1.0), β=exp(0.5)) = {log_prob}");
    println!("  ∂/∂log(α) = {} (expected: {})", gradients[0], expected_grad_log_alpha);
    println!("  ∂/∂log(β) = {} (expected: {})", gradients[1], expected_grad_log_beta);

    // Gamma gradients involve digamma function, so we allow more tolerance
    assert_relative_eq!(gradients[0], expected_grad_log_alpha, epsilon = 0.1);
    assert_relative_eq!(gradients[1], expected_grad_log_beta, epsilon = 1e-8);
}

/// Test Beta distribution gradients.
#[test]
fn test_beta_distribution_gradients() {
    let mut builder = GraphBuilder::new();

    // Create computation: log p(x | α, β) for Beta distribution
    let x = builder.add_constant(0.7);
    let alpha = builder.add_parameter(0, Transform::Exp, true); // α > 0
    let beta = builder.add_parameter(1, Transform::Exp, true); // β > 0

    let _log_pdf = builder.beta_log_pdf(x, alpha, beta);

    let graph = builder.build().expect("Failed to build graph");
    let mut engine = AutoDiffEngine::new(graph).expect("Failed to create engine");

    // Test with α=exp(0.5)≈1.649, β=exp(1.0)≈2.718
    let params = vec![0.5, 1.0];
    let (log_prob, gradients) = engine.forward_and_backward(&params).expect("Failed to compute");

    let alpha_val = 0.5_f64.exp();
    let beta_val = 1.0_f64.exp();
    let x_val: f64 = 0.7;

    // Using digamma approximation
    let digamma_alpha = alpha_val.ln() - 0.5 / alpha_val;
    let digamma_beta = beta_val.ln() - 0.5 / beta_val;
    let digamma_alpha_beta = (alpha_val + beta_val).ln() - 0.5 / (alpha_val + beta_val);

    // ∂log p/∂log(α) = α * (ln(x) - ψ(α) + ψ(α + β))
    let expected_grad_log_alpha = alpha_val * (x_val.ln() - digamma_alpha + digamma_alpha_beta);

    // ∂log p/∂log(β) = β * (ln(1 - x) - ψ(β) + ψ(α + β))
    let expected_grad_log_beta = beta_val * ((1.0 - x_val).ln() - digamma_beta + digamma_alpha_beta);

    println!("Beta distribution test:");
    println!("  log p(0.7 | α=exp(0.5), β=exp(1.0)) = {log_prob}");
    println!("  ∂/∂log(α) = {} (expected: {})", gradients[0], expected_grad_log_alpha);
    println!("  ∂/∂log(β) = {} (expected: {})", gradients[1], expected_grad_log_beta);

    // Beta gradients involve digamma function, so we allow more tolerance
    assert_relative_eq!(gradients[0], expected_grad_log_alpha, epsilon = 0.1);
    assert_relative_eq!(gradients[1], expected_grad_log_beta, epsilon = 0.1);
}

/// Test Uniform distribution gradients.
#[test]
fn test_uniform_distribution_gradients() {
    let mut builder = GraphBuilder::new();

    // Create computation: log p(x | a, b) for Uniform distribution
    let x = builder.add_constant(0.5);
    let a = builder.add_parameter(0, Transform::Identity, false);
    let b = builder.add_parameter(1, Transform::Identity, false);

    let _log_pdf = builder.uniform_log_pdf(x, a, b);

    let graph = builder.build().expect("Failed to build graph");
    let mut engine = AutoDiffEngine::new(graph).expect("Failed to create engine");

    // Test with a=0.0, b=1.0
    let params = vec![0.0, 1.0];
    let (log_prob, gradients) = engine.forward_and_backward(&params).expect("Failed to compute");

    // For Uniform(x | a, b), when a < x < b:
    // log p = -ln(b - a)
    // ∂log p/∂a = 1/(b - a)
    // ∂log p/∂b = -1/(b - a)
    let expected_grad_a = 1.0 / (1.0 - 0.0);
    let expected_grad_b = -1.0 / (1.0 - 0.0);

    println!("Uniform distribution test:");
    println!("  log p(0.5 | a=0.0, b=1.0) = {log_prob}");
    println!("  ∂/∂a = {} (expected: {})", gradients[0], expected_grad_a);
    println!("  ∂/∂b = {} (expected: {})", gradients[1], expected_grad_b);

    assert_relative_eq!(gradients[0], expected_grad_a, epsilon = 1e-10);
    assert_relative_eq!(gradients[1], expected_grad_b, epsilon = 1e-10);
}

/// Test Bernoulli distribution gradients.
#[test]
fn test_bernoulli_distribution_gradients() {
    let mut builder = GraphBuilder::new();

    // Create computation: log p(x | p) for Bernoulli distribution
    let x = builder.add_constant(1.0); // Success
    let p = builder.add_parameter(0, Transform::Sigmoid, true); // 0 < p < 1

    let _log_pdf = builder.bernoulli_log_prob(x, p);

    let graph = builder.build().expect("Failed to build graph");
    let mut engine = AutoDiffEngine::new(graph).expect("Failed to create engine");

    // Test with p=sigmoid(0.5)≈0.622
    let params = vec![0.5];
    let (log_prob, gradients) = engine.forward_and_backward(&params).expect("Failed to compute");

    let p_val = 1.0 / (1.0 + (-0.5_f64).exp()); // sigmoid(0.5)

    // For Bernoulli with x=1 (success):
    // log p = ln(p)
    // ∂log p/∂logit(p) = ∂log p/∂p * ∂p/∂logit(p)
    //                   = (1/p) * p(1-p)
    //                   = 1 - p
    let expected_grad_logit_p = 1.0 - p_val;

    println!("Bernoulli distribution test (success):");
    println!("  log p(1 | p=sigmoid(0.5)) = {log_prob}");
    println!("  ∂/∂logit(p) = {} (expected: {})", gradients[0], expected_grad_logit_p);

    assert_relative_eq!(gradients[0], expected_grad_logit_p, epsilon = 1e-10);

    // Test with x=0 (failure)
    let mut builder = GraphBuilder::new();
    let x = builder.add_constant(0.0); // Failure
    let p = builder.add_parameter(0, Transform::Sigmoid, true);
    let _log_pdf = builder.bernoulli_log_prob(x, p);

    let graph = builder.build().expect("Failed to build graph");
    let mut engine = AutoDiffEngine::new(graph).expect("Failed to create engine");

    let (_log_prob, gradients) = engine.forward_and_backward(&params).expect("Failed to compute");

    // For Bernoulli with x=0 (failure):
    // log p = ln(1 - p)
    // ∂log p/∂logit(p) = ∂log p/∂p * ∂p/∂logit(p)
    //                   = -1/(1-p) * p(1-p)
    //                   = -p
    let expected_grad_logit_p = -p_val;

    println!("Bernoulli distribution test (failure):");
    println!("  ∂/∂logit(p) = {} (expected: {})", gradients[0], expected_grad_logit_p);

    assert_relative_eq!(gradients[0], expected_grad_logit_p, epsilon = 1e-10);
}

/// Test sufficient statistics gradient computation.
#[test]
fn test_sufficient_stats_gradients() {
    let mut builder = GraphBuilder::new();

    // Create Normal sufficient statistics for batch observations
    let mu = builder.add_parameter(0, Transform::Identity, false);
    let sigma = builder.add_parameter(1, Transform::Exp, true);

    // Simulate 100 observations from Normal(0, 1)
    let observations = [0.5, -0.5, 1.0, -1.0, 0.0]; // 5 observations
    let sum: f64 = observations.iter().sum();
    let sum_sq: f64 = observations.iter().map(|x| x * x).sum();
    let count = observations.len();

    // Create sufficient statistics node
    use aleator::autodiff::compilation::graph::{DistributionType, SufficientStatsValues};
    let stats = SufficientStatsValues::Normal { sum, sum_sq, count };
    let _log_pdf = builder.add_sufficient_stats(DistributionType::Normal, stats, vec![mu, sigma]);

    let graph = builder.build().expect("Failed to build graph");
    let mut engine = AutoDiffEngine::new(graph).expect("Failed to create engine");

    // Test with μ=0.0, σ=exp(0.0)=1.0
    let params = vec![0.0, 0.0];
    let (log_prob, gradients) = engine.forward_and_backward(&params).expect("Failed to compute");

    // For Normal sufficient statistics:
    // ∂log p/∂μ = (sum - n*μ) / σ²
    // ∂log p/∂log(σ) = -n + (sum_sq - 2*μ*sum + n*μ²) / σ²
    let n = count as f64;
    let mu_val = 0.0;
    let sigma_val = 1.0;

    let expected_grad_mu = n.mul_add(-mu_val, sum) / (sigma_val * sigma_val);
    let expected_grad_log_sigma =
        -n + (n * mu_val).mul_add(mu_val, (2.0 * mu_val).mul_add(-sum, sum_sq)) / (sigma_val * sigma_val);

    println!("Sufficient statistics test:");
    println!("  log p(batch | μ=0.0, σ=1.0) = {log_prob}");
    println!("  ∂/∂μ = {} (expected: {})", gradients[0], expected_grad_mu);
    println!("  ∂/∂log(σ) = {} (expected: {})", gradients[1], expected_grad_log_sigma);

    assert_relative_eq!(gradients[0], expected_grad_mu, epsilon = 1e-10);
    assert_relative_eq!(gradients[1], expected_grad_log_sigma, epsilon = 1e-10);
}

/// Test edge cases for distribution gradients.
#[test]
fn test_distribution_edge_cases() {
    let mut builder = GraphBuilder::new();

    // Test Normal with σ approaching 0
    let x = builder.add_constant(1.0);
    let mu = builder.add_parameter(0, Transform::Identity, false);
    let sigma = builder.add_parameter(1, Transform::Exp, true);
    let _log_pdf = builder.normal_log_pdf(x, mu, sigma);

    let graph = builder.build().expect("Failed to build graph");
    let mut engine = AutoDiffEngine::new(graph).expect("Failed to create engine");

    // Very small σ (exp(-10) ≈ 4.5e-5)
    let params = vec![1.0, -10.0];
    let (log_prob, gradients) = engine.forward_and_backward(&params).expect("Failed to compute");

    println!("Edge case: Normal with small σ");
    println!("  log p = {log_prob}");
    println!("  gradients = {gradients:?}");

    // Should be very positive log prob since σ is very small
    // and x = μ, so the density is very high
    assert!(log_prob.is_finite());
    assert!(log_prob > 0.0); // With tiny σ and x=μ, log prob is positive

    // Test Uniform with a = b (degenerate case)
    let mut builder = GraphBuilder::new();
    let x = builder.add_constant(0.5);
    let a = builder.add_parameter(0, Transform::Identity, false);
    let b = builder.add_parameter(1, Transform::Identity, false);
    let _log_pdf = builder.uniform_log_pdf(x, a, b);

    let graph = builder.build().expect("Failed to build graph");
    let mut engine = AutoDiffEngine::new(graph).expect("Failed to create engine");

    // a = b = 0.5 (degenerate uniform)
    let params = vec![0.5, 0.5];
    let (log_prob, _gradients) = engine.forward_and_backward(&params).expect("Failed to compute");

    println!("Edge case: Degenerate Uniform");
    println!("  log p = {log_prob}");

    // Should be -∞ for degenerate uniform
    assert_eq!(log_prob, f64::NEG_INFINITY);
}
