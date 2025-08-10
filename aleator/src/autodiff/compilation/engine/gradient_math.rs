//! Pure gradient computation formulas.
//!
//! This module contains functions for computing gradients that don't
//! require state access, such as transform derivatives.

use crate::autodiff::compilation::graph::Transform;

/// Compute the derivative of a parameter transform.
///
/// For transform f, computes ∂f(u)/∂u where u is the unconstrained parameter.
///
/// # Transform Derivatives
///
/// - Identity: ∂u/∂u = 1
/// - Exp: ∂exp(u)/∂u = exp(u)
/// - Sigmoid: ∂sigmoid(u)/∂u = sigmoid(u) × (1 - sigmoid(u))
pub fn compute_transform_derivative(transform: Transform, unconstrained_value: f64) -> f64 {
    match transform {
        Transform::Identity => 1.0,                  // ∂u/∂u = 1
        Transform::Exp => unconstrained_value.exp(), // ∂exp(u)/∂u = exp(u)
        Transform::Sigmoid => {
            // ∂sigmoid(u)/∂u = sigmoid(u) * (1 - sigmoid(u))
            let sigmoid_val = 1.0 / (1.0 + (-unconstrained_value).exp());
            sigmoid_val * (1.0 - sigmoid_val)
        }
    }
}

/// Compute gradient contributions for a Normal distribution.
///
/// Returns (∂`log_pdf/∂x`, ∂`log_pdf/∂μ`, ∂`log_pdf/∂σ`).
pub fn normal_gradients(x: f64, mu: f64, sigma: f64) -> (f64, f64, f64) {
    if sigma <= 0.0 {
        return (0.0, 0.0, 0.0);
    }

    let diff = x - mu;
    let sigma_sq = sigma * sigma;

    // ∂log_pdf/∂x = -(x - μ) / σ²
    let x_grad = -diff / sigma_sq;

    // ∂log_pdf/∂μ = (x - μ) / σ²
    let mu_grad = diff / sigma_sq;

    // ∂log_pdf/∂σ = -1/σ + (x - μ)² / σ³
    #[allow(clippy::suspicious_operation_groupings)] // Correct: diff² / σ³
    let sigma_grad = -1.0 / sigma + (diff * diff) / (sigma_sq * sigma);

    (x_grad, mu_grad, sigma_grad)
}

/// Compute gradient contributions for a Gamma distribution.
///
/// Returns (∂`log_pdf/∂x`, ∂`log_pdf/∂α`, ∂`log_pdf/∂β`).
pub fn gamma_gradients(x: f64, alpha: f64, beta: f64, digamma_alpha: f64) -> (f64, f64, f64) {
    if alpha <= f64::EPSILON || beta <= f64::EPSILON || x <= f64::EPSILON {
        return (0.0, 0.0, 0.0);
    }

    // ∂log_pdf/∂x = (α - 1) / x - β
    let x_grad = (alpha - 1.0) / x - beta;

    // ∂log_pdf/∂α = log(β) + log(x) - ψ(α)
    let alpha_grad = beta.ln() + x.ln() - digamma_alpha;

    // ∂log_pdf/∂β = α/β - x
    let beta_grad = alpha / beta - x;

    (x_grad, alpha_grad, beta_grad)
}

/// Compute gradient contributions for a Beta distribution.
///
/// Returns (∂`log_pdf/∂x`, ∂`log_pdf/∂α`, ∂`log_pdf/∂β`).
pub fn beta_gradients(
    x: f64,
    alpha: f64,
    beta: f64,
    digamma_alpha: f64,
    digamma_beta: f64,
    digamma_sum: f64,
) -> (f64, f64, f64) {
    if alpha <= f64::EPSILON || beta <= f64::EPSILON || x <= f64::EPSILON || x >= 1.0 - f64::EPSILON {
        return (0.0, 0.0, 0.0);
    }

    // ∂log_pdf/∂x = (α - 1) / x - (β - 1) / (1 - x)
    let x_grad = (alpha - 1.0) / x - (beta - 1.0) / (1.0 - x);

    // ∂log_pdf/∂α = log(x) - ψ(α) + ψ(α + β)
    let alpha_grad = x.ln() - digamma_alpha + digamma_sum;

    // ∂log_pdf/∂β = log(1 - x) - ψ(β) + ψ(α + β)
    let beta_grad = (1.0 - x).ln() - digamma_beta + digamma_sum;

    (x_grad, alpha_grad, beta_grad)
}

/// Compute gradient contributions for a Uniform distribution.
///
/// Returns (∂`log_pdf/∂min`, ∂`log_pdf/∂max`).
pub fn uniform_gradients(x: f64, min: f64, max: f64) -> (f64, f64) {
    if x < min || x > max || max <= min {
        return (0.0, 0.0);
    }

    let range = max - min;

    // ∂log_pdf/∂min = 1/(max - min)
    let min_grad = 1.0 / range;

    // ∂log_pdf/∂max = -1/(max - min)
    let max_grad = -1.0 / range;

    (min_grad, max_grad)
}

/// Compute gradient contributions for a Bernoulli distribution.
///
/// Returns ∂`log_pdf/∂p`.
pub fn bernoulli_gradient(x: f64, p: f64) -> f64 {
    if p <= 0.0 || p >= 1.0 {
        return 0.0;
    }

    // For x = 1: ∂log_pdf/∂p = 1/p
    // For x = 0: ∂log_pdf/∂p = -1/(1-p)
    if (x - 1.0).abs() < f64::EPSILON {
        1.0 / p
    } else if x.abs() < f64::EPSILON {
        -1.0 / (1.0 - p)
    } else {
        0.0 // Invalid x value
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing)]
    use approx::assert_relative_eq;

    use super::*;

    #[test]
    fn test_transform_derivatives() {
        // Identity transform
        assert_relative_eq!(compute_transform_derivative(Transform::Identity, 5.0), 1.0);

        // Exp transform: derivative = exp(x)
        let x = 2.0;
        assert_relative_eq!(compute_transform_derivative(Transform::Exp, x), x.exp());

        // Sigmoid transform at x=0: derivative = 0.25
        assert_relative_eq!(compute_transform_derivative(Transform::Sigmoid, 0.0), 0.25);
    }

    #[test]
    fn test_normal_gradients() {
        let (x_grad, mu_grad, sigma_grad) = normal_gradients(1.0, 0.0, 1.0);

        // For Normal(1|0,1): ∂/∂x = -1, ∂/∂μ = 1, ∂/∂σ = 0
        assert_relative_eq!(x_grad, -1.0);
        assert_relative_eq!(mu_grad, 1.0);
        assert_relative_eq!(sigma_grad, 0.0); // -1/1 + 1²/1³ = -1 + 1 = 0
    }

    #[test]
    fn test_uniform_gradients() {
        let (min_grad, max_grad) = uniform_gradients(0.5, 0.0, 1.0);

        // For Uniform(0.5|0,1): ∂/∂min = 1, ∂/∂max = -1
        assert_relative_eq!(min_grad, 1.0);
        assert_relative_eq!(max_grad, -1.0);
    }

    #[test]
    fn test_bernoulli_gradient() {
        // For success (x=1) with p=0.5
        assert_relative_eq!(bernoulli_gradient(1.0, 0.5), 2.0); // 1/0.5 = 2

        // For failure (x=0) with p=0.5
        assert_relative_eq!(bernoulli_gradient(0.0, 0.5), -2.0); // -1/0.5 = -2
    }
}
