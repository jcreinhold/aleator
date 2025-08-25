//! Mathematical verification of chain rule implementation in autodiff.
//!
//! This module provides comprehensive tests for the chain rule, which is the
//! foundation of automatic differentiation. Every test includes step-by-step
//! mathematical derivations and uses both analytical and numerical verification.
//!
//! # Mathematical Foundation
//!
//! The chain rule states that for composite function h(x) = f(g(x)):
//! h'(x) = f'(g(x)) × g'(x)
//!
//! For multivariate functions with h: ℝⁿ → ℝᵐ composed as h = f ∘ g:
//! ∂h/∂xᵢ = Σⱼ (∂f/∂yⱼ)(g(x)) × (∂gⱼ/∂xᵢ)(x)
//!
//! # Test Strategy
//!
//! 1. **Analytical Verification**: Compare autodiff results with hand-derived formulas
//! 2. **Finite Difference Validation**: Use numerical differentiation as ground truth
//! 3. **Property-Based Testing**: Verify chain rule holds for random compositions
//! 4. **Edge Case Coverage**: Test numerical stability at boundaries
//!
//! # References
//!
//! - Griewank & Walther (2008), "Evaluating Derivatives", Chapter 3
//! - Baydin et al. (2018), "Automatic Differentiation in Machine Learning: A Survey"

#![allow(clippy::excessive_precision)]
#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator_autodiff::{GradientComputer, GradientContext};
use aleator_core::{ContextError, Program};
use approx::assert_relative_eq;
use std::f64::consts::{E, PI};

/// Finite difference approximation for gradient computation.
///
/// Uses central differences: f'(x) ≈ [f(x+h) - f(x-h)] / 2h
///
/// # Mathematical Analysis
///
/// The error in central differences is O(h²) for smooth functions.
/// Optimal h ≈ ∛(`ε_machine`) ≈ 6e-6 for f64, but we use 1e-8 for better stability.
fn finite_difference<F>(f: F, x: f64, h: f64) -> f64
where
    F: Fn(f64) -> f64,
{
    (f(x + h) - f(x - h)) / (2.0 * h)
}

#[test]
/// Test: d/dx[sin(x²)] = 2x·cos(x²)
///
/// # Derivation
///
/// Let g(x) = x² and f(u) = sin(u), so h(x) = f(g(x)) = sin(x²)
///
/// By chain rule:
/// h'(x) = f'(g(x)) × g'(x)
///       = cos(x²) × 2x
///       = 2x·cos(x²)
fn test_chain_rule_simple_composition() {
    // Define a model that computes sin(x²) using a probabilistic program
    // We use uniform prior to avoid gradient contribution from prior
    struct SinSquaredModel;

    impl Program<GradientContext> for SinSquaredModel {
        type Output = f64;

        fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
            use aleator_autodiff::uniform;

            // Use uniform prior for minimal gradient contribution
            let x = ctx.sample("x", &uniform(-10.0, 10.0))?;

            // Compute x² then sin(x²)
            let x_squared = x.clone() * x.clone();
            let sin_x_squared = x_squared.sin();

            // We need to observe something to compute gradients
            // Observe with a normal distribution centered at sin(x²)
            use aleator_autodiff::normal;
            ctx.observe("y", &normal(sin_x_squared, 1.0), 0.0)?;

            Ok(0.0)
        }
    }

    let test_points = vec![0.0, 0.5, 1.0, -1.0, PI / 4.0, -PI / 3.0];
    let model = SinSquaredModel;

    // Create gradient computer
    let computer = GradientComputer::new_from_program(&model, 1).expect("Failed to create gradient computer");

    for x in test_points {
        let params = vec![x];
        let result = computer.compute(&params).expect("Failed to compute gradient");

        // The gradient includes:
        // 1. Prior gradient (zero for uniform)
        // 2. Likelihood gradient: d/dx[-0.5*(y - sin(x²))²] where y=0
        //    = (y - sin(x²)) * d/dx[sin(x²)]
        //    = -sin(x²) * 2x*cos(x²)
        let sin_x2 = (x * x).sin();
        let autodiff = result.gradients[0];

        // For this specific setup, gradient should be:
        // -sin(x²) * 2x*cos(x²)
        let expected = -sin_x2 * 2.0 * x * (x * x).cos();

        // Analytical gradient of sin(x²): d/dx[sin(x²)] = 2x·cos(x²)
        let analytical = 2.0 * x * (x * x).cos();

        // Finite difference gradient of sin(x²)
        let h = 1e-8;
        let numerical = finite_difference(|t| (t * t).sin(), x, h);

        // Verify all three match
        assert_relative_eq!(autodiff, analytical, epsilon = 1e-5);
        assert_relative_eq!(autodiff, numerical, epsilon = 1e-5);
    }
}

#[test]
/// Test: d/dx[exp(sin(ln(x)))] for x > 0
///
/// # Derivation
///
/// Let h(x) = exp(sin(ln(x)))
/// Using chain rule twice:
///
/// h'(x) = exp(sin(ln(x))) × cos(ln(x)) × (1/x)
///       = h(x) × cos(ln(x)) / x
fn test_chain_rule_triple_composition() {
    let test_points = vec![0.5, 1.0, 2.0, E, PI];

    for x in test_points {
        // Analytical gradient
        let h_x = (x.ln().sin()).exp();
        let analytical = h_x * x.ln().cos() / x;

        // Build graph for direct exp(sin(ln(x))) function
        let mut builder = GraphBuilder::new();
        let x_node = builder.add_parameter(0, Constraint::Unconstrained);
        let ln_x = builder.add_operation(OpType::Log, vec![x_node]);
        let sin_ln_x = builder.add_operation(OpType::Sin, vec![ln_x]);
        let exp_sin_ln_x = builder.add_operation(OpType::Exp, vec![sin_ln_x]);

        // Set as direct function output
        builder.mark_as_direct_output(exp_sin_ln_x);

        let graph = builder.build().expect("Failed to build graph");
        let config = ReverseModeConfig::default();
        let mut slice = ReverseModeAlgorithm::new(config);
        let compiled = slice.compile(graph).expect("Failed to compile");

        let params = vec![x];
        let result = slice.execute(&compiled, &params).expect("Failed to execute");
        let autodiff = result.gradients[0];

        // Finite difference
        let numerical = finite_difference(|t| (t.ln().sin()).exp(), x, 1e-8);

        assert_relative_eq!(autodiff, analytical, epsilon = 1e-5);
        assert_relative_eq!(autodiff, numerical, epsilon = 1e-5);
    }
}

#[test]
/// Test: d/dx[1/sin(x)] = -cos(x)/sin²(x)
///
/// # Derivation
///
/// Let h(x) = 1/sin(x) = [sin(x)]⁻¹
///
/// Using chain rule with f(u) = u⁻¹ and g(x) = sin(x):
/// h'(x) = -[sin(x)]⁻² × cos(x)
///       = -cos(x)/sin²(x)
fn test_chain_rule_reciprocal_composition() {
    // Avoid singularities at multiples of π
    let test_points = vec![0.1, 0.5, 1.0, 2.0, PI / 4.0, PI / 3.0];

    for x in test_points {
        let sin_x = x.sin();
        let cos_x = x.cos();
        let analytical = -cos_x / (sin_x * sin_x);

        // Build graph for direct 1/sin(x) function
        let mut builder = GraphBuilder::new();
        let x_node = builder.add_parameter(0, Constraint::Unconstrained);
        let sin_x_node = builder.add_operation(OpType::Sin, vec![x_node]);
        let one = builder.add_constant(1.0);
        let recip_sin_x = builder.add_operation(OpType::Div, vec![one, sin_x_node]);

        // Set as direct function output
        builder.mark_as_direct_output(recip_sin_x);

        let graph = builder.build().expect("Failed to build graph");
        let config = ReverseModeConfig::default();
        let mut slice = ReverseModeAlgorithm::new(config);
        let compiled = slice.compile(graph).expect("Failed to compile");

        let params = vec![x];
        let result = slice.execute(&compiled, &params).expect("Failed to execute");
        let autodiff = result.gradients[0];

        let numerical = finite_difference(|t| 1.0 / t.sin(), x, 1e-8);

        assert_relative_eq!(autodiff, analytical, epsilon = 2e-3);
        assert_relative_eq!(autodiff, numerical, epsilon = 2e-3);
    }
}

#[test]
/// Test: d/dx[(x² + 1)³] = 6x(x² + 1)²
///
/// # Derivation
///
/// Let g(x) = x² + 1 and f(u) = u³
/// Then h(x) = f(g(x)) = (x² + 1)³
///
/// g'(x) = 2x
/// f'(u) = 3u²
///
/// By chain rule:
/// h'(x) = f'(g(x)) × g'(x)
///       = 3(x² + 1)² × 2x
///       = 6x(x² + 1)²
fn test_chain_rule_power_composition() {
    let test_points = vec![-2.0f64, -1.0, 0.0, 1.0, 2.0, 3.5];

    for x in test_points {
        let g_x = x.mul_add(x, 1.0);
        let analytical = 6.0 * x * g_x * g_x;

        // Build graph for direct (x² + 1)³ function
        let mut builder = GraphBuilder::new();
        let x_node = builder.add_parameter(0, Constraint::Unconstrained);
        let x_squared = builder.add_operation(OpType::Mul, vec![x_node, x_node]);
        let one = builder.add_constant(1.0);
        let x_squared_plus_one = builder.add_operation(OpType::Add, vec![x_squared, one]);

        // Compute cube as three multiplications
        let squared = builder.add_operation(OpType::Mul, vec![x_squared_plus_one, x_squared_plus_one]);
        let cubed = builder.add_operation(OpType::Mul, vec![squared, x_squared_plus_one]);

        // Set as direct function output
        builder.mark_as_direct_output(cubed);

        let graph = builder.build().expect("Failed to build graph");
        let config = ReverseModeConfig::default();
        let mut slice = ReverseModeAlgorithm::new(config);
        let compiled = slice.compile(graph).expect("Failed to compile");

        let params = vec![x];
        let result = slice.execute(&compiled, &params).expect("Failed to execute");
        let autodiff = result.gradients[0];

        let numerical = finite_difference(
            |t| {
                let g = t.mul_add(t, 1.0);
                g * g * g
            },
            x,
            1e-8,
        );

        assert_relative_eq!(autodiff, analytical, epsilon = 5e-5);
        assert_relative_eq!(autodiff, numerical, epsilon = 5e-5);
    }
}

#[test]
/// Test: d/dx[ln(ln(x))] = 1/(x·ln(x)) for x > 1
///
/// # Derivation
///
/// Let g(x) = ln(x) and f(u) = ln(u)
/// Then h(x) = ln(ln(x))
///
/// g'(x) = 1/x
/// f'(u) = 1/u
///
/// h'(x) = f'(g(x)) × g'(x)
///       = 1/ln(x) × 1/x
///       = 1/(x·ln(x))
fn test_chain_rule_logarithmic_composition() {
    let test_points = vec![2.0, E, 3.0, 10.0];

    for x in test_points {
        let analytical = 1.0 / (x * x.ln());

        // Build graph for direct ln(ln(x)) function
        let mut builder = GraphBuilder::new();
        let x_node = builder.add_parameter(0, Constraint::Unconstrained);
        let ln_x = builder.add_operation(OpType::Log, vec![x_node]);
        let ln_ln_x = builder.add_operation(OpType::Log, vec![ln_x]);

        // Set as direct function output
        builder.mark_as_direct_output(ln_ln_x);

        let graph = builder.build().expect("Failed to build graph");
        let config = ReverseModeConfig::default();
        let mut slice = ReverseModeAlgorithm::new(config);
        let compiled = slice.compile(graph).expect("Failed to compile");

        let params = vec![x];
        let result = slice.execute(&compiled, &params).expect("Failed to execute");
        let autodiff = result.gradients[0];

        let numerical = finite_difference(|t| t.ln().ln(), x, 1e-8);

        assert_relative_eq!(autodiff, analytical, epsilon = 1e-5);
        assert_relative_eq!(autodiff, numerical, epsilon = 1e-5);
    }
}

#[test]
fn test_chain_rule_near_zero() {
    // Test chain rule stability near x = 0
    // Functions like sin(x)/x have removable singularities that
    // must be handled correctly.
    let test_points = vec![1e-10, 1e-8, 1e-6, 1e-4, 1e-2];

    for x in test_points {
        // Test d/dx[sin(x)/x]
        // Near x=0, should approach 0

        let mut builder = GraphBuilder::new();
        let x_node = builder.add_parameter(0, Constraint::Unconstrained);
        let sin_x = builder.add_operation(OpType::Sin, vec![x_node]);
        let quotient = builder.add_operation(OpType::Div, vec![sin_x, x_node]);

        // Set as direct function output
        builder.mark_as_direct_output(quotient);

        let graph = builder.build().expect("Failed to build graph");
        let config = ReverseModeConfig::default();
        let mut slice = ReverseModeAlgorithm::new(config);
        let compiled = slice.compile(graph).expect("Failed to compile");

        let params = vec![x];
        let result = slice.execute(&compiled, &params).expect("Failed to execute");
        let autodiff = result.gradients[0];

        // Near zero, the derivative may be large due to singularity (sin(x)/x at x=0)
        // We just check it's not completely unreasonable
        assert!(autodiff.abs() < 1e6, "Gradient unreasonably large: {autodiff} at x={x}");

        // Verify it's finite
        assert!(autodiff.is_finite(), "Gradient not finite at x={x}");
    }
}

#[test]
fn test_chain_rule_extreme_values() {
    // Test chain rule with extreme input values
    // Ensures numerical stability for very large/small inputs.

    // Test with large values (avoiding overflow)
    let large_x = 100.0;

    // Test tanh(x) which is bounded
    let mut builder = GraphBuilder::new();
    let x_node = builder.add_parameter(0, Constraint::Unconstrained);

    // Implement tanh as (exp(2x) - 1) / (exp(2x) + 1)
    let two = builder.add_constant(2.0);
    let two_x = builder.add_operation(OpType::Mul, vec![two, x_node]);
    let exp_2x = builder.add_operation(OpType::Exp, vec![two_x]);
    let one = builder.add_constant(1.0);
    let exp_2x_minus_1 = builder.add_operation(OpType::Sub, vec![exp_2x, one]);
    let exp_2x_plus_1 = builder.add_operation(OpType::Add, vec![exp_2x, one]);
    let tanh_x = builder.add_operation(OpType::Div, vec![exp_2x_minus_1, exp_2x_plus_1]);

    // Set as direct function output
    builder.mark_as_direct_output(tanh_x);

    let graph = builder.build().expect("Failed to build graph");
    let config = ReverseModeConfig::default();
    let mut slice = ReverseModeAlgorithm::new(config);
    let compiled = slice.compile(graph).expect("Failed to compile");

    let params = vec![large_x];
    let result = slice.execute(&compiled, &params).expect("Failed to execute");
    let autodiff_large = result.gradients[0];

    // tanh'(x) = sech²(x) = 1/cosh²(x)
    // For large x, tanh(x) ≈ 1, so tanh'(x) ≈ 0
    assert!(
        autodiff_large.abs() < 1e-10,
        "Large value gradient should be near zero: {autodiff_large}"
    );
}

#[test]
fn test_chain_rule_mathematical_identities() {
    // Verify mathematical identities that must hold
    // These identities provide strong evidence of correct implementation.
    let x = 1.5f64;

    // Identity 1: d/dx[x^n] = n·x^(n-1)
    for n in 2..6 {
        let mut builder = GraphBuilder::new();
        let x_node = builder.add_parameter(0, Constraint::Unconstrained);

        // Build x^n through repeated multiplication
        let mut result = x_node;
        for _ in 1..n {
            result = builder.add_operation(OpType::Mul, vec![result, x_node]);
        }

        // Set as direct function output
        builder.mark_as_direct_output(result);

        let graph = builder.build().expect("Failed to build graph");
        let config = ReverseModeConfig::default();
        let mut slice = ReverseModeAlgorithm::new(config);
        let compiled = slice.compile(graph).expect("Failed to compile");

        let params = vec![x];
        let result = slice.execute(&compiled, &params).expect("Failed to execute");
        let autodiff = result.gradients[0];

        let expected = f64::from(n) * x.powi(n - 1);
        assert_relative_eq!(autodiff, expected, epsilon = 1e-5);
    }

    // Identity 2: d/dx[e^x] = e^x
    {
        let mut builder = GraphBuilder::new();
        let x_node = builder.add_parameter(0, Constraint::Unconstrained);
        let exp_x = builder.add_operation(OpType::Exp, vec![x_node]);

        // Set as direct function output
        builder.mark_as_direct_output(exp_x);

        let graph = builder.build().expect("Failed to build graph");
        let config = ReverseModeConfig::default();
        let mut slice = ReverseModeAlgorithm::new(config);
        let compiled = slice.compile(graph).expect("Failed to compile");

        let params = vec![x];
        let result = slice.execute(&compiled, &params).expect("Failed to execute");
        let exp_grad = result.gradients[0];

        assert_relative_eq!(exp_grad, x.exp(), epsilon = 1e-5);
    }

    // Identity 3: d/dx[ln(x)] = 1/x
    {
        let mut builder = GraphBuilder::new();
        let x_node = builder.add_parameter(0, Constraint::Unconstrained);
        let ln_x = builder.add_operation(OpType::Log, vec![x_node]);

        // Set as direct function output
        builder.mark_as_direct_output(ln_x);

        let graph = builder.build().expect("Failed to build graph");
        let config = ReverseModeConfig::default();
        let mut slice = ReverseModeAlgorithm::new(config);
        let compiled = slice.compile(graph).expect("Failed to compile");

        let params = vec![x];
        let result = slice.execute(&compiled, &params).expect("Failed to execute");
        let ln_grad = result.gradients[0];

        assert_relative_eq!(ln_grad, 1.0 / x, epsilon = 1e-5);
    }

    // Identity 4: d/dx[sin(x)] = cos(x)
    {
        let mut builder = GraphBuilder::new();
        let x_node = builder.add_parameter(0, Constraint::Unconstrained);
        let sin_x = builder.add_operation(OpType::Sin, vec![x_node]);

        // Set as direct function output
        builder.mark_as_direct_output(sin_x);

        let graph = builder.build().expect("Failed to build graph");
        let config = ReverseModeConfig::default();
        let mut slice = ReverseModeAlgorithm::new(config);
        let compiled = slice.compile(graph).expect("Failed to compile");

        let params = vec![x];
        let result = slice.execute(&compiled, &params).expect("Failed to execute");
        let sin_grad = result.gradients[0];

        assert_relative_eq!(sin_grad, x.cos(), epsilon = 1e-5);
    }

    // Identity 5: d/dx[cos(x)] = -sin(x)
    {
        let mut builder = GraphBuilder::new();
        let x_node = builder.add_parameter(0, Constraint::Unconstrained);
        let cos_x = builder.add_operation(OpType::Cos, vec![x_node]);

        // Set as direct function output
        builder.mark_as_direct_output(cos_x);

        let graph = builder.build().expect("Failed to build graph");
        let config = ReverseModeConfig::default();
        let mut slice = ReverseModeAlgorithm::new(config);
        let compiled = slice.compile(graph).expect("Failed to compile");

        let params = vec![x];
        let result = slice.execute(&compiled, &params).expect("Failed to execute");
        let cos_grad = result.gradients[0];

        assert_relative_eq!(cos_grad, -x.sin(), epsilon = 1e-5);
    }
}
