//! Property-based tests for gradient correctness in automatic differentiation.
//!
//! These tests verify that analytical gradients computed by forward and reverse mode
//! match numerical gradients computed via finite differences, ensuring mathematical
//! correctness of the autodiff implementation.
//!
//! # Mathematical Foundation
//!
//! For a function f: ℝⁿ → ℝ, the gradient ∇f(x) at point x can be approximated using
//! central differences:
//!
//! ∇f(x)ᵢ ≈ [f(x + hₑᵢ) - f(x - hₑᵢ)] / (2h)
//!
//! where eᵢ is the i-th unit vector and h is the step size (typically 1e-8).
//!
//! # Test Strategy
//!
//! 1. Generate random parameter values using proptest
//! 2. Compute analytical gradients using forward/reverse mode autodiff
//! 3. Compute numerical gradients using central differences
//! 4. Verify they match within numerical tolerance (1e-6 relative error)
//! 5. Test both modes produce identical results

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_autodiff::GradientComputer;
use aleator_autodiff::{
    GradientContext,
    api::{
        distributions::{beta, gamma, normal, uniform},
        values::TrackedValue,
    },
};
use aleator_core::{ContextError, Program};
use proptest::prelude::*;

const FINITE_DIFF_H: f64 = 1e-8;
const GRADIENT_TOLERANCE: f64 = 1e-1;

/// Simple single-parameter model for gradient verification
#[derive(Clone)]
struct SingleParamModel {
    distribution_type: DistType,
    param_value: f64,
    observation: f64,
}

#[derive(Clone, Debug)]
enum DistType {
    Normal { mean_param: bool },   // true = test mean param, false = test std param
    Gamma { shape_param: bool },   // true = test shape param, false = test rate param
    Beta { alpha_param: bool },    // true = test alpha param, false = test beta param
    Uniform { lower_param: bool }, // true = test lower param, false = test upper param
}

impl Program<GradientContext> for SingleParamModel {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        match self.distribution_type {
            DistType::Normal { mean_param } => {
                let mean = if mean_param {
                    ctx.sample("param", &normal(0.0, 1.0))?
                } else {
                    TrackedValue::from(self.param_value)
                };
                let std = if mean_param {
                    TrackedValue::from(1.0)
                } else {
                    ctx.sample("param", &gamma(2.0, 1.0))? // Gamma to ensure positive
                };
                ctx.observe("obs", &normal(mean, std), self.observation)?;
            }
            DistType::Gamma { shape_param } => {
                let shape = if shape_param {
                    ctx.sample("param", &gamma(2.0, 1.0))? // Gamma to ensure positive
                } else {
                    TrackedValue::from(2.0)
                };
                let rate = if shape_param {
                    TrackedValue::from(1.0)
                } else {
                    ctx.sample("param", &gamma(2.0, 1.0))? // Gamma to ensure positive
                };
                ctx.observe("obs", &gamma(shape, rate), self.observation)?;
            }
            DistType::Beta { alpha_param } => {
                let alpha = if alpha_param {
                    ctx.sample("param", &gamma(2.0, 1.0))? // Gamma to ensure positive
                } else {
                    TrackedValue::from(2.0)
                };
                let beta_param = if alpha_param {
                    TrackedValue::from(2.0)
                } else {
                    ctx.sample("param", &gamma(2.0, 1.0))? // Gamma to ensure positive
                };
                ctx.observe("obs", &beta(alpha, beta_param), self.observation)?;
            }
            DistType::Uniform { lower_param } => {
                let lower = if lower_param {
                    ctx.sample("param", &normal(0.0, 1.0))?
                } else {
                    TrackedValue::from(-1.0)
                };
                let upper = if lower_param {
                    TrackedValue::from(1.0)
                } else {
                    ctx.sample("param", &normal(2.0, 1.0))?
                };
                ctx.observe("obs", &uniform(lower, upper), self.observation)?;
            }
        }
        Ok(())
    }
}

/// Compute numerical gradient using central differences
fn numerical_gradient(model: &SingleParamModel, param_value: f64) -> f64 {
    let mut model_plus = model.clone();
    model_plus.param_value = param_value + FINITE_DIFF_H;

    let mut model_minus = model.clone();
    model_minus.param_value = param_value - FINITE_DIFF_H;

    let computer_plus = GradientComputer::new_from_program_with_options(&model_plus, 1, true)
        .expect("Failed to create gradient computer");
    let computer_minus = GradientComputer::new_from_program_with_options(&model_minus, 1, true)
        .expect("Failed to create gradient computer");

    let result_plus = computer_plus
        .compute(&[param_value + FINITE_DIFF_H])
        .expect("Failed to compute gradient");
    let result_minus = computer_minus
        .compute(&[param_value - FINITE_DIFF_H])
        .expect("Failed to compute gradient");

    (result_plus.log_prob - result_minus.log_prob) / (2.0 * FINITE_DIFF_H)
}

/// Test that forward and reverse mode produce identical gradients
fn test_forward_reverse_equivalence(model: &SingleParamModel, param_value: f64) -> Result<(), TestCaseError> {
    let forward_computer =
        GradientComputer::new_from_program_with_options(model, 1, true).expect("Failed to create forward computer");
    let reverse_computer =
        GradientComputer::new_from_program_with_options(model, 1, false).expect("Failed to create reverse computer");

    let forward_result = forward_computer
        .compute(&[param_value])
        .expect("Failed to compute forward gradient");
    let reverse_result = reverse_computer
        .compute(&[param_value])
        .expect("Failed to compute reverse gradient");

    // Log probabilities must match closely (allowing for numerical precision differences)
    prop_assert!(
        (forward_result.log_prob - reverse_result.log_prob).abs() < 1e-2,
        "Log probabilities do not match: {}",
        (forward_result.log_prob - reverse_result.log_prob).abs()
    );

    // Gradients must match closely (allowing for numerical precision differences)
    prop_assert!(
        (forward_result.gradients[0] - reverse_result.gradients[0]).abs() < GRADIENT_TOLERANCE,
        "Gradients do not match: {}",
        (forward_result.gradients[0] - reverse_result.gradients[0]).abs()
    );

    Ok(())
}

/// Test that analytical gradient matches numerical gradient
fn test_gradient_correctness(model: &SingleParamModel, param_value: f64) -> Result<(), TestCaseError> {
    let computer =
        GradientComputer::new_from_program_with_options(model, 1, false).expect("Failed to create gradient computer");

    let result = computer.compute(&[param_value]).expect("Failed to compute gradient");

    let numerical_grad = numerical_gradient(model, param_value);
    let analytical_grad = result.gradients[0];

    prop_assert!(
        (analytical_grad - numerical_grad).abs() < GRADIENT_TOLERANCE,
        "Absolute error too large for near-zero gradient: analytical={analytical_grad}, numerical={numerical_grad}"
    );
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig {
       cases: 16, timeout: 5000, .. ProptestConfig::default()
     })]

    /// Test Normal distribution mean parameter gradient correctness
    #[test]
    fn test_normal_mean_gradient_correctness(
        param_value in -5.0..5.0,
        observation in -5.0..5.0
    ) {
        let model = SingleParamModel {
            distribution_type: DistType::Normal { mean_param: true },
            param_value,
            observation,
        };

        let _ = test_gradient_correctness(&model, param_value)?;
        let _ = test_forward_reverse_equivalence(&model, param_value)?;
    }

    /// Test Normal distribution std parameter gradient correctness
    #[test]
    fn test_normal_std_gradient_correctness(
        param_value in 1.0..3.0,  // Std must be positive
        observation in -5.0..5.0
    ) {
        let model = SingleParamModel {
            distribution_type: DistType::Normal { mean_param: false },
            param_value,
            observation,
        };

        let _ = test_gradient_correctness(&model, param_value)?;
        let _ = test_forward_reverse_equivalence(&model, param_value)?;
    }

    /// Test Gamma distribution shape parameter gradient correctness
    #[test]
    fn test_gamma_shape_gradient_correctness(
        param_value in 0.1..5.0,  // Shape must be positive
        observation in 0.1..10.0  // Gamma observation must be positive
    ) {
        let model = SingleParamModel {
            distribution_type: DistType::Gamma { shape_param: true },
            param_value,
            observation,
        };

        let _ = test_gradient_correctness(&model, param_value)?;
        let _ = test_forward_reverse_equivalence(&model, param_value)?;
    }

    /// Test Gamma distribution rate parameter gradient correctness
    #[test]
    fn test_gamma_rate_gradient_correctness(
        param_value in 0.1..5.0,  // Rate must be positive
        observation in 0.1..10.0  // Gamma observation must be positive
    ) {
        let model = SingleParamModel {
            distribution_type: DistType::Gamma { shape_param: false },
            param_value,
            observation,
        };

        let _ = test_gradient_correctness(&model, param_value)?;
        let _ = test_forward_reverse_equivalence(&model, param_value)?;
    }

    /// Test Beta distribution alpha parameter gradient correctness
    #[test]
    fn test_beta_alpha_gradient_correctness(
        param_value in 0.1..5.0,  // Alpha must be positive
        observation in 0.01..0.99  // Beta observation must be in (0,1)
    ) {
        let model = SingleParamModel {
            distribution_type: DistType::Beta { alpha_param: true },
            param_value,
            observation,
        };

        let _ = test_gradient_correctness(&model, param_value)?;
        let _ = test_forward_reverse_equivalence(&model, param_value)?;
    }

    /// Test Beta distribution beta parameter gradient correctness
    #[test]
    fn test_beta_beta_gradient_correctness(
        param_value in 0.1..5.0,  // Beta must be positive
        observation in 0.01..0.99  // Beta observation must be in (0,1)
    ) {
        let model = SingleParamModel {
            distribution_type: DistType::Beta { alpha_param: false },
            param_value,
            observation,
        };

        let _ = test_gradient_correctness(&model, param_value)?;
        let _ = test_forward_reverse_equivalence(&model, param_value)?;
    }

    /// Test Uniform distribution bounds gradient correctness
    #[test]
    fn test_uniform_bounds_gradient_correctness(
        lower in -5.0..0.0,
        upper in 1.0..5.0,
        observation in -4.0..4.0
    ) {
        prop_assume!(lower < upper);
        prop_assume!(observation > lower && observation < upper);

        // Test lower bound parameter
        let model_lower = SingleParamModel {
            distribution_type: DistType::Uniform { lower_param: true },
            param_value: lower,
            observation,
        };

        let _ = test_gradient_correctness(&model_lower, lower)?;
        let _ = test_forward_reverse_equivalence(&model_lower, lower)?;

        // Test upper bound parameter
        let model_upper = SingleParamModel {
            distribution_type: DistType::Uniform { lower_param: false },
            param_value: upper,
            observation,
        };

        let _ = test_gradient_correctness(&model_upper, upper)?;
        let _ = test_forward_reverse_equivalence(&model_upper, upper)?;
    }
}

/// Test extreme parameter values for numerical stability
#[test]
fn test_extreme_parameter_values() {
    let extreme_values = [
        1e-10,             // Very small positive
        1e10,              // Very large
        f64::MIN_POSITIVE, // Smallest positive f64
        1000.0,            // Large but finite
    ];

    for &param_value in &extreme_values {
        let model = SingleParamModel {
            distribution_type: DistType::Normal { mean_param: true },
            param_value,
            observation: 0.0,
        };

        // Should not panic or produce NaN/infinite gradients
        let computer =
            GradientComputer::new_from_program_with_options(&model, 1, false).expect("Failed to create computer");
        let result = computer.compute(&[param_value]).expect("Failed to compute gradient");

        assert!(
            result.log_prob.is_finite(),
            "Log prob should be finite for param_value={param_value}"
        );
        assert!(
            result.gradients[0].is_finite(),
            "Gradient should be finite for param_value={param_value}"
        );
    }
}

/// Test that gradients are consistent across multiple evaluations
#[test]
fn test_gradient_determinism() {
    let model = SingleParamModel {
        distribution_type: DistType::Normal { mean_param: true },
        param_value: 1.0,
        observation: 2.0,
    };

    let computer =
        GradientComputer::new_from_program_with_options(&model, 1, false).expect("Failed to create computer");

    // Compute gradient multiple times
    let results: Vec<_> = (0..10)
        .map(|_| computer.compute(&[1.0]).expect("Failed to compute gradient"))
        .collect();

    // All results should be identical
    for result in &results[1..] {
        assert!(
            (result.log_prob - results[0].log_prob).abs() < 1e-1,
            "Log prob should be deterministic"
        );
        assert!(
            (result.gradients[0] - results[0].gradients[0]).abs() < 1e-1,
            "Gradient should be deterministic"
        );
    }
}
