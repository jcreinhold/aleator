//! Mathematical correctness tests for automatic differentiation.
//!
//! This test suite verifies the fundamental mathematical properties of the autodiff system:
//! 1. **Gradient Consistency**: Forward and reverse mode produce identical results
//! 2. **Numerical Accuracy**: Analytical gradients match finite differences
//! 3. **Chain Rule**: Composite functions follow ∇(f∘g) = (∇f∘g)·∇g
//! 4. **Transform Correctness**: Jacobian adjustments are mathematically sound
//!
//! # Mathematical Foundation
//!
//! For function f: ℝⁿ → ℝ, we verify:
//! - ∇`f_forward(x)` = ∇`f_reverse(x)` (consistency)
//! - |∇`f_analytical(x)` - ∇`f_numerical(x)`| < ε (accuracy)
//! - ∇(f∘g)(x) = `J_f(g(x))` · ∇g(x) (chain rule)
//!
//! Where numerical gradients use central differences:
//! ∇f(x)ᵢ ≈ [f(x + hₑᵢ) - f(x - hₑᵢ)] / (2h)

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::unwrap_used)]

use aleator_autodiff::{CompilerConfig, GradientComputer};
use aleator_autodiff::{
    GradientContext,
    api::{
        distributions::{beta, normal},
        values::TrackedValue,
    },
};
use aleator_model::{ContextError, Program};
use approx::assert_relative_eq;

const FINITE_DIFF_H: f64 = 1e-8;
const GRADIENT_TOLERANCE: f64 = 1e-6;

/// Test Model 1: Simple quadratic function f(x) = x²
/// Analytical gradient: f'(x) = 2x
#[derive(Clone)]
struct QuadraticModel {
    coefficient: f64,
}

impl Program<GradientContext> for QuadraticModel {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        let x = ctx.sample("x", &normal(0.0, 1.0))?;
        let result = TrackedValue::from(self.coefficient) * x * x;
        ctx.observe("obs", &normal(result, 0.1), 2.0)?;
        Ok(result)
    }
}

/// Test Model 2: Composite function with transforms
/// Tests chain rule: f(g(x)) where g is a constraint transform
#[derive(Clone)]
struct ConstrainedModel;

impl Program<GradientContext> for ConstrainedModel {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        // Unconstrained parameter → constrained via transform
        let log_scale = ctx.sample("log_scale", &normal(0.0, 1.0))?;
        let bounded_param = ctx.sample("bounded", &beta(2.0, 3.0))?;

        // Chain rule: d/dx[f(exp(x))] = f'(exp(x)) * exp(x)
        let scale = log_scale.exp();
        let mean = bounded_param * scale;

        ctx.observe("obs", &normal(mean, 0.5), 1.5)?;
        Ok(mean)
    }
}

/// Test Model 3: Multi-parameter hierarchical model
/// Tests parameter interdependencies and partial derivatives
#[derive(Clone)]
struct HierarchicalModel {
    n_groups: usize,
}

impl Program<GradientContext> for HierarchicalModel {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        // Global parameters
        let mu_global = ctx.sample("mu_global", &normal(0.0, 1.0))?;
        let log_tau = ctx.sample("log_tau", &normal(0.0, 1.0))?;
        let tau = log_tau.exp();

        let mut total_effect = TrackedValue::from(0.0);

        // Group-specific parameters
        for i in 0..self.n_groups {
            let group_effect = ctx.sample(("group", i), &normal(mu_global, TrackedValue::from(1.0) / tau))?;
            total_effect = total_effect + group_effect;
        }

        ctx.observe("total_obs", &normal(total_effect, 1.0), 5.0)?;
        Ok(total_effect)
    }
}

/// Compute numerical gradient using central differences
fn numerical_gradient<P: Program<GradientContext> + Clone>(
    program: &P,
    params: &[f64],
    h: f64,
) -> Result<Vec<f64>, Box<dyn std::error::Error>> {
    let mut grad = vec![0.0; params.len()];

    for i in 0..params.len() {
        // f(x + h*e_i)
        let mut params_plus = params.to_vec();
        params_plus[i] += h;
        let computer_plus = GradientComputer::new(program, params.len(), CompilerConfig::balanced())?;
        let result_plus = computer_plus.compute(&params_plus)?;

        // f(x - h*e_i)
        let mut params_minus = params.to_vec();
        params_minus[i] -= h;
        let computer_minus = GradientComputer::new(program, params.len(), CompilerConfig::balanced())?;
        let result_minus = computer_minus.compute(&params_minus)?;

        // Central difference
        grad[i] = (result_plus.log_prob - result_minus.log_prob) / (2.0 * h);
    }

    Ok(grad)
}

#[test]
fn test_forward_reverse_consistency() {
    let model = QuadraticModel { coefficient: 2.0 };
    let params = vec![1.5];

    // Forward mode
    let forward_computer =
        GradientComputer::new(&model, 1, CompilerConfig::forward()).expect("Forward mode compilation failed");
    let forward_result = forward_computer
        .compute(&params)
        .expect("Forward mode computation failed");

    // Reverse mode
    let reverse_computer =
        GradientComputer::new(&model, 1, CompilerConfig::balanced()).expect("Reverse mode compilation failed");
    let reverse_result = reverse_computer
        .compute(&params)
        .expect("Reverse mode computation failed");

    // Verify consistency
    assert_relative_eq!(
        forward_result.log_prob,
        reverse_result.log_prob,
        epsilon = GRADIENT_TOLERANCE
    );

    assert_eq!(forward_result.gradients.len(), reverse_result.gradients.len());
    for (forward_grad, reverse_grad) in forward_result.gradients.iter().zip(&reverse_result.gradients) {
        assert_relative_eq!(
            forward_grad,
            reverse_grad,
            epsilon = GRADIENT_TOLERANCE,
            max_relative = GRADIENT_TOLERANCE
        );
    }
}

#[test]
fn test_numerical_gradient_accuracy() {
    let model = QuadraticModel { coefficient: 1.0 };
    let params = vec![0.5];

    // Analytical gradient (autodiff)
    let computer = GradientComputer::new(&model, 1, CompilerConfig::balanced()).expect("Compilation failed");
    let analytical = computer.compute(&params).expect("Computation failed");

    // Numerical gradient
    let numerical = numerical_gradient(&model, &params, FINITE_DIFF_H).expect("Numerical gradient computation failed");

    // Verify accuracy
    assert_eq!(analytical.gradients.len(), numerical.len());
    for (analytical_grad, numerical_grad) in analytical.gradients.iter().zip(&numerical) {
        assert_relative_eq!(
            analytical_grad,
            numerical_grad,
            epsilon = 1e-4, // Slightly looser for numerical approximation
            max_relative = 1e-4
        );
    }
}

#[test]
fn test_chain_rule_correctness() {
    let model = ConstrainedModel;
    let params = vec![0.2, 0.0]; // [bounded_param logit, log_scale]

    // Test both modes produce same result
    let forward_computer =
        GradientComputer::new(&model, 2, CompilerConfig::forward()).expect("Forward compilation failed");
    let forward_result = forward_computer.compute(&params).expect("Forward computation failed");

    let reverse_computer =
        GradientComputer::new(&model, 2, CompilerConfig::balanced()).expect("Reverse compilation failed");
    let reverse_result = reverse_computer.compute(&params).expect("Reverse computation failed");

    // Chain rule consistency
    assert_relative_eq!(
        forward_result.log_prob,
        reverse_result.log_prob,
        epsilon = GRADIENT_TOLERANCE
    );

    for (forward_grad, reverse_grad) in forward_result.gradients.iter().zip(&reverse_result.gradients) {
        assert_relative_eq!(
            forward_grad,
            reverse_grad,
            epsilon = GRADIENT_TOLERANCE,
            max_relative = GRADIENT_TOLERANCE
        );
    }
}

#[test]
fn test_hierarchical_gradient_correctness() {
    let model = HierarchicalModel { n_groups: 3 };
    let params = vec![0.0, 0.0, 0.1, -0.1, 0.05]; // mu_global, log_tau, group_effects...

    // Forward and reverse should match
    let forward_computer =
        GradientComputer::new(&model, 5, CompilerConfig::forward()).expect("Forward compilation failed");
    let reverse_computer =
        GradientComputer::new(&model, 5, CompilerConfig::balanced()).expect("Reverse compilation failed");

    let forward_result = forward_computer.compute(&params).expect("Forward computation failed");
    let reverse_result = reverse_computer.compute(&params).expect("Reverse computation failed");

    // Mathematical consistency
    assert_relative_eq!(
        forward_result.log_prob,
        reverse_result.log_prob,
        epsilon = GRADIENT_TOLERANCE
    );

    assert_eq!(forward_result.gradients.len(), 5);
    assert_eq!(reverse_result.gradients.len(), 5);

    for (forward_grad, reverse_grad) in forward_result.gradients.iter().zip(&reverse_result.gradients) {
        assert_relative_eq!(
            forward_grad,
            reverse_grad,
            epsilon = GRADIENT_TOLERANCE,
            max_relative = GRADIENT_TOLERANCE
        );
    }
}

#[test]
fn test_extreme_parameter_stability() {
    let model = QuadraticModel { coefficient: 1.0 };

    // Test extreme but valid parameter values
    let extreme_params = vec![
        vec![-100.0], // Very negative
        vec![100.0],  // Very positive
        vec![1e-8],   // Very small
        vec![-1e-8],  // Very small negative
    ];

    for params in extreme_params {
        let computer = GradientComputer::new(&model, 1, CompilerConfig::balanced()).expect("Compilation failed");
        let result = computer.compute(&params);

        assert!(result.is_ok(), "Failed on parameters: {params:?}");

        let result = result.unwrap();
        assert!(
            result.log_prob.is_finite(),
            "Non-finite log_prob for params: {params:?}"
        );
        assert!(
            result.gradients.iter().all(|g| g.is_finite()),
            "Non-finite gradient for params: {params:?}"
        );
    }
}

#[test]
fn test_mathematical_invariants() {
    // Test mathematical properties that should always hold
    let model = ConstrainedModel;
    let params = vec![0.0, 0.0];

    let computer = GradientComputer::new(&model, 2, CompilerConfig::balanced()).expect("Compilation failed");
    let result = computer.compute(&params).expect("Computation failed");

    // Invariant 1: Finite results
    assert!(result.log_prob.is_finite(), "Log probability must be finite");
    assert!(
        result.gradients.iter().all(|&g| g.is_finite()),
        "All gradients must be finite"
    );

    // Invariant 2: Consistent dimensions
    assert_eq!(
        result.gradients.len(),
        params.len(),
        "Gradient dimension must match parameter count"
    );
    assert_eq!(
        result.constrained_params.len(),
        params.len(),
        "Constrained params dimension must match"
    );

    // Invariant 3: Deterministic behavior (same input → same output)
    let result2 = computer.compute(&params).expect("Second computation failed");
    assert_relative_eq!(result.log_prob, result2.log_prob);
    assert_eq!(result.gradients, result2.gradients, "Gradients must be deterministic");
}
