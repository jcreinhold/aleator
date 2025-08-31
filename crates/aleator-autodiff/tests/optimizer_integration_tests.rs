//! Integration tests for autodiff optimizer correctness.
//!
//! # Design Rationale
//!
//! We test the optimizer through the public API to ensure optimizations
//! don't break user-facing functionality. These tests verify that CSE,
//! batch operations, and other optimizations preserve mathematical correctness.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_autodiff::{
    CompilerConfig, GradientComputer, GradientContext,
    api::{
        config::{ADMode, OptLevel},
        distributions::{beta, gamma, normal},
        values::TrackedValue,
    },
};
use aleator_model::{ContextError, Program};
use approx::assert_relative_eq;

/// Model that creates many duplicate subexpressions.
///
/// # Why This Model
///
/// This pattern triggers CSE optimization opportunities while also
/// testing the fix for the bug where removed nodes were still referenced.
#[derive(Clone)]
struct HierarchicalModelWithSharing {
    n_groups: usize,
}

impl Program<GradientContext> for HierarchicalModelWithSharing {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        // Hyperparameters
        let mu_global = ctx.sample("mu_global", &normal(0.0, 1.0))?;
        let log_tau = ctx.sample("log_tau", &normal(0.0, 0.5))?;
        let tau = log_tau.exp(); // Transform to positive

        let mut group_sum = TrackedValue::from(0.0);

        // Group parameters - creates duplicate 1/tau subexpressions
        for i in 0..self.n_groups {
            // This precision calculation appears in every group
            let precision = TrackedValue::from(1.0) / tau;
            let group_mu = ctx.sample(format!("group_{i}"), &normal(mu_global, precision))?;
            group_sum = group_sum + group_mu;
        }

        // Another use of the same precision calculation
        let final_precision = TrackedValue::from(1.0) / tau;
        ctx.observe("total", &normal(group_sum, final_precision), 5.0)?;

        Ok(group_sum)
    }
}

#[test]
fn test_optimizer_preserves_correctness_hierarchical() {
    let model = HierarchicalModelWithSharing { n_groups: 3 };
    let n_params = 2 + 3; // mu_global, log_tau, and 3 group parameters

    // Compile without optimization
    let config_no_opt = CompilerConfig {
        enable_cse: false,
        enable_batch_ops: false,
        opt_level: OptLevel::Debug,
        ..Default::default()
    };
    let computer_no_opt =
        GradientComputer::new(&model, n_params, config_no_opt).expect("Should compile without optimization");

    // Compile with full optimization
    let config_full_opt = CompilerConfig {
        enable_cse: true,
        enable_batch_ops: true,
        opt_level: OptLevel::Maximum,
        ..Default::default()
    };
    let computer_full_opt =
        GradientComputer::new(&model, n_params, config_full_opt).expect("Should compile with full optimization");

    // Test multiple parameter configurations
    let test_params = vec![
        vec![0.0, 0.0, 1.0, -1.0, 0.5],
        vec![1.0, -0.5, 2.0, -2.0, 0.0],
        vec![-1.0, 0.5, 0.0, 1.0, -0.5],
    ];

    for params in test_params {
        let result_no_opt = computer_no_opt
            .compute(&params)
            .expect("Unoptimized computation should succeed");
        let result_opt = computer_full_opt
            .compute(&params)
            .expect("Optimized computation should succeed");

        // Log probability must match
        assert_relative_eq!(
            result_no_opt.log_prob,
            result_opt.log_prob,
            epsilon = 1e-12,
            max_relative = 1e-12
        );

        // Gradients must match
        assert_eq!(result_no_opt.gradients.len(), result_opt.gradients.len());
        for (i, (grad_no_opt, grad_opt)) in result_no_opt.gradients.iter().zip(&result_opt.gradients).enumerate() {
            assert_relative_eq!(grad_no_opt, grad_opt, epsilon = 1e-12, max_relative = 1e-12);
            assert!(
                (grad_no_opt - grad_opt).abs() <= 1e-12,
                "Gradient mismatch at parameter {i}"
            );
        }

        // Constrained parameters must match
        assert_eq!(
            result_no_opt.constrained_params.len(),
            result_opt.constrained_params.len()
        );
        for (i, (param_no_opt, param_opt)) in result_no_opt
            .constrained_params
            .iter()
            .zip(&result_opt.constrained_params)
            .enumerate()
        {
            assert_relative_eq!(param_no_opt, param_opt, epsilon = 1e-12, max_relative = 1e-12);
            assert!(
                (param_no_opt - param_opt).abs() <= 1e-12,
                "Constrained parameter mismatch at index {i}"
            );
        }
    }
}

/// Model with parameters used in multiple roles.
///
/// # Why This Model
///
/// Tests that dual-role parameter detection works correctly with optimization.
/// A parameter used as both a distribution parameter and in computations
/// requires special handling in batch operations.
#[derive(Clone)]
struct DualRoleModel;

impl Program<GradientContext> for DualRoleModel {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        let scale = ctx.sample("scale", &gamma(2.0, 1.0))?;

        // scale is used as parameter for multiple distributions
        let x1 = ctx.sample("x1", &normal(0.0, scale))?;
        let x2 = ctx.sample("x2", &normal(0.0, scale))?;
        let x3 = ctx.sample("x3", &normal(0.0, scale))?;

        // scale also appears in observations
        ctx.observe("obs1", &normal(x1, scale), 1.0)?;
        ctx.observe("obs2", &normal(x2, scale), 2.0)?;
        ctx.observe("obs3", &normal(x3, scale), 1.5)?;

        Ok(x1 + x2 + x3)
    }
}

#[test]
fn test_optimizer_handles_dual_role_parameters() {
    let model = DualRoleModel;

    // Test both forward and reverse mode with optimization
    for ad_mode in [ADMode::Forward, ADMode::Reverse] {
        let config = CompilerConfig {
            ad_mode,
            enable_cse: true,
            enable_batch_ops: true,
            ..Default::default()
        };

        let computer = GradientComputer::new(&model, 4, config).expect("Should compile with dual-role parameters");

        let params = vec![1.0, 0.5, -0.5, 0.2];
        let result = computer
            .compute(&params)
            .expect("Should compute with dual-role parameters");

        assert!(result.log_prob.is_finite(), "Log prob should be finite");
        assert_eq!(result.gradients.len(), 4);
        assert!(
            result.gradients.iter().all(|g| g.is_finite()),
            "All gradients should be finite"
        );
    }
}

/// Model that should benefit from batch operations.
///
/// # Why This Model
///
/// Many independent observations of the same type should be
/// batched for performance without changing results.
#[derive(Clone)]
struct ManyObservationsModel {
    n_obs: usize,
}

impl Program<GradientContext> for ManyObservationsModel {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        let mu = ctx.sample("mu", &normal(0.0, 1.0))?;
        let sigma = ctx.sample("sigma", &gamma(2.0, 2.0))?;

        // Many independent observations
        for i in 0..self.n_obs {
            ctx.observe(format!("obs_{i}"), &normal(mu, sigma), i as f64)?;
        }

        Ok(mu)
    }
}

#[test]
fn test_batch_operations_preserve_correctness() {
    let model = ManyObservationsModel { n_obs: 10 };

    // Without batch operations
    let config_no_batch = CompilerConfig {
        enable_batch_ops: false,
        ..Default::default()
    };
    let computer_no_batch = GradientComputer::new(&model, 2, config_no_batch).expect("Should compile without batching");

    // With batch operations
    let config_batch = CompilerConfig {
        enable_batch_ops: true,
        ..Default::default()
    };
    let computer_batch = GradientComputer::new(&model, 2, config_batch).expect("Should compile with batching");

    let params = vec![0.5, 1.0];

    let result_no_batch = computer_no_batch.compute(&params).unwrap();
    let result_batch = computer_batch.compute(&params).unwrap();

    // Results should be identical
    assert_relative_eq!(result_no_batch.log_prob, result_batch.log_prob, epsilon = 1e-12);

    for (grad_no_batch, grad_batch) in result_no_batch.gradients.iter().zip(&result_batch.gradients) {
        assert_relative_eq!(grad_no_batch, grad_batch, epsilon = 1e-12);
    }
}

/// Model with constrained parameters.
///
/// # Why This Model
///
/// Ensures optimizations preserve parameter constraints correctly.
#[derive(Clone)]
struct ConstrainedParametersModel;

impl Program<GradientContext> for ConstrainedParametersModel {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        // Different constraint types
        let prob = ctx.sample("prob", &beta(2.0, 2.0))?; // [0,1]
        let rate = ctx.sample("rate", &gamma(3.0, 1.0))?; // positive
        let location = ctx.sample("location", &normal(0.0, 1.0))?; // unconstrained

        // Use in computations that might trigger CSE
        let p_squared = prob * prob;
        let another_p_squared = prob * prob; // duplicate

        let rate_inv = TrackedValue::from(1.0) / rate;
        let another_rate_inv = TrackedValue::from(1.0) / rate; // duplicate

        let result = location + p_squared + another_p_squared + rate_inv + another_rate_inv;

        ctx.observe("obs", &normal(result, 0.1), 2.5)?;

        Ok(result)
    }
}

#[test]
fn test_optimizer_preserves_constraints() {
    let model = ConstrainedParametersModel;

    // Test with full optimization
    let config = CompilerConfig {
        enable_cse: true,
        enable_batch_ops: true,
        opt_level: OptLevel::Maximum,
        ..Default::default()
    };

    let computer = GradientComputer::new(&model, 3, config).expect("Should compile with constraints");

    // Test multiple times to check consistency
    for _ in 0..5 {
        // Parameters in unconstrained space
        let params = vec![0.0, 0.5, -0.5]; // Will be transformed by constraints

        let result = computer.compute(&params).expect("Should compute with constraints");

        assert_eq!(result.constrained_params.len(), 3);

        // Check constraints are satisfied
        let prob = result.constrained_params[0];
        assert!(
            (0.0..=1.0).contains(&prob),
            "Beta parameter should be in [0,1], got {prob}"
        );

        let rate = result.constrained_params[1];
        assert!(rate > 0.0, "Gamma parameter should be positive, got {rate}");

        // Normal parameter is unconstrained - just check it's finite
        assert!(result.constrained_params[2].is_finite());
    }
}

/// Model that computes the same expression many times.
///
/// # Why This Model
///
/// Extreme test case for CSE - should eliminate many duplicates
/// without breaking the computation.
#[derive(Clone)]
struct ExtremeCSEModel;

impl Program<GradientContext> for ExtremeCSEModel {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        let x = ctx.sample("x", &normal(0.0, 1.0))?;

        // Compute x² many times (should all be eliminated except first)
        let mut sum = TrackedValue::from(0.0);
        for _ in 0..10 {
            let x_squared = x * x; // Same computation repeated
            sum = sum + x_squared;
        }

        ctx.observe("obs", &normal(sum, 0.1), 10.0)?;

        Ok(sum)
    }
}

#[test]
fn test_extreme_cse_optimization() {
    let model = ExtremeCSEModel;

    // No optimization
    let config_no_opt = CompilerConfig {
        enable_cse: false,
        ..Default::default()
    };
    let computer_no_opt = GradientComputer::new(&model, 1, config_no_opt).unwrap();

    // With CSE
    let config_cse = CompilerConfig {
        enable_cse: true,
        ..Default::default()
    };
    let computer_cse = GradientComputer::new(&model, 1, config_cse).unwrap();

    let params = vec![1.5];

    let result_no_opt = computer_no_opt.compute(&params).unwrap();
    let result_cse = computer_cse.compute(&params).unwrap();

    // Results must be identical despite heavy optimization
    assert_relative_eq!(result_no_opt.log_prob, result_cse.log_prob, epsilon = 1e-12);

    assert_relative_eq!(result_no_opt.gradients[0], result_cse.gradients[0], epsilon = 1e-12);
}

#[test]
fn test_optimizer_combinations() {
    // Test all combinations of optimizations
    let model = HierarchicalModelWithSharing { n_groups: 2 };
    let n_params = 4;
    let test_params = vec![0.5, -0.5, 1.0, -1.0];

    // Baseline: no optimization
    let config_none = CompilerConfig {
        enable_cse: false,
        enable_batch_ops: false,
        opt_level: OptLevel::Debug,
        ..Default::default()
    };
    let computer_none = GradientComputer::new(&model, n_params, config_none).unwrap();
    let baseline = computer_none.compute(&test_params).unwrap();

    // Test all combinations
    for enable_cse in [false, true] {
        for enable_batch in [false, true] {
            for opt_level in [OptLevel::Debug, OptLevel::Balanced, OptLevel::Maximum] {
                let config = CompilerConfig {
                    enable_cse,
                    enable_batch_ops: enable_batch,
                    opt_level,
                    ..Default::default()
                };

                let computer = GradientComputer::new(&model, n_params, config).unwrap_or_else(|_| {
                    panic!("Should compile with CSE={enable_cse}, batch={enable_batch}, level={opt_level:?}")
                });

                let result = computer.compute(&test_params).expect("Computation should succeed");

                // All combinations should give same result
                assert_relative_eq!(
                    baseline.log_prob,
                    result.log_prob,
                    epsilon = 1e-10,
                    max_relative = 1e-10
                );
                assert!(
                    (baseline.log_prob - result.log_prob).abs() <= 1e-10,
                    "Mismatch with CSE={enable_cse}, batch={enable_batch}, level={opt_level:?}"
                );
            }
        }
    }
}
