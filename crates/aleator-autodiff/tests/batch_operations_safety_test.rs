//! Comprehensive test suite for batch operation safety.
//!
//! This test suite verifies that batch operations work correctly in both
//! forward and reverse mode, especially for hierarchical models where
//! parameters can appear in multiple roles.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_autodiff::api::distributions::{gamma, normal};
use aleator_autodiff::{CompilerConfig, GradientComputer, GradientContext};
use aleator_model::{ContextError, Program};
use approx::assert_relative_eq;

/// Simple model with independent observations - should batch safely.
struct IndependentObservations {
    obs: Vec<f64>,
}

impl Program<GradientContext> for IndependentObservations {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        // Common parameters for all observations
        let mean = ctx.sample("mean", &normal(0.0, 10.0))?;
        let std = ctx.sample("std", &gamma(2.0, 1.0))?;

        // Independent observations
        for (i, &obs_value) in self.obs.iter().enumerate() {
            ctx.observe(format!("obs_{i}"), &normal(mean, std), obs_value)?;
        }

        Ok(())
    }
}

/// Hierarchical model where parameters appear in multiple roles.
struct HierarchicalModel {
    group_obs: Vec<f64>,
    individual_obs: Vec<Vec<f64>>,
}

impl Program<GradientContext> for HierarchicalModel {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        // Hyperpriors
        let mu_hyper = ctx.sample("mu_hyper", &normal(0.0, 10.0))?;
        let tau_hyper = ctx.sample("tau_hyper", &gamma(2.0, 1.0))?;
        let sigma_hyper = ctx.sample("sigma_hyper", &gamma(2.0, 1.0))?;

        // Group-level parameters (these have dual roles)
        let mut group_means = Vec::new();
        for i in 0..self.group_obs.len() {
            let group_mean = ctx.sample(format!("group_mean_{i}"), &normal(mu_hyper, tau_hyper))?;
            group_means.push(group_mean);

            // Group observation
            ctx.observe(
                format!("group_obs_{i}"),
                &normal(group_mean, sigma_hyper),
                self.group_obs[i],
            )?;
        }

        // Individual observations within groups
        for (group_idx, group_mean) in group_means.iter().enumerate() {
            for (ind_idx, &ind_obs) in self.individual_obs[group_idx].iter().enumerate() {
                ctx.observe(
                    format!("ind_obs_{group_idx}_{ind_idx}"),
                    &normal(*group_mean, sigma_hyper),
                    ind_obs,
                )?;
            }
        }

        Ok(())
    }
}

/// Mixed model with some parameters safe to batch and others not.
struct MixedBatchModel {
    safe_obs: Vec<f64>,
    hierarchical_obs: Vec<f64>,
}

impl Program<GradientContext> for MixedBatchModel {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        // Safe parameters (only used as distribution parameters)
        let safe_mean = ctx.sample("safe_mean", &normal(0.0, 10.0))?;
        let safe_std = ctx.sample("safe_std", &gamma(2.0, 1.0))?;

        // Safe observations (can be batched)
        for (i, &obs) in self.safe_obs.iter().enumerate() {
            ctx.observe(format!("safe_obs_{i}"), &normal(safe_mean, safe_std), obs)?;
        }

        // Hierarchical part (dual-role parameter)
        let dual_param = ctx.sample("dual_param", &normal(safe_mean, safe_std))?;

        // Observations using dual_param (should NOT be batched with above)
        for (i, &obs) in self.hierarchical_obs.iter().enumerate() {
            ctx.observe(format!("hier_obs_{i}"), &normal(dual_param, safe_std), obs)?;
        }

        Ok(())
    }
}

#[test]
fn test_independent_observations_batch_safely() {
    let model = IndependentObservations {
        obs: vec![1.0, 1.5, 2.0, 2.5, 3.0],
    };

    // Test with batch operations enabled
    let forward_config = CompilerConfig::forward();
    let reverse_config = CompilerConfig::default();

    let forward = GradientComputer::new(&model, 2, forward_config).expect("Forward should compile");

    let reverse = GradientComputer::new(&model, 2, reverse_config).expect("Reverse should compile");

    let params = vec![1.5, 1.0]; // mean, std

    let forward_result = forward.compute(&params).expect("Forward should compute");
    let reverse_result = reverse.compute(&params).expect("Reverse should compute");

    // Log probabilities should match
    assert_relative_eq!(forward_result.log_prob, reverse_result.log_prob, epsilon = 1e-5);

    // Gradients should match
    for i in 0..2 {
        assert_relative_eq!(forward_result.gradients[i], reverse_result.gradients[i], epsilon = 1e-5);
    }
}

#[test]
fn test_hierarchical_model_safety() {
    let model = HierarchicalModel {
        group_obs: vec![1.0, 2.0],
        individual_obs: vec![vec![0.8, 1.2], vec![1.8, 2.2]],
    };

    // Test with batch operations enabled
    let forward_config = CompilerConfig::forward();
    let reverse_config = CompilerConfig::default();

    let forward = GradientComputer::new(&model, 5, forward_config).expect("Forward should compile");

    let reverse = GradientComputer::new(&model, 5, reverse_config).expect("Reverse should compile");

    let params = vec![
        0.0, // mu_hyper
        1.0, // tau_hyper
        1.0, // sigma_hyper
        1.0, // group_mean_0
        2.0, // group_mean_1
    ];

    let forward_result = forward.compute(&params).expect("Forward should compute");
    let reverse_result = reverse.compute(&params).expect("Reverse should compute");

    println!("\n=== Hierarchical Model Test ===");
    println!("Forward log_prob: {}", forward_result.log_prob);
    println!("Reverse log_prob: {}", reverse_result.log_prob);

    // Log probabilities should match
    assert_relative_eq!(forward_result.log_prob, reverse_result.log_prob, epsilon = 1e-5);

    // Gradients should match (no sign errors!)
    let param_names = ["mu_hyper", "tau_hyper", "sigma_hyper", "group_mean_0", "group_mean_1"];
    #[allow(clippy::needless_range_loop)] // Need index for both gradients and names
    for i in 0..5 {
        println!(
            "Gradient[{}] ({}): forward = {:.10}, reverse = {:.10}",
            i, param_names[i], forward_result.gradients[i], reverse_result.gradients[i]
        );

        // Check for sign errors
        let same_magnitude = (forward_result.gradients[i].abs() - reverse_result.gradients[i].abs()).abs() < 1e-6;
        let opposite_signs = forward_result.gradients[i].signum() != reverse_result.gradients[i].signum();

        assert!(
            !(same_magnitude && opposite_signs && forward_result.gradients[i].abs() > 1e-10),
            "Sign error detected for parameter {}: forward = {}, reverse = {}",
            param_names[i],
            forward_result.gradients[i],
            reverse_result.gradients[i]
        );

        assert_relative_eq!(forward_result.gradients[i], reverse_result.gradients[i], epsilon = 1e-3);
    }

    println!("✓ Hierarchical model test passed - no sign errors!");
}

#[test]
fn test_mixed_batch_model() {
    let model = MixedBatchModel {
        safe_obs: vec![1.0, 1.5, 2.0],
        hierarchical_obs: vec![2.5, 3.0],
    };

    // Test with batch operations enabled
    let forward_config = CompilerConfig::forward();
    let reverse_config = CompilerConfig::default();

    let forward = GradientComputer::new(&model, 3, forward_config).expect("Forward should compile");

    let reverse = GradientComputer::new(&model, 3, reverse_config).expect("Reverse should compile");

    let params = vec![
        1.5, // safe_mean
        1.0, // safe_std
        2.0, // dual_param
    ];

    let forward_result = forward.compute(&params).expect("Forward should compute");
    let reverse_result = reverse.compute(&params).expect("Reverse should compute");

    println!("\n=== Mixed Batch Model Test ===");
    println!("Forward log_prob: {}", forward_result.log_prob);
    println!("Reverse log_prob: {}", reverse_result.log_prob);

    // Log probabilities should match
    assert_relative_eq!(forward_result.log_prob, reverse_result.log_prob, epsilon = 1e-5);

    // Gradients should match
    let param_names = ["safe_mean", "safe_std", "dual_param"];
    #[allow(clippy::needless_range_loop)] // Need index for both gradients and names
    for i in 0..3 {
        println!(
            "Gradient[{}] ({}): forward = {:.10}, reverse = {:.10}",
            i, param_names[i], forward_result.gradients[i], reverse_result.gradients[i]
        );

        assert_relative_eq!(forward_result.gradients[i], reverse_result.gradients[i], epsilon = 1e-3);
    }

    println!("✓ Mixed batch model test passed!");
}

#[test]
fn test_minimal_dual_role() {
    /// Minimal test case for dual-role parameter
    struct MinimalDualRole;

    impl Program<GradientContext> for MinimalDualRole {
        type Output = ();

        fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
            // mu appears as observation in one distribution
            let mu = ctx.sample("mu", &normal(1.0, 1.0))?;

            // mu appears as parameter in another distribution
            ctx.observe("obs", &normal(mu, 1.0), 1.5)?;

            Ok(())
        }
    }

    let model = MinimalDualRole;

    // Test with batch operations enabled
    let forward_config = CompilerConfig::forward();
    let reverse_config = CompilerConfig::default();

    let forward = GradientComputer::new(&model, 1, forward_config).expect("Forward should compile");

    let reverse = GradientComputer::new(&model, 1, reverse_config).expect("Reverse should compile");

    let params = vec![1.25]; // mu value

    let forward_result = forward.compute(&params).expect("Forward should compute");
    let reverse_result = reverse.compute(&params).expect("Reverse should compute");

    println!("\n=== Minimal Dual Role Test ===");
    println!("Parameter mu = 1.25");
    println!("Log probabilities:");
    println!("  Forward: {}", forward_result.log_prob);
    println!("  Reverse: {}", reverse_result.log_prob);
    println!("Gradients w.r.t. mu:");
    println!("  Forward: {}", forward_result.gradients[0]);
    println!("  Reverse: {}", reverse_result.gradients[0]);

    // Check for sign error
    let same_magnitude = (forward_result.gradients[0].abs() - reverse_result.gradients[0].abs()).abs() < 1e-6;
    let opposite_signs = forward_result.gradients[0].signum() != reverse_result.gradients[0].signum();

    assert!(
        !(same_magnitude && opposite_signs && forward_result.gradients[0].abs() > 1e-10),
        "Sign error detected in minimal dual role test!"
    );

    assert_relative_eq!(forward_result.gradients[0], reverse_result.gradients[0], epsilon = 1e-6);

    println!("✓ Minimal dual role test passed!");
}
