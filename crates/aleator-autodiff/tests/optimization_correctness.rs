//! Comprehensive tests for optimization correctness.
//!
//! These tests ensure that all optimization levels produce identical gradients,
//! which is a fundamental requirement for correctness.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::many_single_char_names)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_autodiff::api::distributions::normal;
use aleator_autodiff::api::values::TrackedValue;
use aleator_autodiff::{CompilerConfig, GradientComputer, GradientContext};
use aleator_model::{ContextError, Program};

/// Test model with various mathematical operations
#[derive(Clone)]
struct MathModel;

impl Program<GradientContext> for MathModel {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        let x = ctx.sample("x", &normal(0.0, 1.0))?;
        let y = ctx.sample("y", &normal(0.0, 1.0))?;

        // Various operations
        let sum = x + y;
        let prod = x * y;
        let div = x / (y + TrackedValue::from(1.0)); // Avoid division by zero

        let result = sum + prod + div;
        ctx.observe("obs", &normal(result, 1.0), 2.0)?;

        Ok(result)
    }
}

/// Hierarchical model that triggered the original CSE bug
#[derive(Clone)]
struct HierarchicalModel {
    n_groups: usize,
}

impl Program<GradientContext> for HierarchicalModel {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        let mu_global = ctx.sample("mu_global", &normal(0.0, 1.0))?;
        let log_tau = ctx.sample("log_tau", &normal(0.0, 1.0))?;
        let tau = log_tau.exp();

        let mut total_effect = TrackedValue::from(0.0);

        for i in 0..self.n_groups {
            let group_effect = ctx.sample(("group", i), &normal(mu_global, TrackedValue::from(1.0) / tau))?;
            total_effect = total_effect + group_effect;
        }

        ctx.observe("total_obs", &normal(total_effect, 1.0), 5.0)?;
        Ok(total_effect)
    }
}

/// Model with shared intermediate computations
#[derive(Clone)]
struct SharedComputationModel;

impl Program<GradientContext> for SharedComputationModel {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        let a = ctx.sample("a", &normal(0.0, 1.0))?;
        let b = ctx.sample("b", &normal(0.0, 1.0))?;

        // Shared computation: a + b appears multiple times
        let shared = a + b;

        let x = ctx.sample("x", &normal(shared, 1.0))?;
        let y = ctx.sample("y", &normal(shared, 1.0))?;
        let z = ctx.sample("z", &normal(shared, 1.0))?;

        let result = x + y + z;
        ctx.observe("obs", &normal(result, 1.0), 3.0)?;

        Ok(result)
    }
}

fn test_gradient_equivalence<M: Program<GradientContext> + Clone + 'static>(
    model: &M,
    params: &[f64],
    tolerance: f64,
    name: &str,
) {
    let n_params = params.len();

    // Test all optimization configurations
    let configs = vec![
        ("debug", CompilerConfig::debug()),
        ("safe", CompilerConfig::safe()),
        ("balanced", CompilerConfig::balanced()),
        ("forward", CompilerConfig::forward()),
        ("fast", CompilerConfig::fast()),
    ];

    // Compute gradients with debug config (no optimizations) as baseline
    let baseline =
        GradientComputer::new(model, n_params, CompilerConfig::debug()).expect("Baseline compilation failed");
    let baseline_result = baseline.compute(params).expect("Baseline computation failed");

    println!("\n{} - Baseline gradients: {:?}", name, baseline_result.gradients);

    // Test each configuration
    for (config_name, config) in configs {
        let compiler = GradientComputer::new(model, n_params, config)
            .unwrap_or_else(|e| panic!("{name} compilation with {config_name} config failed: {e}"));

        let result = compiler
            .compute(params)
            .unwrap_or_else(|e| panic!("{name} computation with {config_name} config failed: {e}"));

        // Check gradients match baseline
        for i in 0..n_params {
            let diff = (result.gradients[i] - baseline_result.gradients[i]).abs();
            assert!(
                diff <= tolerance,
                "{} with {} config: Gradient mismatch at index {}: {} vs {} (diff: {})",
                name,
                config_name,
                i,
                result.gradients[i],
                baseline_result.gradients[i],
                diff
            );
        }

        println!("  ✓ {config_name} config matches baseline");
    }
}

#[test]
fn test_math_model_optimization_correctness() {
    let model = MathModel;
    let params = vec![1.0, -0.5];
    test_gradient_equivalence(&model, &params, 1e-10, "MathModel");
}

#[test]
fn test_hierarchical_model_optimization_correctness() {
    let model = HierarchicalModel { n_groups: 3 };
    let params = vec![0.0, 0.0, 0.1, -0.1, 0.05];
    test_gradient_equivalence(&model, &params, 1e-10, "HierarchicalModel");
}

#[test]
fn test_shared_computation_optimization_correctness() {
    let model = SharedComputationModel;
    let params = vec![0.5, -0.5, 1.0, -1.0, 0.0];
    test_gradient_equivalence(&model, &params, 1e-10, "SharedComputationModel");
}

#[test]
fn test_extreme_values() {
    let model = MathModel;

    // Test with very small values
    let small_params = vec![1e-10, 1e-10];
    test_gradient_equivalence(&model, &small_params, 1e-8, "MathModel (small values)");

    // Test with large values
    let large_params = vec![100.0, -100.0];
    test_gradient_equivalence(&model, &large_params, 1e-6, "MathModel (large values)");
}

#[test]
fn test_forward_reverse_equivalence() {
    let model = HierarchicalModel { n_groups: 3 };
    let params = vec![0.0, 0.0, 0.1, -0.1, 0.05];

    // Compare forward and reverse mode directly
    let forward = GradientComputer::new(&model, 5, CompilerConfig::forward()).expect("Forward compilation failed");
    let reverse = GradientComputer::new(&model, 5, CompilerConfig::balanced()).expect("Reverse compilation failed");

    let forward_result = forward.compute(&params).expect("Forward computation failed");
    let reverse_result = reverse.compute(&params).expect("Reverse computation failed");

    println!("\nForward vs Reverse mode comparison:");
    println!("  Forward: {:?}", forward_result.gradients);
    println!("  Reverse: {:?}", reverse_result.gradients);

    for i in 0..5 {
        let diff = (forward_result.gradients[i] - reverse_result.gradients[i]).abs();
        assert!(
            diff < 1e-10,
            "Forward/Reverse mismatch at index {}: {} vs {} (diff: {})",
            i,
            forward_result.gradients[i],
            reverse_result.gradients[i],
            diff
        );
    }

    println!("  ✓ Forward and reverse modes match perfectly");
}
