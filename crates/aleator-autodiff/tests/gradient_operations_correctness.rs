//! Tests for gradient operations with correct expectations.
//!
//! These tests verify gradient computation for probabilistic models,
//! where every sample contributes to the log probability.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_autodiff::api::distributions::normal;
use aleator_autodiff::api::values::TrackedValue;
use aleator_autodiff::{CompilerConfig, GradientComputer, GradientContext};
use aleator_model::{ContextError, Program};
use approx::assert_relative_eq;

const TOLERANCE: f64 = 1e-10;

/// Model: x ~ Normal(0,1), y ~ Normal(x, 1), observe y = 2.0
#[derive(Clone)]
struct ChainedNormal;

impl Program<GradientContext> for ChainedNormal {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        let x = ctx.sample("x", &normal(0.0, 1.0))?;
        let y = ctx.sample("y", &normal(x, 1.0))?;
        ctx.observe("obs", &normal(y, 1.0), 2.0)?;
        Ok(y)
    }
}

#[test]
fn test_chained_normal_gradients() {
    let model = ChainedNormal;
    let params = vec![0.5, 1.0]; // x=0.5, y=1.0

    // Log prob = log p(x) + log p(y|x) + log p(obs|y)
    // = -0.5*x² + -0.5*(y-x)² + -0.5*(2-y)²
    // ∂/∂x = -x + (y-x) = -0.5 + 0.5 = 0.0
    // ∂/∂y = -(y-x) + (2-y) = -0.5 + 1.0 = 0.5

    let forward = GradientComputer::new(&model, 2, CompilerConfig::forward()).expect("Forward compilation failed");
    let reverse = GradientComputer::new(&model, 2, CompilerConfig::balanced()).expect("Reverse compilation failed");

    let fwd_result = forward.compute(&params).expect("Forward computation failed");
    let rev_result = reverse.compute(&params).expect("Reverse computation failed");

    // Check that forward and reverse match
    for i in 0..2 {
        assert_relative_eq!(fwd_result.gradients[i], rev_result.gradients[i], epsilon = TOLERANCE);
    }

    // Verify specific values
    assert_relative_eq!(fwd_result.gradients[0], 0.0, epsilon = TOLERANCE);
    assert_relative_eq!(fwd_result.gradients[1], 0.5, epsilon = TOLERANCE);
}

/// Hierarchical model with shared parameter
#[derive(Clone)]
struct HierarchicalShared;

impl Program<GradientContext> for HierarchicalShared {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        let mu = ctx.sample("mu", &normal(0.0, 1.0))?;
        let x1 = ctx.sample("x1", &normal(mu, 1.0))?;
        let x2 = ctx.sample("x2", &normal(mu, 1.0))?;

        let sum = x1 + x2;
        ctx.observe("obs", &normal(sum, 1.0), 3.0)?;
        Ok(sum)
    }
}

#[test]
fn test_hierarchical_shared_gradients() {
    let model = HierarchicalShared;
    let params = vec![0.5, 1.0, 1.5]; // mu=0.5, x1=1.0, x2=1.5

    let forward = GradientComputer::new(&model, 3, CompilerConfig::forward()).expect("Forward compilation failed");
    let reverse = GradientComputer::new(&model, 3, CompilerConfig::balanced()).expect("Reverse compilation failed");

    let fwd_result = forward.compute(&params).expect("Forward computation failed");
    let rev_result = reverse.compute(&params).expect("Reverse computation failed");

    // Verify forward and reverse match
    for i in 0..3 {
        assert_relative_eq!(fwd_result.gradients[i], rev_result.gradients[i], epsilon = TOLERANCE);
    }
}

/// Test with different optimization levels
#[derive(Clone)]
struct OptimizationTest;

impl Program<GradientContext> for OptimizationTest {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        let a = ctx.sample("a", &normal(0.0, 1.0))?;
        let b = ctx.sample("b", &normal(0.0, 1.0))?;

        // Create shared computation
        let shared = a + b;

        let x = ctx.sample("x", &normal(shared, 1.0))?;
        let y = ctx.sample("y", &normal(shared, 1.0))?;

        ctx.observe("obs", &normal(x + y, 1.0), 5.0)?;
        Ok(x + y)
    }
}

#[test]
fn test_optimization_consistency() {
    let model = OptimizationTest;
    let params = vec![0.5, -0.5, 2.0, 3.0];

    let configs = vec![
        ("debug", CompilerConfig::debug()),
        ("safe", CompilerConfig::safe()),
        ("balanced", CompilerConfig::balanced()),
        ("forward", CompilerConfig::forward()),
        ("fast", CompilerConfig::fast()),
    ];

    let baseline = GradientComputer::new(&model, 4, CompilerConfig::debug()).expect("Baseline compilation failed");
    let baseline_result = baseline.compute(&params).expect("Baseline computation failed");

    for (name, config) in configs {
        let computer =
            GradientComputer::new(&model, 4, config).unwrap_or_else(|e| panic!("{name} compilation failed: {e}"));
        let result = computer
            .compute(&params)
            .unwrap_or_else(|e| panic!("{name} computation failed: {e}"));

        for i in 0..4 {
            assert_relative_eq!(
                result.gradients[i],
                baseline_result.gradients[i],
                epsilon = TOLERANCE,
                max_relative = TOLERANCE
            );
            // Additional check for debugging failures
            let diff = (result.gradients[i] - baseline_result.gradients[i]).abs();
            assert!(
                diff < TOLERANCE,
                "{} config gradient mismatch at index {}: {} vs {}",
                name,
                i,
                result.gradients[i],
                baseline_result.gradients[i]
            );
        }
    }
}
