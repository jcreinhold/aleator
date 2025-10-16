//! Test that constrained samples are returned correctly from NUTS.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::unwrap_used)]

use aleator_autodiff::{
    GradientContext,
    api::{
        distributions::{beta, normal},
        values::TrackedValue,
    },
};
use aleator_core::{ContextError, Program};
use aleator_linalg::ParameterVector;
use aleator_nuts::{NUTSAutodiffAdapter, NutsConfig, NutsSampler};

/// Simple Beta model - parameter should be in [0,1]
#[derive(Clone)]
struct BetaModel;

impl Program<GradientContext> for BetaModel {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        // Sample from Beta(2,2) - should be in [0,1]
        let theta = ctx.sample("theta", &beta(2.0, 2.0))?;

        // Some observation to give the model meaning
        ctx.observe("obs", &normal(theta, 0.1), 0.5)?;

        Ok(theta)
    }
}

#[test]
fn test_beta_constrained_samples() {
    // Create model and adapter
    let model = BetaModel;
    let adapter = NUTSAutodiffAdapter::new(model, 1).expect("Failed to create adapter");

    // Create NUTS sampler
    let mut sampler = NutsSampler::new(1, NutsConfig::default().with_seed(0)).expect("Failed to create sampler");

    // Run sampling with a small number of samples
    let initial = ParameterVector::zeros(1);
    let results = sampler.run(initial, 10, 20, &adapter).expect("Failed to run NUTS");

    // Check unconstrained samples (can be any real number)
    assert_eq!(results.samples.len(), 20, "Should have 20 unconstrained samples");

    // Check constrained samples (should all be in [0,1])
    assert_eq!(
        results.constrained_samples.len(),
        20,
        "Should have 20 constrained samples"
    );

    for (i, constrained) in results.constrained_samples.iter().enumerate() {
        let value = constrained[0];
        assert!(
            (0.0..=1.0).contains(&value),
            "Constrained sample {i} = {value} should be in [0,1]"
        );
    }

    println!(
        "✓ All {} constrained samples are in [0,1]",
        results.constrained_samples.len()
    );
}

/// Test with Gamma distribution - parameter should be positive
#[derive(Clone)]
struct GammaModel;

impl Program<GradientContext> for GammaModel {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        use aleator_autodiff::api::distributions::gamma;

        // Sample from Gamma(2,1) - should be positive
        let rate = ctx.sample("rate", &gamma(2.0, 1.0))?;

        // Some observation
        ctx.observe("obs", &normal(rate, 0.1), 1.5)?;

        Ok(rate)
    }
}

#[test]
fn test_gamma_constrained_samples() {
    // Create model and adapter
    let model = GammaModel;
    let adapter = NUTSAutodiffAdapter::new(model, 1).expect("Failed to create adapter");

    // Create NUTS sampler
    let mut sampler = NutsSampler::new(1, NutsConfig::default().with_seed(1)).expect("Failed to create sampler");

    // Run sampling
    let initial = ParameterVector::zeros(1);
    let results = sampler.run(initial, 10, 20, &adapter).expect("Failed to run NUTS");

    // Check constrained samples (should all be positive)
    assert_eq!(
        results.constrained_samples.len(),
        20,
        "Should have 20 constrained samples"
    );

    for (i, constrained) in results.constrained_samples.iter().enumerate() {
        let value = constrained[0];
        assert!(value > 0.0, "Constrained sample {i} = {value} should be positive");
    }

    println!(
        "✓ All {} constrained samples are positive",
        results.constrained_samples.len()
    );
}
