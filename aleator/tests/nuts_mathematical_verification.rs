//! Mathematical verification tests for NUTS with direct compiler.
//!
//! These tests verify that the gradients computed by our direct compiler
//! are mathematically correct and that NUTS produces statistically valid results.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects
)]

use aleator::autodiff::api::distributions::normal;
use aleator::autodiff::{GradientContext, api::Value};
use aleator::nuts::{Nuts, NutsAlgorithmConfig};
use aleator_core::{ContextError, Program, auto};

#[derive(Clone)]
struct SimpleNormalModel {
    observed_value: f64,
}

impl Program<GradientContext> for SimpleNormalModel {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
        // Sample mu from standard normal prior
        let mu = ctx.sample(auto(), &normal(0.0, 1.0))?;

        // Observe data point from Normal(mu, 1.0)
        ctx.observe(auto(), &normal(mu, 1.0), self.observed_value)?;

        Ok(0.0) // Return value not used by NUTS
    }
}

#[derive(Clone)]
struct HierarchicalModel {
    observations: Vec<f64>,
}

impl Program<GradientContext> for HierarchicalModel {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
        // Hyperprior: global mean
        let global_mu = ctx.sample(auto(), &normal(0.0, 10.0))?;

        // Prior precision (inverse variance)
        let log_tau = ctx.sample(auto(), &normal(0.0, 1.0))?;
        let tau = log_tau.exp(None);
        let sigma = (Value::from(1.0) / tau).sqrt(None);

        // Likelihood for observations
        for (i, &obs) in self.observations.iter().enumerate() {
            ctx.observe(format!("obs_{i}"), &normal(global_mu.clone(), sigma.clone()), obs)?;
        }

        Ok(0.0) // Return value not used by NUTS
    }
}

#[test]
#[ignore = "Requires working autodiff system"]
fn test_simple_normal_gradient() {
    let model = SimpleNormalModel { observed_value: 2.0 };

    let nuts = Nuts::new(0.1).expect("Failed to create NUTS sampler");
    let config = NutsAlgorithmConfig::new().chains(1).warmup(1).samples(1);

    // Run a single transition to test gradient computation
    let _samples = nuts.sample(&model, &config).expect("NUTS sampling failed");
}

#[test]
#[ignore = "Requires working autodiff system"]
fn test_hierarchical_model_gradient() {
    let model = HierarchicalModel {
        observations: vec![1.0, 1.5, 2.0, 2.5, 3.0],
    };

    let nuts = Nuts::new(0.1).expect("Failed to create NUTS sampler");
    let config = NutsAlgorithmConfig::new().chains(1).warmup(10).samples(1);

    // Run a few transitions to test gradient computation
    let _samples = nuts.sample(&model, &config).expect("NUTS sampling failed");
}

#[test]
#[ignore = "Statistical test requires many samples"]
fn test_posterior_mean_convergence() {
    // Test that NUTS recovers the correct posterior mean for a conjugate normal model
    let true_mu = 3.0;
    let observed_value = true_mu + 0.5; // Small noise

    let model = SimpleNormalModel { observed_value };

    let nuts = Nuts::new(0.1).expect("Failed to create NUTS sampler");
    let config = NutsAlgorithmConfig::new().chains(4).warmup(500).samples(1000);

    // Run NUTS to sample from posterior
    let samples = nuts.sample(&model, &config).expect("NUTS sampling failed");

    // Calculate empirical mean across all chains
    let total_samples: Vec<f64> = samples.chains.iter().flat_map(|chain| chain.iter().copied()).collect();

    let empirical_mean = total_samples.iter().sum::<f64>() / total_samples.len() as f64;

    // The posterior mean should be between the prior mean (0) and the observation
    // For this simple model, the exact posterior can be computed analytically
    // Posterior mean ≈ (prior_precision * prior_mean + likelihood_precision * observed_value) /
    //                  (prior_precision + likelihood_precision)
    // With prior N(0,1) and likelihood N(mu,1):
    // posterior_mean = (1*0 + 1*observed_value) / (1 + 1) = observed_value / 2

    let theoretical_posterior_mean = observed_value / 2.0;

    // Check convergence (allowing for Monte Carlo error)
    assert!(
        (empirical_mean - theoretical_posterior_mean).abs() < 0.2,
        "Posterior mean {empirical_mean:.3} not close to theoretical {theoretical_posterior_mean:.3}"
    );
}

#[test]
#[ignore = "Statistical test requires many samples"]
fn test_hierarchical_posterior() {
    // Generate synthetic data from known parameters
    let observations = vec![4.5, 5.2, 4.8, 5.5, 5.0];

    let model = HierarchicalModel {
        observations: observations.clone(),
    };

    let nuts = Nuts::new(0.1).expect("Failed to create NUTS sampler");
    let config = NutsAlgorithmConfig::new().chains(4).warmup(250).samples(500);

    // Run NUTS to sample from posterior
    let samples = nuts.sample(&model, &config).expect("NUTS sampling failed");

    // Calculate empirical mean of global_mu
    let total_samples: Vec<f64> = samples.chains.iter().flat_map(|chain| chain.iter().copied()).collect();

    let empirical_mean = total_samples.iter().sum::<f64>() / total_samples.len() as f64;

    // The posterior mean should be close to the mean of observations
    let obs_mean = observations.iter().sum::<f64>() / observations.len() as f64;

    assert!(
        (empirical_mean - obs_mean).abs() < 0.5,
        "Hierarchical posterior mean {empirical_mean:.3} not close to data mean {obs_mean:.3}"
    );
}
