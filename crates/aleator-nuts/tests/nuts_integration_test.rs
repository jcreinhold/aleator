//! Phase 5: NUTS Integration Tests
//!
//! These tests verify the complete end-to-end integration of the autodiff compiler
//! with the NUTS sampler:
//! - Models can be compiled and sampled
//! - Posterior distributions are correct
//! - Hamiltonian dynamics are preserved
//! - Chain convergence is achieved

use aleator_autodiff::api::Value;
use aleator_autodiff::{GradientContext, api::distributions::normal};
use aleator_core::{ContextError, Program};
use aleator_nuts::{NutsConfig, NutsSampler};

/// Simple Gaussian model for testing analytical posteriors
#[derive(Clone)]
struct GaussianModel {
    prior_mean: f64,
    prior_std: f64,
    obs_std: f64,
    observation: f64,
}

impl Program<GradientContext> for GaussianModel {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        let mu = ctx.sample("mu", &normal(self.prior_mean, self.prior_std))?;
        ctx.observe("obs", &normal(mu, self.obs_std), self.observation)?;
        Ok(())
    }
}

#[test]
fn test_nuts_gaussian_posterior() {
    // Gaussian conjugate posterior - we know the exact answer
    let prior_mean = 0.0;
    let prior_std = 1.0;
    let obs_std = 1.0;
    let observation = 2.0;

    let model = GaussianModel {
        prior_mean,
        prior_std,
        obs_std,
        observation,
    };

    // Analytical posterior
    let prior_precision = 1.0 / (prior_std * prior_std);
    let obs_precision = 1.0 / (obs_std * obs_std);
    let posterior_precision = prior_precision + obs_precision;
    let posterior_mean = (prior_precision * prior_mean + obs_precision * observation) / posterior_precision;
    let posterior_std = (1.0 / posterior_precision).sqrt();

    println!("Analytical posterior: N({:.4}, {:.4})", posterior_mean, posterior_std);

    // Run NUTS
    let config = NutsConfig {
        num_samples: 1000,
        warmup_steps: 500,
        max_tree_depth: 10,
        target_accept: 0.8,
        ..Default::default()
    };

    let mut sampler = NutsSampler::new(config);
    let result = sampler.sample(&model).expect("Sampling should succeed");

    // Check convergence
    assert!(result.samples.len() == 1000, "Should have correct number of samples");

    // Get posterior samples for mu
    let mu_samples: Vec<f64> = result.samples.iter().map(|s| s["mu"]).collect();

    // Compute empirical mean and std
    let empirical_mean = mu_samples.iter().sum::<f64>() / mu_samples.len() as f64;
    let empirical_var = mu_samples.iter().map(|x| (x - empirical_mean).powi(2)).sum::<f64>() / mu_samples.len() as f64;
    let empirical_std = empirical_var.sqrt();

    println!("Empirical posterior: N({:.4}, {:.4})", empirical_mean, empirical_std);

    // Check that empirical matches analytical (with MCMC error tolerance)
    assert!(
        (empirical_mean - posterior_mean).abs() < 0.1,
        "Posterior mean mismatch: empirical={}, analytical={}",
        empirical_mean,
        posterior_mean
    );

    assert!(
        (empirical_std - posterior_std).abs() < 0.1,
        "Posterior std mismatch: empirical={}, analytical={}",
        empirical_std,
        posterior_std
    );
}

#[test]
fn test_nuts_multiparameter_model() {
    // Linear regression model: y = a + b*x + noise
    #[derive(Clone)]
    struct LinearRegression {
        x_values: Vec<f64>,
        y_values: Vec<f64>,
    }

    impl Program<GradientContext> for LinearRegression {
        type Output = ();

        fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
            // Priors on coefficients
            let a = ctx.sample("intercept", &normal(0.0, 10.0))?;
            let b = ctx.sample("slope", &normal(0.0, 10.0))?;
            let sigma = ctx.sample("sigma", &aleator_autodiff::api::distributions::gamma(2.0, 2.0))?;

            // Likelihood
            for (i, (&x, &y)) in self.x_values.iter().zip(&self.y_values).enumerate() {
                let mean = a + b * Value::immediate(x);
                ctx.observe(format!("obs_{}", i), &normal(mean, sigma), y)?;
            }

            Ok(())
        }
    }

    // Generate synthetic data: y = 2 + 3*x + noise
    let x_values = vec![0.0, 1.0, 2.0, 3.0, 4.0];
    let y_values = vec![2.1, 5.2, 7.9, 11.1, 13.8]; // Roughly 2 + 3*x

    let model = LinearRegression { x_values, y_values };

    // Run NUTS
    let config = NutsConfig {
        num_samples: 500,
        warmup_steps: 500,
        max_tree_depth: 8,
        ..Default::default()
    };

    let mut sampler = NutsSampler::new(config);
    let result = sampler.sample(&model).expect("Sampling should succeed");

    // Check that we recovered reasonable parameters
    let intercept_samples: Vec<f64> = result.samples.iter().map(|s| s["intercept"]).collect();
    let slope_samples: Vec<f64> = result.samples.iter().map(|s| s["slope"]).collect();

    let mean_intercept = intercept_samples.iter().sum::<f64>() / intercept_samples.len() as f64;
    let mean_slope = slope_samples.iter().sum::<f64>() / slope_samples.len() as f64;

    println!("Estimated intercept: {:.2} (true: 2.0)", mean_intercept);
    println!("Estimated slope: {:.2} (true: 3.0)", mean_slope);

    // Check recovery (loose bounds due to small data)
    assert!(
        (mean_intercept - 2.0).abs() < 1.0,
        "Intercept not recovered: got {}",
        mean_intercept
    );
    assert!(
        (mean_slope - 3.0).abs() < 1.0,
        "Slope not recovered: got {}",
        mean_slope
    );
}

#[test]
fn test_nuts_convergence_diagnostics() {
    // Simple model to test convergence
    let model = GaussianModel {
        prior_mean: 0.0,
        prior_std: 1.0,
        obs_std: 0.5,
        observation: 1.0,
    };

    let config = NutsConfig {
        num_samples: 1000,
        warmup_steps: 1000,
        max_tree_depth: 10,
        ..Default::default()
    };

    let mut sampler = NutsSampler::new(config);
    let result = sampler.sample(&model).expect("Sampling should succeed");

    // Check diagnostics
    let diagnostics = &result.diagnostics;

    // Step size should be reasonable
    assert!(
        diagnostics.final_step_size > 0.0 && diagnostics.final_step_size < 10.0,
        "Step size should be reasonable: {}",
        diagnostics.final_step_size
    );

    // Acceptance rate should be near target (0.8)
    assert!(
        diagnostics.mean_accept_prob > 0.6 && diagnostics.mean_accept_prob < 0.95,
        "Acceptance rate should be reasonable: {}",
        diagnostics.mean_accept_prob
    );

    // Should not hit max tree depth too often
    assert!(
        diagnostics.num_max_treedepth < result.samples.len() / 10,
        "Should not hit max tree depth too often: {} out of {}",
        diagnostics.num_max_treedepth,
        result.samples.len()
    );

    // No divergences in well-specified model
    assert_eq!(
        diagnostics.num_divergences, 0,
        "Should have no divergences in well-specified model"
    );
}

#[test]
fn test_nuts_hierarchical_model() {
    // Hierarchical model with hyperpriors
    #[derive(Clone)]
    struct HierarchicalModel {
        observations: Vec<f64>,
    }

    impl Program<GradientContext> for HierarchicalModel {
        type Output = ();

        fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
            // Hyperprior on group mean
            let group_mean = ctx.sample("group_mean", &normal(0.0, 10.0))?;

            // Hyperprior on group variance
            let group_tau = ctx.sample("group_tau", &aleator_autodiff::api::distributions::gamma(2.0, 2.0))?;
            let group_std = (Value::immediate(1.0) / group_tau).sqrt(None);

            // Individual effects
            let mut effects = vec![];
            for i in 0..self.observations.len() {
                let effect = ctx.sample(format!("effect_{}", i), &normal(group_mean, group_std))?;
                effects.push(effect);
            }

            // Observations
            for (i, (&obs, effect)) in self.observations.iter().zip(&effects).enumerate() {
                ctx.observe(format!("obs_{}", i), &normal(*effect, 1.0), obs)?;
            }

            Ok(())
        }
    }

    // Observations from groups with similar means
    let observations = vec![1.2, 0.8, 1.5, 0.9, 1.1];
    let model = HierarchicalModel { observations };

    let config = NutsConfig {
        num_samples: 500,
        warmup_steps: 1000,
        max_tree_depth: 10,
        ..Default::default()
    };

    let mut sampler = NutsSampler::new(config);
    let result = sampler.sample(&model).expect("Sampling should succeed");

    // Check that group mean is recovered
    let group_mean_samples: Vec<f64> = result.samples.iter().map(|s| s["group_mean"]).collect();

    let mean_group_mean = group_mean_samples.iter().sum::<f64>() / group_mean_samples.len() as f64;

    // Should be near the empirical mean of observations
    let empirical_mean = observations.iter().sum::<f64>() / observations.len() as f64;

    println!("Estimated group mean: {:.2}", mean_group_mean);
    println!("Empirical mean: {:.2}", empirical_mean);

    assert!(
        (mean_group_mean - empirical_mean).abs() < 0.5,
        "Group mean not recovered: got {}, expected near {}",
        mean_group_mean,
        empirical_mean
    );
}

#[test]
fn test_nuts_with_constraints() {
    // Model with different parameter constraints
    #[derive(Clone)]
    struct ConstrainedModel;

    impl Program<GradientContext> for ConstrainedModel {
        type Output = ();

        fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
            // Positive parameter (log transform)
            let scale = ctx.sample("scale", &aleator_autodiff::api::distributions::gamma(2.0, 2.0))?;

            // Unconstrained parameter
            let location = ctx.sample("location", &normal(0.0, 1.0))?;

            // Generate some data
            ctx.observe("obs1", &normal(location, scale), 0.5)?;
            ctx.observe("obs2", &normal(location, scale), -0.3)?;
            ctx.observe("obs3", &normal(location, scale), 0.8)?;

            Ok(())
        }
    }

    let model = ConstrainedModel;

    let config = NutsConfig {
        num_samples: 500,
        warmup_steps: 500,
        ..Default::default()
    };

    let mut sampler = NutsSampler::new(config);
    let result = sampler.sample(&model).expect("Sampling should succeed");

    // Verify scale is always positive
    let scale_samples: Vec<f64> = result.samples.iter().map(|s| s["scale"]).collect();

    for &scale in &scale_samples {
        assert!(scale > 0.0, "Scale parameter should always be positive");
    }

    // Check reasonable values
    let mean_scale = scale_samples.iter().sum::<f64>() / scale_samples.len() as f64;
    assert!(
        mean_scale > 0.1 && mean_scale < 10.0,
        "Scale should be reasonable: {}",
        mean_scale
    );
}

#[test]
fn test_nuts_hamiltonian_preservation() {
    // Simple model for testing Hamiltonian dynamics
    let model = GaussianModel {
        prior_mean: 0.0,
        prior_std: 1.0,
        obs_std: 1.0,
        observation: 0.0,
    };

    let config = NutsConfig {
        num_samples: 100,
        warmup_steps: 100,
        max_tree_depth: 5,
        ..Default::default()
    };

    let mut sampler = NutsSampler::new(config);
    let result = sampler.sample(&model).expect("Sampling should succeed");

    // Check that energy is approximately preserved (via acceptance rate)
    // If Hamiltonian dynamics are working, we should have decent acceptance
    assert!(
        result.diagnostics.mean_accept_prob > 0.5,
        "Hamiltonian dynamics should preserve energy reasonably well: accept_prob={}",
        result.diagnostics.mean_accept_prob
    );

    // Check that we're exploring (not stuck)
    let mu_samples: Vec<f64> = result.samples.iter().map(|s| s["mu"]).collect();

    let variance = {
        let mean = mu_samples.iter().sum::<f64>() / mu_samples.len() as f64;
        mu_samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / mu_samples.len() as f64
    };

    assert!(
        variance > 0.1,
        "Should be exploring parameter space: variance={}",
        variance
    );
}
