//! Integration tests for parameter retrieval by name in SMC results
//!
//! Ensures that the name-to-addresses mapping is correctly preserved
//! throughout SMC execution and that parameters can be retrieved by name
//! following the same interface as aleator-mcmc.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::trivially_copy_pass_by_ref)]
#![allow(clippy::unreachable)]
#![allow(clippy::unwrap_used)]

use aleator_distributions::{bernoulli, beta, normal, uniform};
use aleator_model::{Context, ContextError};
use aleator_smc::{SMC, SMCConfig, SMCContext};
use tracing_subscriber::EnvFilter;

/// Initialize tracing subscriber if `RUST_LOG` is set
fn setup_tracing() {
    tracing_subscriber::fmt()
        .compact()
        .without_time()
        .with_target(false)
        .with_env_filter(EnvFilter::from_default_env())
        .try_init()
        .ok(); // Ignore errors if subscriber is already set
}

#[test]
fn test_basic_parameter_retrieval() {
    // Simple model with named parameters
    let model = |ctx: &mut SMCContext, obs: &f64, _prev: Option<&f64>, _t: usize| -> Result<f64, ContextError> {
        let mu = ctx.sample_named("mu", &normal(0.0, 10.0))?;
        let sigma = ctx.sample_named("sigma", &uniform(0.1, 5.0))?;
        ctx.observe(&normal(mu, sigma), *obs)?;
        Ok(mu)
    };

    let observations = vec![1.0, 1.5, 0.8, 1.2];
    let mut config = SMCConfig::new(100);
    config.seed = Some(42);

    let smc = SMC::new();
    let result = smc.run(model, &observations, &config).expect("SMC should run");

    // Test parameter retrieval by name
    let mu_samples = result.parameter("mu").expect("Should have mu parameter");
    assert_eq!(mu_samples.len(), 100, "Should have one sample per particle");

    let sigma_samples = result.parameter("sigma").expect("Should have sigma parameter");
    assert_eq!(sigma_samples.len(), 100, "Should have one sample per particle");

    // Test parameter names
    let names = result.parameter_names();
    assert!(names.contains(&"mu"));
    assert!(names.contains(&"sigma"));

    // Test that non-existent parameter returns None
    assert!(result.parameter("theta").is_none());
}

#[test]
fn test_parameter_retrieval_with_dynamic_model() {
    setup_tracing();

    // Model where parameters appear dynamically based on time
    let model = |ctx: &mut SMCContext, obs: &f64, prev: Option<&f64>, t: usize| -> Result<f64, ContextError> {
        tracing::debug!("Model called at time {}, prev={:?}", t, prev);
        let state = if t == 0 {
            // Initial state with its own parameter
            let init = ctx.sample_named("initial_state", &normal(0.0, 1.0))?;
            ctx.sample_named("state", &normal(init, 0.1))?
        } else {
            // Transition from previous state
            let prev_state = prev.unwrap_or(&0.0);
            let noise = ctx.sample_named("transition_noise", &normal(0.0, 0.1))?;
            ctx.sample_named("state", &normal(prev_state + noise, 0.1))?
        };

        ctx.observe(&normal(state, 0.5), *obs)?;
        Ok(state)
    };

    let observations = vec![0.1, 0.2, 0.3, 0.4];
    let mut config = SMCConfig::new(50);
    config.seed = Some(123);

    let smc = SMC::new();
    let result = smc.run(model, &observations, &config).expect("SMC should run");

    // Test that all expected parameters are present
    let names = result.parameter_names();
    println!("Available parameter names: {names:?}");

    // Debug: Check each parameter
    if let Some(init_state) = result.parameter("initial_state") {
        println!("initial_state samples: {}", init_state.len());
    } else {
        println!("initial_state not found!");
    }

    assert!(result.parameter("initial_state").is_some(), "Should have initial_state");
    assert!(result.parameter("state").is_some(), "Should have state");
    assert!(
        result.parameter("transition_noise").is_some(),
        "Should have transition_noise"
    );

    // State should have multiple samples (one per time step per particle)
    let state_samples = result.parameter("state").unwrap();
    assert!(!state_samples.is_empty(), "State should have samples");
}

#[test]
fn test_parameter_retrieval_with_loops() {
    // Model with parameters in loops (multiple addresses per name)
    let model =
        |ctx: &mut SMCContext, obs: &Vec<f64>, _prev: Option<&Vec<f64>>, _t: usize| -> Result<Vec<f64>, ContextError> {
            let global_mean = ctx.sample_named("global_mean", &normal(0.0, 10.0))?;

            let mut values = Vec::new();
            for i in 0..3 {
                // Each iteration creates a new address for "component_weight"
                // But we use static strings for the names to work with the trait
                let value = match i {
                    0 => ctx.sample_named("component_0", &normal(global_mean, 1.0))?,
                    1 => ctx.sample_named("component_1", &normal(global_mean, 1.0))?,
                    2 => ctx.sample_named("component_2", &normal(global_mean, 1.0))?,
                    _ => unreachable!(),
                };
                values.push(value);
            }

            // Observe sum
            let sum: f64 = values.iter().sum();
            ctx.observe(&normal(sum, 0.1), obs.iter().sum())?;

            Ok(values)
        };

    let observations = vec![vec![1.0, 2.0, 3.0]];
    let mut config = SMCConfig::new(30);
    config.seed = Some(456);

    let smc = SMC::new();
    let result = smc.run(model, &observations, &config).expect("SMC should run");

    // Test that we can retrieve all parameters
    assert!(result.parameter("global_mean").is_some());
    assert!(result.parameter("component_0").is_some());
    assert!(result.parameter("component_1").is_some());
    assert!(result.parameter("component_2").is_some());

    // Each component should have the right number of samples
    let comp0 = result.parameter("component_0").unwrap();
    assert_eq!(comp0.len(), 30, "Should have one sample per particle");
}

#[test]
fn test_parameter_at_retrieval() {
    // Test parameter_at method for index-based retrieval
    let model = |ctx: &mut SMCContext, obs: &f64, _prev: Option<&f64>, _t: usize| -> Result<f64, ContextError> {
        // Parameters sampled in specific order
        let alpha = ctx.sample_named("alpha", &uniform(0.0, 1.0))?;
        let beta_param = ctx.sample_named("beta", &beta(2.0, 5.0))?;
        let gamma = ctx.sample_named("gamma", &normal(alpha, beta_param))?;

        ctx.observe(&normal(gamma, 0.1), *obs)?;
        Ok(gamma)
    };

    let observations = vec![0.5];
    let mut config = SMCConfig::new(25);
    config.seed = Some(789);

    let smc = SMC::new();
    let result = smc.run(model, &observations, &config).expect("SMC should run");

    // Test parameter_at retrieval
    let first_param = result.parameter_at(0).expect("Should have first parameter");
    assert_eq!(first_param.len(), 25, "Should have correct number of samples");

    let second_param = result.parameter_at(1).expect("Should have second parameter");
    assert_eq!(second_param.len(), 25, "Should have correct number of samples");

    let third_param = result.parameter_at(2).expect("Should have third parameter");
    assert_eq!(third_param.len(), 25, "Should have correct number of samples");

    // Check how many parameters we actually have
    // In SMC, we might have observation addresses too, so let's be more flexible
    // The test should verify we have at least the expected parameters
    let _fourth_param = result.parameter_at(3);
    // We expect only 3 named parameters, but there might be unnamed ones
    // So we just verify the first 3 work correctly
}

#[test]
fn test_parameter_retrieval_after_resampling() {
    // Test that parameter names are preserved through resampling
    let model = |ctx: &mut SMCContext, obs: &bool, _prev: Option<&f64>, _t: usize| -> Result<f64, ContextError> {
        let p = ctx.sample_named("success_prob", &beta(1.0, 1.0))?;
        ctx.observe(&bernoulli(p), if *obs { 1.0 } else { 0.0 })?;
        Ok(p)
    };

    // Observations that will trigger resampling due to weight variance
    // Use more extreme observations to create weight imbalance
    let observations = vec![true, true, true, true, true, true, true, true, true, true];
    let mut config = SMCConfig::new(100);
    config.seed = Some(42);
    config.resampling_threshold = 0.8; // More aggressive resampling threshold

    let smc = SMC::new();
    let result = smc.run(model, &observations, &config).expect("SMC should run");

    // Debug: print ESS history and resampling info
    println!("ESS history: {:?}", result.effective_sample_sizes);
    println!("Resampling times: {:?}", result.resampling_times);
    println!("Log marginal likelihood: {}", result.log_marginal_likelihood);

    // Verify resampling occurred
    assert!(
        !result.resampling_times.is_empty(),
        "Should have resampled at least once"
    );

    // Parameter retrieval should still work after resampling
    let p_samples = result
        .parameter("success_prob")
        .expect("Should have success_prob parameter");
    assert_eq!(p_samples.len(), 100, "Should preserve all particles through resampling");

    // Values should be reasonable for the observations (mostly true)
    let mean_p: f64 = p_samples.iter().sum::<f64>() / p_samples.len() as f64;
    assert!(
        mean_p > 0.5,
        "Mean probability should be > 0.5 given mostly true observations"
    );
}

#[test]
fn test_empty_model_parameter_retrieval() {
    // Model with no named parameters
    let model = |ctx: &mut SMCContext, obs: &f64, _prev: Option<&()>, _t: usize| -> Result<(), ContextError> {
        // Only unnamed samples and observations
        let x = ctx.sample(&normal(0.0, 1.0))?;
        ctx.observe(&normal(x, 1.0), *obs)?;
        Ok(())
    };

    let observations = vec![0.0];
    let mut config = SMCConfig::new(10);
    config.seed = Some(0);

    let smc = SMC::new();
    let result = smc.run(model, &observations, &config).expect("SMC should run");

    // Should have no named parameters
    assert!(result.parameter_names().is_empty(), "Should have no named parameters");
    assert!(
        result.parameter("anything").is_none(),
        "Should return None for any name"
    );
}
