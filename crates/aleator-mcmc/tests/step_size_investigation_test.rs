//! Test to investigate if step size is causing systematic bias

#![allow(clippy::unwrap_used)]

use aleator_distributions::normal;
use aleator_mcmc::prelude::*;
use aleator_model::ContextError;
use tracing_subscriber::EnvFilter;

/// Initialize tracing subscriber if `RUST_LOG` is set
fn setup_tracing() {
    tracing_subscriber::fmt()
        .compact()
        .without_time()
        .with_target(false)
        .with_env_filter(EnvFilter::from_default_env())
        .try_init()
        .ok();
}

/// Test with different step sizes
#[test]
fn test_step_size_effect() {
    setup_tracing();

    tracing::info!("=== Step Size Investigation ===");

    // Try different step sizes
    let step_sizes = vec![0.01, 0.1, 0.5, 1.0, 2.0];

    for step_size in step_sizes {
        tracing::info!("Testing with step size: {}", step_size);

        // Simple Normal-Normal model
        let model = |ctx: &mut MCMCContext| -> Result<(), ContextError> {
            let mu = ctx.sample(&normal(0.0, 1.0))?;
            ctx.observe(&normal(mu, 1.0), 1.0)?;
            Ok(())
        };

        let config = MCMCConfig::new()
            .with_chains(2)
            .with_warmup(500)
            .with_samples(1000)
            .with_seed(Some(42))
            .with_step_size(step_size);

        let result = mcmc(model, config).unwrap();
        let samples = result.parameter_at(0).unwrap_or(&[]);

        // Analytical posterior: N(0.5, 0.707...)
        let posterior_mean = 0.5;
        let empirical_mean = samples.iter().sum::<f64>() / samples.len() as f64;
        let error = (empirical_mean - posterior_mean).abs();
        let relative_error = error / posterior_mean.abs();

        tracing::info!(
            "  Step size: {}, Empirical mean: {:.6}, Error: {:.2}%, Acceptance: {:.2}%",
            step_size,
            empirical_mean,
            relative_error * 100.0,
            result.acceptance_rate() * 100.0
        );
    }
}

/// Test with much longer chains to see if it converges
#[test]
fn test_long_chain_convergence() {
    setup_tracing();

    tracing::info!("=== Long Chain Convergence Test ===");

    let model = |ctx: &mut MCMCContext| -> Result<(), ContextError> {
        // Prior: N(0, sqrt(10))
        let mu = ctx.sample(&normal(0.0, 10.0_f64.sqrt()))?;

        // Single observation
        ctx.observe(&normal(mu, 1.0), 1.0)?;
        Ok(())
    };

    let config = MCMCConfig::new()
        .with_chains(4)
        .with_warmup(5000)
        .with_samples(10000)
        .with_seed(Some(42));

    let result = mcmc(model, config).unwrap();
    let samples = result.parameter_at(0).unwrap_or(&[]);

    // Analytical posterior
    let posterior_mean = 1.0_f64 / 1.1; // ~0.909
    let posterior_variance = 1.0_f64 / 1.1;

    let empirical_mean = samples.iter().sum::<f64>() / samples.len() as f64;
    let empirical_variance = samples.iter().map(|&x| (x - empirical_mean).powi(2)).sum::<f64>() / samples.len() as f64;

    let mean_error = (empirical_mean - posterior_mean).abs();
    let relative_error = mean_error / posterior_mean.abs();

    tracing::info!(
        "Analytical posterior: N({:.6}, {:.6})",
        posterior_mean,
        posterior_variance.sqrt()
    );
    tracing::info!("Empirical: N({:.6}, {:.6})", empirical_mean, empirical_variance.sqrt());
    tracing::info!("Relative error: {:.2}%", relative_error * 100.0);
    tracing::info!("Acceptance rate: {:.2}%", result.acceptance_rate() * 100.0);

    // With 10,000 samples, we should be very close
    assert!(
        relative_error < 0.01,
        "Long chain should converge within 1%, got {:.2}%",
        relative_error * 100.0
    );
}

/// Test initialization effect
#[test]
fn test_initialization_bias() {
    setup_tracing();

    tracing::info!("=== Initialization Bias Test ===");

    // Test with different initialization methods
    let init_methods = vec![
        ("FromPrior", MCMCConfig::new().init_from_prior()),
        ("Fixed(0.0)", MCMCConfig::new().init_at_value(0.0)),
        ("Fixed(1.0)", MCMCConfig::new().init_at_value(1.0)),
        ("Dispersed", MCMCConfig::new().init_dispersed(0.5, 0.1)),
    ];

    for (name, base_config) in init_methods {
        tracing::info!("Testing initialization: {}", name);

        let model = |ctx: &mut MCMCContext| -> Result<(), ContextError> {
            let mu = ctx.sample(&normal(0.0, 1.0))?;
            ctx.observe(&normal(mu, 1.0), 1.0)?;
            Ok(())
        };

        let config = base_config
            .with_chains(2)
            .with_warmup(1000)
            .with_samples(2000)
            .with_seed(Some(42));

        let result = mcmc(model, config).unwrap();
        let samples = result.parameter_at(0).unwrap_or(&[]);

        let posterior_mean = 0.5;
        let empirical_mean = samples.iter().sum::<f64>() / samples.len() as f64;
        let relative_error = ((empirical_mean - posterior_mean) / posterior_mean).abs();

        tracing::info!(
            "  Init: {}, Empirical mean: {:.6}, Error: {:.2}%",
            name,
            empirical_mean,
            relative_error * 100.0
        );
    }
}
