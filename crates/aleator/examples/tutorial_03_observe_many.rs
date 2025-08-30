//! Example demonstrating `observe_many` optimization.
//!
//! This example shows how to use `observe_many` for efficient
//! inference when dealing with many similar observations.
//!
//! Run with: `cargo run --example observe_many`

#![allow(clippy::indexing_slicing)]

use aleator::IntoAddress;
use aleator::metropolis_hastings::{MCMCConfig, MCMCContext, MCMCSampler, MetropolisHastings};
use aleator::prelude::*;

/// Linear regression model with many observations.
fn linear_regression_many() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== Linear Regression with Many Observations ===\n");

    // Generate synthetic data
    let true_slope: f64 = 2.5;
    let true_intercept: f64 = 1.0;
    let n_obs = 1000;

    let x_values: Vec<f64> = (0..n_obs).map(|i| f64::from(i) / 100.0).collect();
    let y_values: Vec<f64> = x_values
        .iter()
        .map(|&x| true_slope.mul_add(x, true_intercept) + normal(0.0, 0.5).sample(&mut new_rng()))
        .collect();

    println!("Generated {n_obs} data points with true parameters:");
    println!("  Slope: {true_slope:.2}");
    println!("  Intercept: {true_intercept:.2}\n");

    // Define the model using observe_many
    let model = |ctx: &mut MCMCContext| -> Result<f64, ContextError> {
        // Priors
        let slope = ctx.sample("slope", &normal(0.0, 10.0))?;
        let intercept = ctx.sample("intercept", &normal(0.0, 10.0))?;

        // Compute predictions (not needed for residual approach)
        let _predictions: Vec<f64> = x_values.iter().map(|&x| slope.mul_add(x, intercept)).collect();

        // For observe_many, we need all observations to follow the same distribution
        // In linear regression, each observation has a different mean (prediction)
        // So we'll demonstrate a simpler case where observe_many is applicable

        // Compute residuals and observe them all at once
        let residuals: Vec<f64> = x_values
            .iter()
            .zip(&y_values)
            .map(|(&x, &y)| y - slope.mul_add(x, intercept))
            .collect();

        // Many observations of residuals - all follow Normal(0, 0.5)
        ctx.observe_many("residuals", &normal(0.0, 0.5), &residuals)?;

        Ok(slope)
    };

    // Run MCMC inference
    let mcmc = MetropolisHastings::new(0.1)?;
    let config = MCMCConfig::new()
        .with_chains(2)
        .with_warmup(500)
        .with_samples(1000)
        .with_seed(Some(42));

    println!("Running MCMC inference...");
    let start = std::time::Instant::now();
    let result = mcmc.sample(model, config)?;
    let elapsed = start.elapsed();

    println!("Inference completed in {elapsed:.2?}\n");

    // Extract parameter estimates
    let slope_samples = result
        .get_parameter_samples_static("slope")
        .ok_or("No slope samples found")?;
    let intercept_samples = result
        .get_parameter_samples_static("intercept")
        .ok_or("No intercept samples found")?;

    let slope_mean = slope_samples.iter().sum::<f64>() / slope_samples.len() as f64;
    let intercept_mean = intercept_samples.iter().sum::<f64>() / intercept_samples.len() as f64;

    println!("Posterior estimates:");
    println!("  Slope: {slope_mean:.2} (true: {true_slope:.2})");
    println!("  Intercept: {intercept_mean:.2} (true: {true_intercept:.2})");
    println!("  R̂: {:.3}", result.r_hat());

    Ok(())
}

/// Hierarchical model with grouped many observations.
fn hierarchical_model_many() -> Result<(), Box<dyn std::error::Error>> {
    println!("\n=== Hierarchical Model with Many Observations ===\n");

    // Generate data for multiple groups
    let n_groups = 5;
    let obs_per_group = 200;
    let true_global_mean = 10.0;
    let true_global_std = 2.0;

    let mut rng = new_rng_seeded(123);

    // Generate group means
    let group_means: Vec<f64> = (0..n_groups)
        .map(|_| normal(true_global_mean, true_global_std).sample(&mut rng))
        .collect();

    // Generate observations for each group
    let group_data: Vec<Vec<f64>> = group_means
        .iter()
        .map(|&mean| (0..obs_per_group).map(|_| normal(mean, 1.0).sample(&mut rng)).collect())
        .collect();

    println!("Generated data for {n_groups} groups with {obs_per_group} observations each");
    println!("True global mean: {true_global_mean:.2}, global std: {true_global_std:.2}");

    // Define hierarchical model
    let hierarchical_model = |ctx: &mut MCMCContext| -> Result<f64, ContextError> {
        // Hyperpriors
        let global_mean = ctx.sample("global_mean", &normal(0.0, 20.0))?;
        let global_std = ctx.sample("global_std", &gamma(2.0, 0.5))?;

        // Group-level parameters and observations
        for (group_id, group_obs) in group_data.iter().enumerate() {
            let group_mean = ctx.sample(format!("group_{group_id}_mean"), &normal(global_mean, global_std))?;

            // Many observations for entire group
            ctx.observe_many(&format!("group_{group_id}_obs"), &normal(group_mean, 1.0), group_obs)?;
        }

        Ok(global_mean)
    };

    // Run MCMC
    let mcmc = MetropolisHastings::new(0.5)?;
    let config = MCMCConfig::new()
        .with_chains(2)
        .with_warmup(1000)
        .with_samples(2000)
        .with_seed(Some(456));

    println!("\nRunning hierarchical MCMC inference...");
    let start = std::time::Instant::now();
    let result = mcmc.sample(hierarchical_model, config)?;
    let elapsed = start.elapsed();

    println!("Inference completed in {elapsed:.2?}\n");

    // Extract estimates
    let global_mean_samples = result
        .get_parameter_samples_static("global_mean")
        .ok_or("No global_mean samples found")?;
    let global_std_samples = result
        .get_parameter_samples_static("global_std")
        .ok_or("No global_std samples found")?;

    let global_mean_est = global_mean_samples.iter().sum::<f64>() / global_mean_samples.len() as f64;
    let global_std_est = global_std_samples.iter().sum::<f64>() / global_std_samples.len() as f64;

    println!("Posterior estimates:");
    println!("  Global mean: {global_mean_est:.2} (true: {true_global_mean:.2})");
    println!("  Global std: {global_std_est:.2} (true: {true_global_std:.2})");
    println!("  R̂: {:.3}", result.r_hat());

    // Show group means
    println!("\nGroup mean estimates:");
    for (i, group_mean) in group_means.iter().enumerate().take(n_groups) {
        let addr = format!("group_{i}_mean").into_address();
        let group_samples = result
            .get_parameter_samples_by_address(&addr)
            .ok_or("No group samples found")?;
        let group_mean_est = group_samples.iter().sum::<f64>() / group_samples.len() as f64;
        println!("  Group {i}: {group_mean_est:.2} (true: {group_mean:.2})");
    }

    Ok(())
}

/// Compare performance of individual vs many observations.
fn performance_comparison() -> Result<(), Box<dyn std::error::Error>> {
    println!("\n=== Performance Comparison ===\n");

    let n_obs = 5000;
    let data: Vec<f64> = (0..n_obs).map(|i| f64::from(i).sin() * 10.0).collect();
    let distribution = normal(0.0, 10.0);

    // Individual observations
    let start = std::time::Instant::now();
    let mut ctx1 = MCMCContext::new();
    for (i, &value) in data.iter().enumerate() {
        ctx1.observe(format!("obs_{i}"), &distribution, value)?;
    }
    let individual_time = start.elapsed();
    let individual_log_prob = ctx1.log_prob();

    // Many observations
    let start = std::time::Instant::now();
    let mut ctx2 = MCMCContext::new();
    ctx2.observe_many("obs", &distribution, &data)?;
    let many_time = start.elapsed();
    let many_log_prob = ctx2.log_prob();

    println!("Observing {n_obs} values:");
    println!("  Individual: {individual_time:?}");
    println!("  Many: {many_time:?}");
    println!(
        "  Speedup: {:.2}x",
        individual_time.as_secs_f64() / many_time.as_secs_f64()
    );
    println!(
        "\nLog probability difference: {:.2e}",
        (individual_log_prob - many_log_prob).abs()
    );

    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Run tests separately to avoid closure issues
    if let Err(e) = linear_regression_many() {
        println!("Linear regression error: {e}");
    }

    if let Err(e) = hierarchical_model_many() {
        println!("Hierarchical model error: {e}");
    }

    if let Err(e) = performance_comparison() {
        println!("Performance comparison error: {e}");
    }

    println!("\n=== Summary ===");
    println!("observe_many provides significant performance improvements for models");
    println!("with many similar observations while maintaining mathematical correctness.");

    Ok(())
}
