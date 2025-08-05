//! NUTS Tutorial: Bayesian Linear Regression
//!
//! This example demonstrates how to use the No-U-Turn Sampler (NUTS) for
//! Bayesian inference in a linear regression model.

#![allow(clippy::arithmetic_side_effects, clippy::indexing_slicing, clippy::unwrap_used)]

use aleator::autodiff::{AutodiffResult, Variable};
use aleator::nuts::{InitializationStrategy, NutsConfig, sample_nuts};
use tracing::debug;

/// Bayesian linear regression model.
///
/// Model: y = α + β*x + ε, where ε ~ N(0, σ²)
///
/// Parameters:
/// - vars[0]: α (intercept)
/// - vars[1]: β (slope)
/// - vars[2]: log(σ) (log standard deviation)
fn linear_regression_model(vars: &[Variable]) -> AutodiffResult<Variable> {
    let alpha = vars[0].clone();
    let beta = vars[1].clone();
    let log_sigma = vars[2].clone();

    debug!(
        "Model inputs: alpha={}, beta={}, log_sigma={}",
        alpha.value(),
        beta.value(),
        log_sigma.value()
    );

    // Work with log(σ) for numerical stability
    let sigma = log_sigma.clone().exp()?;
    debug!("sigma: {}", sigma.value());

    // Observed data
    let x_data = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    let y_data = [0.8, 2.1, 3.9, 5.2, 7.1, 8.8];

    // Priors
    // α ~ N(0, 10)
    let alpha_prior = (Variable::constant(-0.5) * (alpha.clone().square()? / Variable::constant(100.0))?)?;

    // β ~ N(1, 5)
    let beta_diff = (beta.clone() - Variable::constant(1.0))?;
    let beta_prior = (Variable::constant(-0.5) * (beta_diff.square()? / Variable::constant(25.0))?)?;

    // σ ~ HalfNormal(0, 1)
    // This is a weakly informative prior that regularizes without creating difficult geometry
    // For σ > 0: log p(σ) = -0.5 * σ² - 0.5 * log(2π)
    let sigma_scale = 1.0;
    let sigma_prior = ((Variable::constant(-0.5)
        * (sigma.clone().square()? / Variable::constant(sigma_scale * sigma_scale))?)?
        - Variable::constant(0.5 * (2.0 * std::f64::consts::PI).ln()))?;

    // Likelihood: y ~ N(α + β*x, σ²)
    let mut likelihood = Variable::constant(0.0);
    for (x_val, y_val) in x_data.iter().zip(&y_data) {
        let x = Variable::constant(*x_val);
        let y = Variable::constant(*y_val);

        let mu = (alpha.clone() + (beta.clone() * x)?)?;
        let residual = (y - mu)?;

        // Compute log probability: -0.5 * log(2πσ²) - (y-μ)²/(2σ²)
        // No need for stability offset since we're working with log(σ²) directly

        // First term: -(y-μ)²/(2σ²)
        let residual_squared = residual.square()?;
        let sigma_squared = sigma.clone().square()?;
        let two_sigma_squared = (Variable::constant(2.0) * sigma_squared)?;
        let normalized_resid = (residual_squared / two_sigma_squared)?;
        let first_term = (Variable::constant(-1.0) * normalized_resid)?;

        // Second term: -0.5 * log(2πσ²)
        // = -0.5 * log(2π) - log(σ)
        let log_two_pi = Variable::constant((2.0 * std::f64::consts::PI).ln());
        let second_term = ((Variable::constant(-0.5) * log_two_pi)? - log_sigma.clone())?;

        let log_prob_i = (first_term + second_term)?;

        likelihood = (likelihood + log_prob_i)?;
    }

    ((alpha_prior + beta_prior)? + sigma_prior)? + likelihood
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Initialize tracing for debugging
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    println!("=== NUTS Tutorial: Bayesian Linear Regression ===\n");

    // Configure NUTS sampler with Stan-inspired settings
    let config = NutsConfig {
        initial_step_size: 0.1,  // Test with our stabilization fixes
        target_accept_prob: 0.8, // Stan's default target
        max_tree_depth: 10,
        use_dense_mass_matrix: false, // Diagonal mass matrix
        energy_threshold: 1000.0,
        max_warmup_iterations: 1000,
        // Priority 2 features
        diagonal_preconditioning_iters: 200, // Use diagonal for first 200 iterations
        enable_divergence_recovery: true,    // Enable divergence recovery
        initialization_strategy: InitializationStrategy::Simple, // Keep simple for tutorial
    };

    println!("Configuration:");
    println!("  Initial step size: {}", config.initial_step_size);
    println!("  Target acceptance: {}", config.target_accept_prob);
    println!("  Max tree depth: {}", config.max_tree_depth);
    println!("  Warmup iterations: {}\n", config.max_warmup_iterations);

    // Run NUTS sampling
    println!("Running NUTS sampler...");
    let start = std::time::Instant::now();

    let results = sample_nuts(
        linear_regression_model,
        3,                 // 3 parameters: α, β, log(σ)
        &[0.0, 1.0, -0.7], // Initial values (log(0.5) ≈ -0.7)
        1000,              // Warmup iterations
        2000,              // Post-warmup samples
        Some(config),
    )?;

    let elapsed = start.elapsed();
    println!("Sampling completed in {elapsed:.2?}\n");

    // Print final adaptation parameters
    println!("Final step size: {:.6}", results.final_step_size);

    // Basic diagnostics
    println!("{}\n", results.diagnostics.report());

    // Advanced diagnostics
    let monitor = results.advanced_diagnostics();
    println!("{}\n", monitor.report());

    // Compute posterior statistics
    let samples = &results.samples;
    let n_samples = samples.len() as f64;

    // Extract parameter samples
    let alpha_samples: Vec<f64> = samples.iter().map(|s| s.as_slice()[0]).collect();
    let beta_samples: Vec<f64> = samples.iter().map(|s| s.as_slice()[1]).collect();
    let log_sigma_samples: Vec<f64> = samples.iter().map(|s| s.as_slice()[2]).collect();

    // Compute means
    let alpha_mean = alpha_samples.iter().sum::<f64>() / n_samples;
    let beta_mean = beta_samples.iter().sum::<f64>() / n_samples;
    let sigma_mean = log_sigma_samples.iter().map(|ls| ls.exp()).sum::<f64>() / n_samples;

    // Compute standard deviations
    let alpha_std = (alpha_samples.iter().map(|&a| (a - alpha_mean).powi(2)).sum::<f64>() / n_samples).sqrt();
    let beta_std = (beta_samples.iter().map(|&b| (b - beta_mean).powi(2)).sum::<f64>() / n_samples).sqrt();

    println!("Posterior Statistics:");
    println!("  α (intercept): {alpha_mean:.3} ± {alpha_std:.3}");
    println!("  β (slope): {beta_mean:.3} ± {beta_std:.3}");
    println!("  σ (noise): {sigma_mean:.3}");

    // Compute credible intervals (2.5% and 97.5% quantiles)
    let mut alpha_sorted = alpha_samples;
    let mut beta_sorted = beta_samples;
    alpha_sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    beta_sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let q025_idx = (0.025 * n_samples) as usize;
    let q975_idx = (0.975 * n_samples) as usize;

    println!("\n95% Credible Intervals:");
    println!("  α: [{:.3}, {:.3}]", alpha_sorted[q025_idx], alpha_sorted[q975_idx]);
    println!("  β: [{:.3}, {:.3}]", beta_sorted[q025_idx], beta_sorted[q975_idx]);

    // True values (data was generated with α=0, β=1.7, σ=0.5)
    println!("\nTrue values (for reference):");
    println!("  α = 0.0, β = 1.7, σ = 0.5");

    Ok(())
}
