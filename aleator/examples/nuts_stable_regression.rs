//! NUTS Tutorial: Numerically Stable Bayesian Linear Regression
//!
//! This example demonstrates NUTS on a linear regression model with
//! improved numerical stability.

#![allow(clippy::arithmetic_side_effects, clippy::indexing_slicing, clippy::unwrap_used)]

use aleator::autodiff::{AutodiffResult, Variable};
use aleator::nuts::{NutsConfig, sample_nuts};

/// Numerically stable linear regression model.
///
/// Model: y = α + β*x + ε, where ε ~ N(0, σ²)
///
/// Parameters:
/// - vars[0]: α (intercept)
/// - vars[1]: β (slope)
/// - vars[2]: σ (standard deviation, constrained to be positive)
fn stable_linear_regression(vars: &[Variable]) -> AutodiffResult<Variable> {
    let alpha = vars[0].clone();
    let beta = vars[1].clone();
    let sigma_raw = vars[2].clone();

    // Transform sigma to ensure it stays positive: sigma = exp(sigma_raw)
    // But constrain sigma_raw to reasonable bounds to avoid numerical issues
    let sigma = sigma_raw.clone().exp()?;

    // Observed data (simple linear relationship with noise)
    let x_data = [0.0, 1.0, 2.0, 3.0, 4.0];
    let y_data = [0.5, 2.1, 3.9, 6.0, 8.1];

    // Priors (weakly informative to help with numerical stability)
    // α ~ N(0, 5)
    let alpha_prior = (Variable::constant(-0.5) * (alpha.clone().square()? / Variable::constant(25.0))?)?;

    // β ~ N(1, 2)
    let beta_diff = (beta.clone() - Variable::constant(1.0))?;
    let beta_prior = (Variable::constant(-0.5) * (beta_diff.square()? / Variable::constant(4.0))?)?;

    // sigma_raw ~ N(-1, 1) which gives sigma ~ LogNormal(-1, 1) with median ≈ 0.37
    let sigma_raw_shifted = (sigma_raw.clone() + Variable::constant(1.0))?;
    let sigma_prior = (Variable::constant(-0.5) * sigma_raw_shifted.square()?)?;

    // Likelihood computation with numerical stability
    let mut log_likelihood = Variable::constant(0.0);

    for (x_val, y_val) in x_data.iter().zip(&y_data) {
        let x = Variable::constant(*x_val);
        let y = Variable::constant(*y_val);

        // Predicted mean
        let mu = (alpha.clone() + (beta.clone() * x)?)?;
        let residual = (y - mu)?;

        // Log-likelihood term: -0.5 * log(2π) - log(σ) - (y-μ)²/(2σ²)
        // We'll compute this in a numerically stable way

        // First part: -log(σ) - 0.5 * log(2π)
        let log_sigma = sigma_raw.clone(); // Since sigma = exp(sigma_raw), log(sigma) = sigma_raw
        let log_two_pi = Variable::constant((2.0 * std::f64::consts::PI).ln());
        let neg_log_sigma = (Variable::constant(-1.0) * log_sigma)?;
        let neg_half_log_two_pi = (Variable::constant(-0.5) * log_two_pi)?;
        let normalizing_term = (neg_log_sigma + neg_half_log_two_pi)?;

        // Second part: -(y-μ)²/(2σ²)
        let residual_sq = residual.square()?;
        let sigma_sq = sigma.clone().square()?;
        let two_sigma_sq = (Variable::constant(2.0) * sigma_sq)?;
        let normalized_residual = (residual_sq / two_sigma_sq)?;
        let quadratic_term = (Variable::constant(-1.0) * normalized_residual)?;

        let log_prob_i = (normalizing_term + quadratic_term)?;
        log_likelihood = (log_likelihood + log_prob_i)?;
    }

    // Return total log posterior
    ((alpha_prior + beta_prior)? + sigma_prior)? + log_likelihood
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Initialize tracing for debugging
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    println!("=== NUTS Tutorial: Stable Bayesian Linear Regression ===\n");

    // Configure NUTS sampler with conservative settings for numerical stability
    let config = NutsConfig {
        initial_step_size: 0.05, // Slightly larger step size with new bias
        target_accept_prob: 0.8,
        max_tree_depth: 8, // Slightly smaller tree depth
        use_dense_mass_matrix: false,
        energy_threshold: 1000.0,
        max_warmup_iterations: 1000,
        ..Default::default() // Use defaults for Priority 2 features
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
        stable_linear_regression,
        3,                 // 3 parameters: α, β, σ_raw
        &[0.0, 1.0, -1.0], // Initial values: reasonable starting point
        1000,              // Warmup iterations
        2000,              // Post-warmup samples
        Some(config),
    )?;

    let elapsed = start.elapsed();
    println!("Sampling completed in {elapsed:.2?}\n");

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
    let sigma_raw_samples: Vec<f64> = samples.iter().map(|s| s.as_slice()[2]).collect();

    // Transform sigma_raw back to sigma
    let sigma_samples: Vec<f64> = sigma_raw_samples.iter().map(|sr| sr.exp()).collect();

    // Compute means and standard deviations
    let alpha_mean = alpha_samples.iter().sum::<f64>() / n_samples;
    let beta_mean = beta_samples.iter().sum::<f64>() / n_samples;
    let sigma_mean = sigma_samples.iter().sum::<f64>() / n_samples;

    let alpha_std = (alpha_samples.iter().map(|&a| (a - alpha_mean).powi(2)).sum::<f64>() / n_samples).sqrt();
    let beta_std = (beta_samples.iter().map(|&b| (b - beta_mean).powi(2)).sum::<f64>() / n_samples).sqrt();
    let sigma_std = (sigma_samples.iter().map(|&s| (s - sigma_mean).powi(2)).sum::<f64>() / n_samples).sqrt();

    println!("Posterior Statistics:");
    println!("  α (intercept): {alpha_mean:.3} ± {alpha_std:.3}");
    println!("  β (slope): {beta_mean:.3} ± {beta_std:.3}");
    println!("  σ (noise): {sigma_mean:.3} ± {sigma_std:.3}");

    // Compute credible intervals (2.5% and 97.5% quantiles)
    let mut alpha_sorted = alpha_samples;
    let mut beta_sorted = beta_samples;
    let mut sigma_sorted = sigma_samples;

    alpha_sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    beta_sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    sigma_sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let q025_idx = (0.025 * n_samples) as usize;
    let q975_idx = (0.975 * n_samples) as usize;

    println!("\n95% Credible Intervals:");
    println!("  α: [{:.3}, {:.3}]", alpha_sorted[q025_idx], alpha_sorted[q975_idx]);
    println!("  β: [{:.3}, {:.3}]", beta_sorted[q025_idx], beta_sorted[q975_idx]);
    println!("  σ: [{:.3}, {:.3}]", sigma_sorted[q025_idx], sigma_sorted[q975_idx]);

    // Expected values (data has approximate linear relationship y ≈ 0.5 + 1.9*x + noise)
    println!("\nExpected values (approximately):");
    println!("  α ≈ 0.5, β ≈ 1.9, σ ≈ 0.2-0.5");

    Ok(())
}
