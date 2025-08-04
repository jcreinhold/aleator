//! NUTS Example: Bayesian Model Comparison
//!
//! This example shows how to use NUTS for comparing different models
//! using posterior predictive checks and information criteria.

#![allow(clippy::arithmetic_side_effects, clippy::indexing_slicing)]

use aleator::autodiff::{AutodiffResult, Variable};
use aleator::metropolis_hastings::linalg::ParameterVector;
use aleator::nuts::{NutsConfig, sample_nuts};
use std::f64::consts::PI;

/// Generate synthetic data from a quadratic function with noise.
fn generate_data() -> (Vec<f64>, Vec<f64>) {
    let x: Vec<f64> = (-10..=10).map(|i| f64::from(i) * 0.5).collect();
    let mut rng = fastrand::Rng::new();

    let y: Vec<f64> = x
        .iter()
        .map(|&xi| {
            // True model: y = 1 + 0.5x - 0.1x²
            let true_y = (0.1 * xi).mul_add(-xi, 0.5f64.mul_add(xi, 1.0));
            // Add noise
            let noise = (rng.f64() - 0.5) * 2.0; // Uniform[-1, 1]
            true_y + noise
        })
        .collect();

    (x, y)
}

/// Linear model: y = α + βx + ε
fn linear_model(x_data: Vec<f64>, y_data: Vec<f64>) -> impl Fn(&[Variable]) -> AutodiffResult<Variable> {
    move |vars: &[Variable]| {
        let alpha = vars[0].clone();
        let beta = vars[1].clone();
        let log_sigma = vars[2].clone();
        let sigma = log_sigma.clone().exp()?;

        // Priors
        let alpha_prior = (Variable::constant(-0.5) * (alpha.clone().square()? / Variable::constant(100.0))?)?;
        let beta_prior = (Variable::constant(-0.5) * (beta.clone().square()? / Variable::constant(100.0))?)?;
        let log_sigma_prior = (Variable::constant(-0.5) * log_sigma.square()?)?;

        // Likelihood
        let mut likelihood = Variable::constant(0.0);
        for (x_val, y_val) in x_data.iter().zip(&y_data) {
            let x = Variable::constant(*x_val);
            let y = Variable::constant(*y_val);

            let mu = (alpha.clone() + (beta.clone() * x.clone())?)?;
            let residual = (y - mu)?;

            // Stable computation of normal log-likelihood
            let sigma_sq = (sigma.clone().square()? + Variable::constant(1e-6))?;
            let two_pi = Variable::constant(2.0 * PI);
            let normalizer = (two_pi * sigma_sq.clone())?.ln()?;
            let standardized_resid_sq = (residual.square()? / sigma_sq)?;

            let log_prob_i = (Variable::constant(-0.5) * (normalizer + standardized_resid_sq)?)?;

            likelihood = (likelihood + log_prob_i)?;
        }

        ((alpha_prior + beta_prior)? + log_sigma_prior)? + likelihood
    }
}

/// Quadratic model: y = α + βx + γx² + ε
fn quadratic_model(x_data: Vec<f64>, y_data: Vec<f64>) -> impl Fn(&[Variable]) -> AutodiffResult<Variable> {
    move |vars: &[Variable]| {
        let alpha = vars[0].clone();
        let beta = vars[1].clone();
        let gamma = vars[2].clone();
        let log_sigma = vars[3].clone();
        let sigma = log_sigma.clone().exp()?;

        // Priors
        let alpha_prior = (Variable::constant(-0.5) * (alpha.clone().square()? / Variable::constant(100.0))?)?;
        let beta_prior = (Variable::constant(-0.5) * (beta.clone().square()? / Variable::constant(100.0))?)?;
        let gamma_prior = (Variable::constant(-0.5) * (gamma.clone().square()? / Variable::constant(100.0))?)?;
        let log_sigma_prior = (Variable::constant(-0.5) * log_sigma.square()?)?;

        // Likelihood
        let mut likelihood = Variable::constant(0.0);
        for (x_val, y_val) in x_data.iter().zip(&y_data) {
            let x = Variable::constant(*x_val);
            let y = Variable::constant(*y_val);

            let x_squared = x.clone().square()?;
            let mu = ((alpha.clone() + (beta.clone() * x.clone())?)? + (gamma.clone() * x_squared)?)?;
            let residual = (y - mu)?;

            // Stable computation of normal log-likelihood
            let sigma_sq = (sigma.clone().square()? + Variable::constant(1e-6))?;
            let two_pi = Variable::constant(2.0 * PI);
            let normalizer = (two_pi * sigma_sq.clone())?.ln()?;
            let standardized_resid_sq = (residual.square()? / sigma_sq)?;

            let log_prob_i = (Variable::constant(-0.5) * (normalizer + standardized_resid_sq)?)?;

            likelihood = (likelihood + log_prob_i)?;
        }

        (((alpha_prior + beta_prior)? + gamma_prior)? + log_sigma_prior)? + likelihood
    }
}

/// Compute log pointwise predictive density for WAIC calculation.
fn compute_lppd(samples: &[ParameterVector], x_data: &[f64], y_data: &[f64], is_quadratic: bool) -> f64 {
    let mut lppd = 0.0;

    for (xi, yi) in x_data.iter().zip(y_data) {
        let mut point_likelihood = 0.0;

        for sample in samples {
            let alpha = sample.as_slice()[0];
            let beta = sample.as_slice()[1];
            let (mu, sigma) = if is_quadratic {
                let gamma = sample.as_slice()[2];
                let sigma = sample.as_slice()[3].exp();
                (alpha + beta * xi + gamma * xi * xi, sigma)
            } else {
                let sigma = sample.as_slice()[2].exp();
                (alpha + beta * xi, sigma)
            };

            // Normal likelihood
            let residual = yi - mu;
            let log_prob = -0.5 * 2.0f64.mul_add(sigma.ln(), (residual * residual) / (sigma * sigma) + (2.0 * PI).ln());
            point_likelihood += log_prob.exp();
        }

        lppd += (point_likelihood / samples.len() as f64).ln();
    }

    lppd
}

/// Compute effective number of parameters for WAIC.
fn compute_p_waic(samples: &[ParameterVector], x_data: &[f64], y_data: &[f64], is_quadratic: bool) -> f64 {
    let mut p_waic = 0.0;

    for (xi, yi) in x_data.iter().zip(y_data) {
        let log_probs: Vec<f64> = samples
            .iter()
            .map(|sample| {
                let alpha = sample.as_slice()[0];
                let beta = sample.as_slice()[1];
                let (mu, sigma) = if is_quadratic {
                    let gamma = sample.as_slice()[2];
                    let sigma = sample.as_slice()[3].exp();
                    (alpha + beta * xi + gamma * xi * xi, sigma)
                } else {
                    let sigma = sample.as_slice()[2].exp();
                    (alpha + beta * xi, sigma)
                };

                let residual = yi - mu;
                -0.5 * 2.0f64.mul_add(sigma.ln(), (residual * residual) / (sigma * sigma) + (2.0 * PI).ln())
            })
            .collect();

        let mean_log_prob = log_probs.iter().sum::<f64>() / log_probs.len() as f64;
        let var_log_prob =
            log_probs.iter().map(|&lp| (lp - mean_log_prob).powi(2)).sum::<f64>() / log_probs.len() as f64;

        p_waic += var_log_prob;
    }

    p_waic
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Initialize tracing for debugging
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    println!("=== NUTS Example: Bayesian Model Comparison ===\n");

    println!("Comparing linear vs quadratic models on synthetic data");
    println!("True model: y = 1 + 0.5x - 0.1x² + noise\n");

    // Generate data
    let (x_data, y_data) = generate_data();
    println!("Generated {} data points", x_data.len());

    // NUTS configuration
    let config = NutsConfig {
        initial_step_size: 0.1,
        target_accept_prob: 0.8,
        max_tree_depth: 8,
        ..Default::default()
    };

    // Fit linear model
    println!("\n--- Fitting Linear Model ---");
    let linear_results = sample_nuts(
        linear_model(x_data.clone(), y_data.clone()),
        3, // α, β, log(σ)
        &[0.0, 0.0, 0.0],
        1000,
        2000,
        Some(config.clone()),
    )?;

    println!("Linear model diagnostics:");
    println!("  Mean acceptance: {:.3}", linear_results.diagnostics.mean_accept_stat);
    println!("  Divergences: {}", linear_results.diagnostics.n_divergent);

    // Extract linear model parameters
    let linear_samples = &linear_results.samples;
    let alpha_linear = linear_samples.iter().map(|s| s.as_slice()[0]).sum::<f64>() / linear_samples.len() as f64;
    let beta_linear = linear_samples.iter().map(|s| s.as_slice()[1]).sum::<f64>() / linear_samples.len() as f64;
    let sigma_linear = linear_samples.iter().map(|s| s.as_slice()[2].exp()).sum::<f64>() / linear_samples.len() as f64;

    println!("\nLinear model parameters:");
    println!("  α = {alpha_linear:.3}");
    println!("  β = {beta_linear:.3}");
    println!("  σ = {sigma_linear:.3}");

    // Fit quadratic model
    println!("\n--- Fitting Quadratic Model ---");
    let quadratic_results = sample_nuts(
        quadratic_model(x_data.clone(), y_data.clone()),
        4, // α, β, γ, log(σ)
        &[0.0, 0.0, 0.0, 0.0],
        1000,
        2000,
        Some(config),
    )?;

    println!("Quadratic model diagnostics:");
    println!(
        "  Mean acceptance: {:.3}",
        quadratic_results.diagnostics.mean_accept_stat
    );
    println!("  Divergences: {}", quadratic_results.diagnostics.n_divergent);

    // Extract quadratic model parameters
    let quad_samples = &quadratic_results.samples;
    let alpha_quad = quad_samples.iter().map(|s| s.as_slice()[0]).sum::<f64>() / quad_samples.len() as f64;
    let beta_quad = quad_samples.iter().map(|s| s.as_slice()[1]).sum::<f64>() / quad_samples.len() as f64;
    let gamma_quad = quad_samples.iter().map(|s| s.as_slice()[2]).sum::<f64>() / quad_samples.len() as f64;
    let sigma_quad = quad_samples.iter().map(|s| s.as_slice()[3].exp()).sum::<f64>() / quad_samples.len() as f64;

    println!("\nQuadratic model parameters:");
    println!("  α = {alpha_quad:.3}");
    println!("  β = {beta_quad:.3}");
    println!("  γ = {gamma_quad:.3}");
    println!("  σ = {sigma_quad:.3}");

    // Compute WAIC for model comparison
    println!("\n--- Model Comparison (WAIC) ---");

    let lppd_linear = compute_lppd(&linear_results.samples, &x_data, &y_data, false);
    let p_waic_linear = compute_p_waic(&linear_results.samples, &x_data, &y_data, false);
    let waic_linear = -2.0 * (lppd_linear - p_waic_linear);

    let lppd_quad = compute_lppd(&quadratic_results.samples, &x_data, &y_data, true);
    let p_waic_quad = compute_p_waic(&quadratic_results.samples, &x_data, &y_data, true);
    let waic_quad = -2.0 * (lppd_quad - p_waic_quad);

    println!("Linear model:");
    println!("  lppd = {lppd_linear:.1}");
    println!("  p_waic = {p_waic_linear:.1}");
    println!("  WAIC = {waic_linear:.1}");

    println!("\nQuadratic model:");
    println!("  lppd = {lppd_quad:.1}");
    println!("  p_waic = {p_waic_quad:.1}");
    println!("  WAIC = {waic_quad:.1}");

    println!("\nΔWAIC = {:.1} (lower is better)", waic_quad - waic_linear);

    if waic_quad < waic_linear {
        println!("✓ Quadratic model is preferred (correctly identifies true model!)");
    } else {
        println!("✗ Linear model is preferred");
    }

    // Posterior predictive check
    println!("\n--- Posterior Predictive Check ---");

    // Generate predictions for a few test points
    let test_x = vec![-5.0, 0.0, 5.0];
    println!("\nPredictions at test points:");

    for &xi in &test_x {
        // Linear model predictions
        let mut linear_preds = Vec::new();
        for sample in &linear_results.samples {
            let pred = sample.as_slice()[1].mul_add(xi, sample.as_slice()[0]);
            linear_preds.push(pred);
        }
        let linear_mean = linear_preds.iter().sum::<f64>() / linear_preds.len() as f64;
        let linear_std =
            (linear_preds.iter().map(|&p| (p - linear_mean).powi(2)).sum::<f64>() / linear_preds.len() as f64).sqrt();

        // Quadratic model predictions
        let mut quad_preds = Vec::new();
        for sample in &quadratic_results.samples {
            let pred = (sample.as_slice()[2] * xi).mul_add(xi, sample.as_slice()[1].mul_add(xi, sample.as_slice()[0]));
            quad_preds.push(pred);
        }
        let quad_mean = quad_preds.iter().sum::<f64>() / quad_preds.len() as f64;
        let quad_std =
            (quad_preds.iter().map(|&p| (p - quad_mean).powi(2)).sum::<f64>() / quad_preds.len() as f64).sqrt();

        let true_y = (0.1 * xi).mul_add(-xi, 0.5f64.mul_add(xi, 1.0));

        println!("\n  x = {xi:.1}:");
        println!("    True value: {true_y:.2}");
        println!("    Linear:     {linear_mean:.2} ± {linear_std:.2}");
        println!("    Quadratic:  {quad_mean:.2} ± {quad_std:.2}");
    }

    Ok(())
}
