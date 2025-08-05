//! NUTS Example: Hierarchical Model (8 Schools)
//!
//! This example demonstrates NUTS on the classic "8 schools" hierarchical model,
//! showing how to handle multiple levels of parameters and partial pooling.

#![allow(clippy::arithmetic_side_effects, clippy::indexing_slicing)]

use aleator::autodiff::{AutodiffResult, Variable};
use aleator::metropolis_hastings::linalg::ParameterVector;
use aleator::nuts::{NutsConfig, sample_nuts};

/// Eight schools hierarchical model.
///
/// Model hierarchy:
/// - μ ~ N(0, 5) - Population mean
/// - τ ~ HalfCauchy(0, 5) - Population standard deviation
/// - θⱼ ~ N(μ, τ) - School-specific effects
/// - yⱼ ~ N(θⱼ, σⱼ) - Observed effects
///
/// We use a non-centered parameterization for better sampling:
/// θⱼ = μ + τ * ηⱼ where ηⱼ ~ N(0, 1)
fn eight_schools_model(vars: &[Variable]) -> AutodiffResult<Variable> {
    // Parameters:
    // vars[0]: μ (population mean)
    // vars[1]: log(τ) (log population std)
    // vars[2..10]: η₁..η₈ (standardized school effects)

    let mu = vars[0].clone();
    let log_tau = vars[1].clone();
    let tau = log_tau.clone().exp()?;

    // Data from Rubin (1981)
    let y_obs = [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0];
    let sigma_obs = [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0];

    // Prior on μ: N(0, 5)
    let mu_prior = (Variable::constant(-0.5) * (mu.clone().square()? / Variable::constant(25.0))?)?;

    // Prior on τ: HalfCauchy(0, 5)
    // Using log(τ) parameterization, so we need the Jacobian
    // Add numerical stability to prevent issues with very large/small tau
    let tau_scaled = (tau.clone() / Variable::constant(5.0))?;
    let tau_scaled_sq = tau_scaled.square()?;
    let one_plus_tau_sq = (Variable::constant(1.0) + tau_scaled_sq)?;
    let tau_prior = ((Variable::constant(-1.0) * one_plus_tau_sq.ln()?)? + log_tau)?; // Jacobian adjustment

    // Priors on standardized effects: ηⱼ ~ N(0, 1)
    let mut eta_priors = Variable::constant(0.0);
    for eta in vars.iter().take(10).skip(2) {
        eta_priors = (eta_priors + (Variable::constant(-0.5) * eta.clone().square()?)?)?;
    }

    // Likelihood: yⱼ ~ N(μ + τ*ηⱼ, σⱼ)
    let mut likelihood = Variable::constant(0.0);
    for j in 0..8 {
        let eta_j = vars[j + 2].clone();
        let theta_j = (mu.clone() + (tau.clone() * eta_j)?)?; // Non-centered parameterization

        let y_j = Variable::constant(y_obs[j]);
        let sigma_j = Variable::constant(sigma_obs[j]);

        let residual = (y_j - theta_j)?;

        // Compute log probability with numerical stability
        // log p(y|θ,σ) = -0.5 * [log(2πσ²) + (y-θ)²/σ²]
        let sigma_j_sq = sigma_j.clone().square()?;
        let two_pi = Variable::constant(2.0 * std::f64::consts::PI);
        let normalizer = (two_pi * sigma_j_sq.clone())?.ln()?;
        let standardized_resid_sq = (residual.square()? / sigma_j_sq)?;

        let log_prob_j = (Variable::constant(-0.5) * (normalizer + standardized_resid_sq)?)?;

        likelihood = (likelihood + log_prob_j)?;
    }

    ((mu_prior + tau_prior)? + eta_priors)? + likelihood
}

/// Transform samples back to centered parameterization.
fn transform_to_centered(samples: &[ParameterVector]) -> Vec<Vec<f64>> {
    samples
        .iter()
        .map(|sample| {
            let mu = sample.as_slice()[0];
            let tau = sample.as_slice()[1].exp();

            let mut centered = vec![mu, tau];

            // Transform η to θ
            for j in 0..8 {
                let eta_j = sample.as_slice()[j + 2];
                let theta_j = tau.mul_add(eta_j, mu);
                centered.push(theta_j);
            }

            centered
        })
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Initialize tracing for debugging
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    println!("=== NUTS Example: Eight Schools Hierarchical Model ===\n");

    println!("This classic example from Rubin (1981) demonstrates:");
    println!("- Hierarchical modeling with partial pooling");
    println!("- Non-centered parameterization for better sampling");
    println!("- Handling of multiple parameter levels\n");

    // Configure NUTS for hierarchical model
    let config = NutsConfig {
        initial_step_size: 0.1,
        target_accept_prob: 0.8,
        max_tree_depth: 10,
        use_dense_mass_matrix: true, // Test dense mass matrix to debug failure
        energy_threshold: 1000.0,
        max_warmup_iterations: 1500, // More warmup for complex model
        ..Default::default()         // Use defaults for Priority 2 features
    };

    println!("Running NUTS with progress monitoring...\n");
    let start = std::time::Instant::now();

    // Initial values: start near reasonable values
    let initial_position = vec![
        0.0, // μ
        0.0, // log(τ)
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, // η₁..η₈
    ];

    let results = sample_nuts(
        eight_schools_model,
        10, // 10 parameters total
        &initial_position,
        1500, // Warmup
        1500, // Samples
        Some(config),
    )?;

    let elapsed = start.elapsed();
    println!("\nSampling completed in {elapsed:.2?}");

    // Get advanced diagnostics
    let monitor = results.advanced_diagnostics();
    println!("\n{}", monitor.report());

    // Check for warnings
    if monitor.warnings.is_empty() {
        println!("\n✓ No convergence issues detected!");
    } else {
        println!("\n⚠️  Convergence warnings:");
        for warning in &monitor.warnings {
            println!("  - {warning:?}");
        }
    }

    // Transform to centered parameterization
    let centered_samples = transform_to_centered(&results.samples);
    let n_samples = centered_samples.len() as f64;

    // Compute posterior statistics
    println!("\nPosterior Statistics (mean ± std):");

    // Population parameters
    let mu_samples: Vec<f64> = centered_samples.iter().map(|s| s[0]).collect();
    let tau_samples: Vec<f64> = centered_samples.iter().map(|s| s[1]).collect();

    let mu_mean = mu_samples.iter().sum::<f64>() / n_samples;
    let mu_std = (mu_samples.iter().map(|&m| (m - mu_mean).powi(2)).sum::<f64>() / n_samples).sqrt();

    let tau_mean = tau_samples.iter().sum::<f64>() / n_samples;
    let tau_std = (tau_samples.iter().map(|&t| (t - tau_mean).powi(2)).sum::<f64>() / n_samples).sqrt();

    println!("  Population mean (μ): {mu_mean:.1} ± {mu_std:.1}");
    println!("  Population std (τ): {tau_mean:.1} ± {tau_std:.1}");

    // School effects
    println!("\nSchool Effects (θⱼ):");
    let school_names = ["A", "B", "C", "D", "E", "F", "G", "H"];

    for j in 0..8 {
        let theta_j_samples: Vec<f64> = centered_samples.iter().map(|s| s[j + 2]).collect();
        let theta_j_mean = theta_j_samples.iter().sum::<f64>() / n_samples;
        let theta_j_std = (theta_j_samples.iter().map(|&t| (t - theta_j_mean).powi(2)).sum::<f64>() / n_samples).sqrt();

        println!(
            "  School {} (θ{}): {:.1} ± {:.1}",
            school_names[j],
            j + 1,
            theta_j_mean,
            theta_j_std
        );
    }

    // Shrinkage analysis
    println!("\nShrinkage Analysis:");
    let y_obs = [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0];

    for j in 0..8 {
        let theta_j_samples: Vec<f64> = centered_samples.iter().map(|s| s[j + 2]).collect();
        let theta_j_mean = theta_j_samples.iter().sum::<f64>() / n_samples;
        let shrinkage = (y_obs[j] - theta_j_mean) / y_obs[j].abs().max(1.0);

        println!(
            "  School {}: observed = {:.1}, posterior mean = {:.1}, shrinkage = {:.1}%",
            school_names[j],
            y_obs[j],
            theta_j_mean,
            shrinkage * 100.0
        );
    }

    // Probability of being best school
    println!("\nProbability of having largest effect:");
    for j in 0..8 {
        let prob_best = centered_samples
            .iter()
            .filter(|sample| {
                let theta_j = sample[j + 2];
                (0..8).all(|k| k == j || theta_j >= sample[k + 2])
            })
            .count() as f64
            / n_samples;

        println!("  School {}: {:.1}%", school_names[j], prob_best * 100.0);
    }

    Ok(())
}
