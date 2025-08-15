//! NUTS Example: Hierarchical Model (Eight Schools)
//!
//! This example demonstrates hierarchical modeling using NUTS with the famous
//! "Eight Schools" dataset. This is a classic example from Bayesian statistics
//! that showcases the benefits of hierarchical modeling.

#![allow(clippy::arithmetic_side_effects)] // Mathematical operations are bounded
#![allow(clippy::indexing_slicing)] // Array indices are compile-time constants

use aleator::autodiff::GradientContext;
use aleator::autodiff::api::distributions::normal;
use aleator::autodiff::api::values::Value;
use aleator::linalg::ParameterVector;
use aleator::nuts::NUTSAutodiffAdapter;
use aleator::nuts::{NutsConfig, NutsSampler};
use aleator_core::{ContextError, Program};
use tracing::info;

/// Eight Schools hierarchical model.
///
/// This model estimates treatment effects across eight schools, accounting for
/// both within-school and between-school variation through a hierarchical structure.
///
/// The hierarchy allows for partial pooling: schools with less precise estimates
/// are pulled toward the overall mean, while those with more precise estimates
/// are less affected.
#[derive(Clone)]
struct EightSchoolsModel {
    /// Observed treatment effects for each school
    y_obs: Vec<f64>,
    /// Standard errors of observations
    sigma_obs: Vec<f64>,
}

impl EightSchoolsModel {
    fn new() -> Self {
        Self {
            // Observed treatment effects
            y_obs: vec![28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0],
            // Standard errors
            sigma_obs: vec![15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0],
        }
    }
}

impl Program<GradientContext> for EightSchoolsModel {
    type Output = Value;

    fn run(&self, ctx: &mut GradientContext) -> Result<Value, ContextError> {
        let n_schools = self.y_obs.len();

        // Hyperparameters (population-level)
        // mu: overall mean effect across all schools
        let mu = ctx.sample("mu", &normal(0.0, 10.0))?;

        // log(tau): log of between-school standard deviation
        // We use log-transform to ensure tau > 0
        let log_tau = ctx.sample("log_tau", &normal(0.0, 2.0))?;
        let tau = log_tau.exp(None);

        // School-specific effects
        // theta[j] ~ N(mu, tau) for each school j
        for j in 0..n_schools {
            #[allow(clippy::redundant_clone)] // Value types require clone for reuse
            let theta_j = ctx.sample(("theta", j), &normal(mu.clone(), tau.clone()))?;

            // Likelihood: observed effect ~ N(theta[j], sigma[j])
            ctx.observe(("y", j), &normal(theta_j, self.sigma_obs[j]), self.y_obs[j])?;
        }

        Ok(mu) // Return value doesn't affect inference
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Initialize logging
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive("aleator=info".parse()?)
                .add_directive("nuts_hierarchical=info".parse()?),
        )
        .init();

    info!("Starting NUTS Hierarchical Model: Eight Schools");

    // Create the model
    let model = EightSchoolsModel::new();

    // Create autodiff adapter for NUTS
    // 10 parameters: mu, log_tau, and 8 school-specific theta values
    let adapter = NUTSAutodiffAdapter::new(model, 10);

    // Configure NUTS sampler for hierarchical model
    let config = NutsConfig {
        target_accept_prob: 0.9, // Higher for hierarchical models
        initial_step_size: 0.05, // Smaller for complex geometry
        max_tree_depth: 12,
        use_dense_mass_matrix: false,
        diagonal_preconditioning_iters: 500,
        ..Default::default()
    };

    // Create sampler
    let mut sampler = NutsSampler::new(10, config)?;

    // Run NUTS sampling
    info!("Running NUTS sampler (this may take a minute)...");
    let initial_position = ParameterVector::from_slice(&[0.0; 10]);
    let results = sampler.run(
        initial_position,
        2000, // warmup iterations
        1000, // sampling iterations
        &adapter,
    )?;

    // Analyze results
    info!("NUTS sampling completed!");
    info!("Collected {} samples", results.samples.len());
    info!("Diagnostics: {:?}", results.diagnostics);

    // Extract samples and compute statistics for mu (first parameter)
    if !results.samples.is_empty() {
        let mu_samples: Vec<f64> = results.samples.iter().map(|sample| sample.as_slice()[0]).collect();

        let n_samples = mu_samples.len();
        let mean = mu_samples.iter().sum::<f64>() / n_samples as f64;
        let variance = mu_samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n_samples as f64;
        let std_dev = variance.sqrt();

        info!("\nPosterior Statistics for mu (overall mean effect):");
        info!("  Mean: {:.3}", mean);
        info!("  Std:  {:.3}", std_dev);
    }

    // Note: In the new system, each parameter would need separate analysis
    // This is a simplified version for demonstration

    info!("\nExample completed successfully!");
    info!("The hierarchical model was sampled using the new direct compiler system.");

    Ok(())
}
