//! NUTS Example: Hierarchical Model (Eight Schools)
//!
//! This example demonstrates hierarchical modeling using NUTS with the famous
//! "Eight Schools" dataset. This is a classic example from Bayesian statistics
//! that showcases the benefits of hierarchical modeling.

#![allow(clippy::arithmetic_side_effects)] // Mathematical operations are bounded
#![allow(clippy::indexing_slicing)] // Array indices are compile-time constants

use aleator::autodiff::{GradientContext, InvisibleAutodiffAdapter};
use aleator::metropolis_hastings::linalg::ParameterVector;
use aleator::nuts::{InitializationStrategy, NutsConfig, NutsSampler};
use aleator_core::{Context, ContextError, Program, distributions::normal};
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
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
        let n_schools = self.y_obs.len();

        // Hyperparameters (population-level)
        // mu: overall mean effect across all schools
        let mu = ctx.sample("mu", &normal(0.0, 10.0))?;

        // log(tau): log of between-school standard deviation
        // We use log-transform to ensure tau > 0
        let log_tau = ctx.sample("log_tau", &normal(0.0, 2.0))?;
        let tau = log_tau.exp();

        // School-specific effects
        // theta[j] ~ N(mu, tau) for each school j
        for j in 0..n_schools {
            let theta_j = ctx.sample(("theta", j), &normal(mu, tau))?;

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
    let n_schools = 8;

    // Create autodiff adapter
    // Parameters: mu, log_tau, and 8 school-specific theta values
    let n_params = 2 + n_schools; // mu, log_tau, theta[0..7]
    let adapter = InvisibleAutodiffAdapter::new(model.clone(), n_params);

    // Configure NUTS sampler for hierarchical model
    let config = NutsConfig {
        target_accept_prob: 0.9, // Higher for hierarchical models
        initial_step_size: 0.05, // Smaller for complex geometry
        max_tree_depth: 12,
        use_dense_mass_matrix: true, // Full mass matrix for correlated parameters
        diagonal_preconditioning_iters: 500,
        initialization_strategy: InitializationStrategy::Smart {
            num_chains: 4,
            chain_length: 100,
        },
        enable_divergence_recovery: true,
        ..Default::default()
    };

    // Create sampler
    let mut sampler = NutsSampler::new(n_params, config)?;

    // Initial parameter values
    // Start with reasonable values: mu=0, log_tau=0, theta[j]=0
    let mut initial_values = vec![0.0; n_params];
    initial_values[1] = 0.0; // log_tau = 0 implies tau = 1
    let initial_position = ParameterVector::from_slice(&initial_values);

    // Run NUTS sampling
    info!("Running NUTS sampler (this may take a minute)...");
    let results = sampler.run(
        initial_position,
        2000, // More warmup for hierarchical model
        4000, // More samples for better estimates
        &adapter,
    )?;

    // Analyze results
    info!("\n{}", results.diagnostics.report());

    // Extract posterior samples
    let samples = &results.samples;
    let n_samples = samples.len();

    // Compute posterior statistics for hyperparameters
    let mu_samples: Vec<f64> = samples.iter().map(|s| s.as_slice()[0]).collect();
    let log_tau_samples: Vec<f64> = samples.iter().map(|s| s.as_slice()[1]).collect();
    let tau_samples: Vec<f64> = log_tau_samples.iter().map(|&lt| lt.exp()).collect();

    let mu_mean = mu_samples.iter().sum::<f64>() / n_samples as f64;
    let tau_mean = tau_samples.iter().sum::<f64>() / n_samples as f64;

    info!("\nPopulation-Level Parameters:");
    info!("  μ (overall mean):    {:.2}", mu_mean);
    info!("  τ (between-school):  {:.2}", tau_mean);

    // Compute school-specific estimates
    info!("\nSchool-Specific Treatment Effects:");
    for j in 0..n_schools {
        let theta_samples: Vec<f64> = samples.iter().map(|s| s.as_slice()[2 + j]).collect();
        let theta_mean = theta_samples.iter().sum::<f64>() / n_samples as f64;
        let theta_std =
            (theta_samples.iter().map(|&t| (t - theta_mean).powi(2)).sum::<f64>() / n_samples as f64).sqrt();

        info!(
            "  School {}: {:.2} ± {:.2} (observed: {:.1} ± {:.1})",
            j + 1,
            theta_mean,
            theta_std,
            model.y_obs[j],
            model.sigma_obs[j]
        );
    }

    // Demonstrate shrinkage effect
    info!("\nShrinkage Analysis:");
    info!("Notice how schools with larger standard errors (less precise estimates)");
    info!("are pulled more strongly toward the overall mean (partial pooling).");

    // Calculate shrinkage for each school
    for j in 0..n_schools {
        let theta_samples: Vec<f64> = samples.iter().map(|s| s.as_slice()[2 + j]).collect();
        let theta_mean = theta_samples.iter().sum::<f64>() / n_samples as f64;
        let shrinkage = 1.0 - ((theta_mean - mu_mean) / (model.y_obs[j] - mu_mean)).abs();
        info!(
            "  School {}: {:.1}% shrinkage toward population mean",
            j + 1,
            shrinkage * 100.0
        );
    }

    Ok(())
}
