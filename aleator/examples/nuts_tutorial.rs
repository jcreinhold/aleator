//! NUTS Tutorial: Bayesian Linear Regression
//!
//! This example demonstrates how to use the No-U-Turn Sampler (NUTS) for
//! Bayesian inference in a linear regression model using the invisible autodiff system.

#![allow(clippy::arithmetic_side_effects)] // Mathematical operations are bounded
#![allow(clippy::indexing_slicing)] // Array indices are compile-time constants

use aleator::autodiff::GradientContext;
use aleator::autodiff::api::distributions::normal;
use aleator::autodiff::api::values::Value;
use aleator::linalg::ParameterVector;
use aleator::nuts::NUTSAutodiffAdapter;
use aleator::nuts::{InitializationStrategy, NutsConfig, NutsSampler};
use aleator_core::{ContextError, Program};
use tracing::{debug, info};

/// Bayesian linear regression model using invisible autodiff.
///
/// Model: y = α + β*x + ε, where ε ~ N(0, σ²)
///
/// We work with log(σ) for numerical stability and to ensure σ > 0.
#[derive(Clone)]
struct LinearRegressionModel {
    x_data: Vec<f64>,
    y_data: Vec<f64>,
}

impl LinearRegressionModel {
    fn new() -> Self {
        Self {
            x_data: vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            y_data: vec![0.8, 2.1, 3.9, 5.2, 7.1, 8.8],
        }
    }
}

impl Program<GradientContext> for LinearRegressionModel {
    type Output = Value;

    fn run(&self, ctx: &mut GradientContext) -> Result<Value, ContextError> {
        // Parameters: [α (intercept), β (slope), log(σ)]
        // We sample these from priors

        // Prior: α ~ N(0, 10) - weakly informative
        let alpha = ctx.sample("alpha", &normal(0.0, 10.0))?;

        // Prior: β ~ N(1, 5) - centered at 1 with moderate uncertainty
        let beta = ctx.sample("beta", &normal(1.0, 5.0))?;

        // Prior: log(σ) ~ N(0, 1) - this ensures σ > 0
        let log_sigma = ctx.sample("log_sigma", &normal(0.0, 1.0))?;
        let sigma = log_sigma.exp(None);

        // Note: Cannot debug print Value types directly in recording mode
        debug!("Model parameters sampled successfully");

        // Likelihood: observe data points
        for (i, (&x, &y)) in self.x_data.iter().zip(&self.y_data).enumerate() {
            #[allow(clippy::redundant_clone)] // Value types require clone for reuse
            let y_pred = beta.clone() * x.into() + alpha.clone();
            #[allow(clippy::redundant_clone)] // Value types require clone for reuse
            ctx.observe(("y", i), &normal(y_pred, sigma.clone()), y)?;
        }

        Ok(alpha) // Return value doesn't affect inference
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Initialize logging
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive("aleator=info".parse()?)
                .add_directive("nuts_tutorial=info".parse()?),
        )
        .init();

    info!("Starting NUTS Tutorial: Bayesian Linear Regression");

    // Create the model
    let model = LinearRegressionModel::new();

    // Create autodiff adapter for NUTS
    // 3 parameters: [alpha, beta, log_sigma]
    let adapter = NUTSAutodiffAdapter::new(model, 3);

    // Configure NUTS sampler
    let config = NutsConfig {
        target_accept_prob: 0.8,
        initial_step_size: 0.1,
        max_tree_depth: 10,
        use_dense_mass_matrix: false, // Use diagonal for this simple model
        diagonal_preconditioning_iters: 500,
        initialization_strategy: InitializationStrategy::Smart {
            num_chains: 4,
            chain_length: 50,
        },
        enable_divergence_recovery: true,
        ..Default::default()
    };

    // Create sampler
    let mut sampler = NutsSampler::new(3, config)?;

    // Initial parameter values: [alpha=0, beta=1, log_sigma=0]
    let initial_position = ParameterVector::from_slice(&[0.0, 1.0, 0.0]);

    // Run NUTS sampling
    info!("Running NUTS sampler...");
    let results = sampler.run(
        initial_position,
        1000, // warmup iterations
        2000, // sampling iterations
        &adapter,
    )?;

    // Analyze results
    info!("\n{}", results.diagnostics.report());

    // Extract posterior samples
    let samples = &results.samples;
    let n_samples = samples.len();

    // Compute posterior means
    let alpha_mean: f64 = samples.iter().map(|s| s.as_slice()[0]).sum::<f64>() / n_samples as f64;
    let beta_mean: f64 = samples.iter().map(|s| s.as_slice()[1]).sum::<f64>() / n_samples as f64;
    let log_sigma_mean: f64 = samples.iter().map(|s| s.as_slice()[2]).sum::<f64>() / n_samples as f64;
    let sigma_mean = log_sigma_mean.exp();

    info!("\nPosterior Estimates:");
    info!("  α (intercept): {:.3}", alpha_mean);
    info!("  β (slope):     {:.3}", beta_mean);
    info!("  σ (noise):     {:.3}", sigma_mean);

    // Compute posterior standard deviations
    let alpha_std = (samples
        .iter()
        .map(|s| (s.as_slice()[0] - alpha_mean).powi(2))
        .sum::<f64>()
        / n_samples as f64)
        .sqrt();
    let beta_std = (samples
        .iter()
        .map(|s| (s.as_slice()[1] - beta_mean).powi(2))
        .sum::<f64>()
        / n_samples as f64)
        .sqrt();
    let log_sigma_std = (samples
        .iter()
        .map(|s| (s.as_slice()[2] - log_sigma_mean).powi(2))
        .sum::<f64>()
        / n_samples as f64)
        .sqrt();

    info!("\nPosterior Uncertainties (std):");
    info!("  α: ± {:.3}", alpha_std);
    info!("  β: ± {:.3}", beta_std);
    info!("  log(σ): ± {:.3}", log_sigma_std);

    // True generating values for comparison (if known)
    info!("\nNote: True linear relationship is approximately y ≈ 0 + 1.7*x + noise");

    Ok(())
}
