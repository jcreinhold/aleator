//! NUTS Example: Stable Robust Regression
//!
//! Demonstrates using Student-t likelihood for robust regression that is
//! less sensitive to outliers than standard Gaussian regression.

#![allow(clippy::arithmetic_side_effects)] // Mathematical operations are bounded
#![allow(clippy::indexing_slicing)] // Array indices are compile-time constants

use aleator::autodiff::GradientContext;
use aleator::autodiff::api::distributions::{gamma, normal};
use aleator::autodiff::api::values::Value;
use aleator::linalg::ParameterVector;
use aleator::nuts::NUTSAutodiffAdapter;
use aleator::nuts::{NutsConfig, NutsSampler};
use aleator_core::{ContextError, Program};
use tracing::info;

/// Robust regression model using Student-t likelihood.
///
/// The Student-t distribution has heavier tails than the normal distribution,
/// making it more robust to outliers. We implement it using a scale-mixture
/// representation where each observation has its own variance scale.
#[derive(Clone)]
struct RobustRegressionModel {
    x_data: Vec<f64>,
    y_data: Vec<f64>,
    /// Degrees of freedom for Student-t (lower = heavier tails)
    nu: f64,
}

impl RobustRegressionModel {
    fn new() -> Self {
        // Data with outliers
        let x_data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let y_data = vec![
            2.5, 4.8, 7.1, 9.2, 11.5, // Normal observations
            25.0, // Outlier!
            15.8, 17.9, 20.1, 22.3, // Normal observations
        ];

        Self {
            x_data,
            y_data,
            nu: 3.0, // Heavy tails for robustness
        }
    }
}

impl Program<GradientContext> for RobustRegressionModel {
    type Output = Value;

    fn run(&self, ctx: &mut GradientContext) -> Result<Value, ContextError> {
        // Regression coefficients
        let alpha = ctx.sample("alpha", &normal(0.0, 10.0))?;
        let beta = ctx.sample("beta", &normal(0.0, 5.0))?;

        // Global scale parameter (log-transformed for stability)
        let log_sigma = ctx.sample("log_sigma", &normal(0.0, 1.0))?;
        let sigma = log_sigma.exp(None);

        // Student-t likelihood via scale-mixture representation
        // Each observation gets a variance scaling factor
        for (i, (&x, &y)) in self.x_data.iter().zip(&self.y_data).enumerate() {
            // Auxiliary variable for Student-t
            // lambda_i ~ Gamma(nu/2, nu/2)
            let lambda = ctx.sample(("lambda", i), &gamma(self.nu / 2.0, self.nu / 2.0))?;

            // Observation with scaled variance
            // y_i ~ N(alpha + beta*x, sigma/sqrt(lambda_i))
            #[allow(clippy::redundant_clone)] // Value types require clone for reuse
            let mean = beta.clone() * x.into() + alpha.clone();
            #[allow(clippy::redundant_clone)] // Value types require clone for reuse
            let scaled_sigma = sigma.clone() / lambda.sqrt(None);
            ctx.observe(("y", i), &normal(mean, scaled_sigma), y)?;
        }

        Ok(alpha)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Initialize logging
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive("aleator=info".parse()?)
                .add_directive("nuts_stable_regression=info".parse()?),
        )
        .init();

    info!("Starting NUTS Robust Regression Example");

    // Create model
    let model = RobustRegressionModel::new();
    let n_data = model.x_data.len();

    // Parameters: alpha, beta, log_sigma, and lambda[i] for each observation
    let n_params = 3 + n_data;
    let adapter = NUTSAutodiffAdapter::new(model.clone(), n_params);

    // Configure NUTS
    let config = NutsConfig {
        target_accept_prob: 0.85,
        initial_step_size: 0.05,
        max_tree_depth: 10,
        use_dense_mass_matrix: false, // Too many parameters for dense
        ..Default::default()
    };

    // Create sampler
    let mut sampler = NutsSampler::new(n_params, config)?;

    // Initial values
    let mut initial_values = vec![0.0; n_params];
    // Set lambda values to 1.0 initially (no scaling)
    for val in initial_values.iter_mut().skip(3) {
        *val = 1.0;
    }
    let initial_position = ParameterVector::from_slice(&initial_values);

    // Run sampling
    info!("Running NUTS sampler...");
    let results = sampler.run(initial_position, 1000, 2000, &adapter)?;

    info!("\n{}", results.diagnostics.report());

    // Extract results
    let samples = &results.samples;
    let n_samples = samples.len();

    // Compute posterior means
    let alpha_mean: f64 = samples.iter().map(|s| s.as_slice()[0]).sum::<f64>() / n_samples as f64;
    let beta_mean: f64 = samples.iter().map(|s| s.as_slice()[1]).sum::<f64>() / n_samples as f64;
    let sigma_mean: f64 = samples.iter().map(|s| s.as_slice()[2].exp()).sum::<f64>() / n_samples as f64;

    info!("\nRobust Regression Results:");
    info!("  α (intercept): {:.3}", alpha_mean);
    info!("  β (slope):     {:.3}", beta_mean);
    info!("  σ (scale):     {:.3}", sigma_mean);

    // Identify outliers by examining lambda values
    info!("\nOutlier Detection (lambda < 0.5 suggests outlier):");
    for i in 0..n_data {
        let lambda_samples: Vec<f64> = samples.iter().map(|s| s.as_slice()[3 + i]).collect();
        let lambda_mean = lambda_samples.iter().sum::<f64>() / n_samples as f64;

        if lambda_mean < 0.5 {
            info!(
                "  Data point {}: x={:.1}, y={:.1}, λ={:.3} [OUTLIER]",
                i + 1,
                model.x_data[i],
                model.y_data[i],
                lambda_mean
            );
        }
    }

    info!("\nNote: The robust model should identify y=25.0 at x=6.0 as an outlier");
    info!("and estimate slope ≈ 2.2 despite the outlier's presence.");

    Ok(())
}
