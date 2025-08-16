//! Example demonstrating NUTS sampling with invisible autodiff.
//!
//! This example shows how to use the invisible autodiff system
//! with NUTS for efficient gradient-based sampling.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::doc_markdown)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::uninlined_format_args)]
#![allow(clippy::redundant_clone)]

use aleator::autodiff::GradientContext;
use aleator::autodiff::api::distributions::normal;
use aleator::autodiff::api::values::Value;
use aleator::linalg::ParameterVector;
use aleator::nuts::NUTSAutodiffAdapter;
use aleator::nuts::{NutsConfig, NutsSampler};
use aleator_core::{ContextError, Program};

/// A simple Bayesian linear regression model.
///
/// Model:
/// - Prior: β ~ Normal(0, 1)
/// - Likelihood: y_i ~ Normal(β * x_i, σ)
#[derive(Clone)]
struct BayesianLinearRegression {
    x_data: Vec<f64>,
    y_data: Vec<f64>,
    sigma: f64,
}

impl Program<GradientContext> for BayesianLinearRegression {
    type Output = Value;

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        // Prior on slope parameter
        let beta = ctx.sample("beta", &normal(0.0, 1.0))?;

        // Likelihood for each data point
        for (i, (&x, &y)) in self.x_data.iter().zip(self.y_data.iter()).enumerate() {
            let mean = beta.clone() * x.into();
            ctx.observe(("y", i), &normal(mean, self.sigma), y)?;
        }

        Ok(beta)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("🌰 NUTS with Invisible Autodiff Example");

    // Generate some synthetic data: y = 2x + noise
    let true_beta: f64 = 2.0;
    let x_data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let y_data: Vec<f64> = x_data
        .iter()
        .map(|&x| true_beta.mul_add(x, fastrand::f64().mul_add(0.1, -0.05))) // Small noise
        .collect();

    println!("\n📊 Synthetic Data:");
    println!("  True β = {true_beta}");
    for (x, y) in x_data.iter().zip(&y_data) {
        println!("  x = {x:.1}, y = {y:.2}");
    }

    // Create the model
    let model = BayesianLinearRegression {
        x_data,
        y_data,
        sigma: 0.1,
    };

    // Create NUTS adapter
    let adapter = NUTSAutodiffAdapter::new(model, 1);

    // Configure NUTS
    let config = NutsConfig {
        target_accept_prob: 0.8,
        initial_step_size: 0.1,
        max_tree_depth: 10,
        ..Default::default()
    };

    // Create sampler
    let mut sampler = NutsSampler::new(1, config)?;

    // Initial parameter value
    let initial_position = ParameterVector::from_slice(&[0.0]);

    // Run NUTS sampling
    println!("\n🔄 Running NUTS sampler...");
    let results = sampler.run(
        initial_position,
        500,  // warmup
        1000, // samples
        &adapter,
    )?;

    // Analyze results
    println!("\n📈 Results:");
    println!("{}", results.diagnostics.report());

    // Compute posterior mean
    let samples = &results.samples;
    let posterior_mean: f64 = samples.iter().map(|s| s.as_slice()[0]).sum::<f64>() / samples.len() as f64;

    let posterior_std = (samples
        .iter()
        .map(|s| (s.as_slice()[0] - posterior_mean).powi(2))
        .sum::<f64>()
        / samples.len() as f64)
        .sqrt();

    println!("\n🎯 Parameter Estimates:");
    println!("  True β:      {:.3}", true_beta);
    println!("  Posterior β: {:.3} ± {:.3}", posterior_mean, posterior_std);

    // Check convergence
    if (posterior_mean - true_beta).abs() < 0.1 {
        println!("\n✅ Successfully recovered true parameter!");
    } else {
        println!("\n⚠️  Estimate differs from true value - may need more samples");
    }

    Ok(())
}
