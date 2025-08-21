#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator_autodiff::GradientContext;
use aleator_autodiff::api::distributions::normal;
use aleator_core::{ContextError, Program};
use aleator_linalg::ParameterVector;
use aleator_nuts::{NutsConfig, NutsSampler, integration::NUTSAutodiffAdapter};

// Simple Gaussian model for testing
#[derive(Clone)]
struct SimpleGaussian;

impl Program<GradientContext> for SimpleGaussian {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<(), ContextError> {
        // Prior: N(0, 2)
        let mu = ctx.sample("mu", &normal(0.0, 2.0))?;

        // Observations: N(mu, 1)
        ctx.observe("obs1", &normal(mu, 1.0), 1.0)?;
        ctx.observe("obs2", &normal(mu, 1.0), 1.5)?;
        ctx.observe("obs3", &normal(mu, 1.0), 2.0)?;
        ctx.observe("obs4", &normal(mu, 1.0), 2.5)?;
        ctx.observe("obs5", &normal(mu, 1.0), 3.0)?;

        Ok(())
    }
}

fn main() {
    println!("=== Debugging NUTS Warmup Process ===\n");

    // Expected posterior: N(1.9048, 0.4364²)
    println!("Expected posterior: N(1.9048, 0.4364²)\n");

    let adapter = NUTSAutodiffAdapter::new(SimpleGaussian, 1);

    // Create sampler with verbose logging
    let config = NutsConfig::default()
        .with_warmup(200) // Minimum for adaptation
        .with_samples(100)
        .with_seed(42);

    let mut sampler = NutsSampler::new(1, config).expect("Failed to create sampler");

    // Run with initial position
    let initial = ParameterVector::from_slice(&[0.0]);

    println!("Starting NUTS sampling with initial position: {:?}", initial.as_slice());
    println!("Running {} warmup iterations...\n", 200);

    let results = sampler
        .run(initial.clone(), 200, 100, &adapter)
        .expect("NUTS sampling failed");

    // Check step size after warmup
    println!("\nPost-warmup diagnostics:");
    println!("  Final step size: {:.6}", results.final_step_size);
    let accept_rate = results.diagnostics.mean_accept_stat * 100.0;
    println!("  Acceptance rate: {accept_rate:.2}%");

    // Check sample statistics
    let samples: Vec<f64> = results.samples.iter().map(|v| v[0]).collect();
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    let variance = samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / samples.len() as f64;
    let std = variance.sqrt();

    println!("\nSample statistics:");
    println!("  Mean: {mean:.4} (expected: 1.9048)");
    println!("  Std:  {std:.4} (expected: 0.4364)");

    // Check if samples are in unconstrained or constrained space
    println!("\nFirst 10 samples:");
    for (i, sample) in samples.iter().take(10).enumerate() {
        println!("  Sample {i}: {sample:.4}");
    }

    // Run again with different initial step size
    println!("\n=== Testing with different initial step size ===\n");

    let config2 = NutsConfig::default()
        .with_warmup(200)
        .with_samples(100)
        .with_seed(42)
        .with_step_size(0.01); // Much smaller initial step

    let mut sampler2 = NutsSampler::new(1, config2).expect("Failed to create sampler");
    let results2 = sampler2.run(initial, 200, 100, &adapter).expect("NUTS sampling failed");

    println!("With initial step size 0.01:");
    println!("  Final step size: {:.6}", results2.final_step_size);
    let accept_rate2 = results2.diagnostics.mean_accept_stat * 100.0;
    println!("  Acceptance rate: {accept_rate2:.2}%");

    let samples2: Vec<f64> = results2.samples.iter().map(|v| v[0]).collect();
    let mean2 = samples2.iter().sum::<f64>() / samples2.len() as f64;
    let variance2 = samples2.iter().map(|x| (x - mean2).powi(2)).sum::<f64>() / samples2.len() as f64;
    let std2 = variance2.sqrt();

    println!("  Mean: {mean2:.4}");
    println!("  Std:  {std2:.4}");
}
