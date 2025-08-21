//! Test NUTS with default configuration (`initial_step_size` = 0.1)

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator_autodiff::{GradientContext, api::Normal};
use aleator_core::{ContextError, Program, auto};
use aleator_linalg::ParameterVector;
use aleator_nuts::{config::NutsConfig, integration::NUTSAutodiffAdapter, trajectory::sampler::NutsSampler};
use tracing::info;
use tracing_subscriber::{EnvFilter, FmtSubscriber};

/// Simple N(0,1) program
#[derive(Clone)]
struct SimpleNormal;

impl Program<GradientContext> for SimpleNormal {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        let dist = Normal::new(0.0, 1.0);
        let _x = ctx.sample(auto(), &dist)?;
        Ok(())
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Set up tracing
    let subscriber = FmtSubscriber::builder()
        .with_env_filter(
            EnvFilter::from_default_env()
                .add_directive("aleator_nuts=info".parse()?)
                .add_directive("debug_with_default_config=info".parse()?),
        )
        .with_target(true)
        .with_line_number(true)
        .with_file(true)
        .finish();

    tracing::subscriber::set_global_default(subscriber)?;

    println!("=== Testing NUTS with Default Configuration ===");

    // Create model and adapter
    let program = SimpleNormal;
    let adapter = NUTSAutodiffAdapter::new(program, 1);

    // Use default configuration (initial_step_size = 0.1)
    let config = NutsConfig::default();
    info!("Using default initial_step_size: {}", config.initial_step_size);

    let mut sampler = NutsSampler::new(1, config)?;

    // Start from origin
    let initial_position = ParameterVector::from_slice(&[0.0]);

    info!("Starting NUTS sampling from position {:?}", initial_position.as_slice());

    // Run a short test
    let warmup = 150; // Minimum required
    let samples = 100; // Just a few samples to test

    let results = sampler.run(initial_position, warmup, samples, &adapter)?;

    println!("\n=== Results with Default Configuration ===");

    let sample_values: Vec<f64> = results.samples.iter().map(|s| s.as_slice()[0]).collect();
    let mean = sample_values.iter().sum::<f64>() / sample_values.len() as f64;
    let variance = sample_values.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / sample_values.len() as f64;
    let std_dev = variance.sqrt();

    println!(
        "Sample mean:       {:.6} (expected: 0.0, bias: {:.6})",
        mean,
        mean.abs()
    );
    println!(
        "Sample std dev:    {:.6} (expected: 1.0, error: {:.6})",
        std_dev,
        (std_dev - 1.0).abs()
    );
    println!(
        "Divergent samples: {}/{}",
        results.diagnostics.n_divergent,
        sample_values.len()
    );
    println!("Mean tree depth:   {:.1}", results.diagnostics.mean_tree_depth);
    println!(
        "Accept rate:       {:.1}%",
        results.diagnostics.mean_accept_stat * 100.0
    );
    println!("Final step size:   {:.6}", results.final_step_size);

    // Check results
    if mean.abs() < 0.1 && (std_dev - 1.0).abs() < 0.2 && results.diagnostics.n_divergent < 5 {
        println!("✅ NUTS sampling working correctly with default configuration!");
    } else {
        println!("❌ Issues detected with default configuration");
    }

    Ok(())
}
