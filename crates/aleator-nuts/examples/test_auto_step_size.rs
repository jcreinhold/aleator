//! Test automatic step size finding

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator_autodiff::{GradientContext, api::Normal};
use aleator_core::{ContextError, Program, auto};
use aleator_linalg::ParameterVector;
use aleator_nuts::{config::NutsConfig, integration::NUTSAutodiffAdapter, trajectory::sampler::NutsSampler};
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
        .with_env_filter(EnvFilter::from_default_env().add_directive("aleator_nuts=debug".parse()?))
        .finish();
    tracing::subscriber::set_global_default(subscriber)?;

    println!("=== Testing Automatic Step Size Finding ===\n");

    // Create model and adapter
    let program = SimpleNormal;
    let adapter = NUTSAutodiffAdapter::new(program, 1);

    // Test 1: Without automatic step size finding (default)
    println!("Test 1: Using fixed step size (0.1)");
    let config1 = NutsConfig {
        warmup: 150,
        samples: 100,
        initial_step_size: 0.1,
        find_reasonable_step_size: false,
        ..Default::default()
    };

    let mut sampler1 = NutsSampler::new(1, config1)?;
    let initial_position = ParameterVector::from_slice(&[0.0]);
    let results1 = sampler1.run(initial_position.clone(), 150, 100, &adapter)?;

    let samples1: Vec<f64> = results1.samples.iter().map(|s| s.as_slice()[0]).collect();
    let mean1 = samples1.iter().sum::<f64>() / samples1.len() as f64;
    let std1 = (samples1.iter().map(|&x| (x - mean1).powi(2)).sum::<f64>() / samples1.len() as f64).sqrt();

    println!("  Final step size: {:.6}", results1.final_step_size);
    println!("  Mean: {mean1:.6}, Std: {std1:.6}");
    println!("  Divergences: {}", results1.diagnostics.n_divergent);
    println!(
        "  Mean accept rate: {:.1}%\n",
        results1.diagnostics.mean_accept_stat * 100.0
    );

    // Test 2: With automatic step size finding
    println!("Test 2: Using automatic step size finding (starting from 0.001)");
    let config2 = NutsConfig {
        warmup: 150,
        samples: 100,
        initial_step_size: 0.001,        // Very small initial guess
        find_reasonable_step_size: true, // Enable auto-tuning
        ..Default::default()
    };

    let mut sampler2 = NutsSampler::new(1, config2)?;
    let results2 = sampler2.run(initial_position.clone(), 150, 100, &adapter)?;

    let samples2: Vec<f64> = results2.samples.iter().map(|s| s.as_slice()[0]).collect();
    let mean2 = samples2.iter().sum::<f64>() / samples2.len() as f64;
    let std2 = (samples2.iter().map(|&x| (x - mean2).powi(2)).sum::<f64>() / samples2.len() as f64).sqrt();

    println!("  Final step size: {:.6}", results2.final_step_size);
    println!("  Mean: {mean2:.6}, Std: {std2:.6}");
    println!("  Divergences: {}", results2.diagnostics.n_divergent);
    println!(
        "  Mean accept rate: {:.1}%\n",
        results2.diagnostics.mean_accept_stat * 100.0
    );

    // Test 3: With automatic step size finding from large initial
    println!("Test 3: Using automatic step size finding (starting from 10.0)");
    let config3 = NutsConfig {
        warmup: 150,
        samples: 100,
        initial_step_size: 10.0,         // Very large initial guess
        find_reasonable_step_size: true, // Enable auto-tuning
        ..Default::default()
    };

    let mut sampler3 = NutsSampler::new(1, config3)?;
    let results3 = sampler3.run(initial_position, 150, 100, &adapter)?;

    let samples3: Vec<f64> = results3.samples.iter().map(|s| s.as_slice()[0]).collect();
    let mean3 = samples3.iter().sum::<f64>() / samples3.len() as f64;
    let std3 = (samples3.iter().map(|&x| (x - mean3).powi(2)).sum::<f64>() / samples3.len() as f64).sqrt();

    println!("  Final step size: {:.6}", results3.final_step_size);
    println!("  Mean: {mean3:.6}, Std: {std3:.6}");
    println!("  Divergences: {}", results3.diagnostics.n_divergent);
    println!(
        "  Mean accept rate: {:.1}%",
        results3.diagnostics.mean_accept_stat * 100.0
    );

    println!("\n=== Summary ===");
    println!("All three approaches should produce similar results,");
    println!("but automatic step size finding helps when you don't know");
    println!("what initial step size to use.");

    Ok(())
}
