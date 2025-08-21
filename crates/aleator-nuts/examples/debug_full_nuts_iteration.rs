//! Debug complete NUTS iteration with detailed tracing

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator_autodiff::{GradientContext, api::Normal};
use aleator_core::{ContextError, Program, auto};
use aleator_linalg::ParameterVector;
use aleator_nuts::{
    LogProbabilityModel, config::NutsConfig, integration::NUTSAutodiffAdapter, trajectory::sampler::NutsSampler,
};
use tracing::{info, warn};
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
    // Set up comprehensive tracing to see tree building
    let subscriber = FmtSubscriber::builder()
        .with_env_filter(
            EnvFilter::from_default_env()
                .add_directive("aleator_nuts=debug".parse()?) // Reduce verbosity slightly
                .add_directive("debug_full_nuts_iteration=trace".parse()?),
        )
        .with_target(true)
        .with_line_number(true)
        .with_file(true)
        .finish();

    tracing::subscriber::set_global_default(subscriber)?;

    println!("=== Debugging Complete NUTS Iteration ===");

    // Create model and adapter
    let program = SimpleNormal;
    let adapter = NUTSAutodiffAdapter::new(program, 1);

    println!("\n=== Phase 1: Create NUTS Sampler ===");

    let config = NutsConfig {
        initial_step_size: 0.5, // Use our tested step size
        warmup: 150,            // Minimum required for adaptation
        samples: 5,             // Just a few samples to analyze
        ..Default::default()
    };

    let warmup = config.warmup;
    let samples = config.samples;
    let step_size = config.initial_step_size;

    let dimension = 1;
    let mut sampler = NutsSampler::new(dimension, config)?;

    info!("Created NUTS sampler with step_size={}", step_size);

    println!("\n=== Phase 2: Run NUTS with Detailed Logging ===");

    // Start from the mode for predictable behavior
    let initial_position = ParameterVector::from_slice(&[0.0]);

    info!("Starting NUTS sampling from position {:?}", initial_position.as_slice());

    // Run the sampler - this will show us tree building, acceptance, etc.
    let results = sampler.run(initial_position, warmup, samples, &adapter)?;

    println!("\n=== Phase 3: Analyze Results ===");

    let samples = &results.samples;
    let sample_info = &results.sample_info;
    let diagnostics = &results.diagnostics;

    info!("Collected {} samples", samples.len());
    info!(
        "Diagnostics: accept_rate={:.3}, divergences={}, mean_tree_depth={:.1}",
        diagnostics.mean_accept_stat, diagnostics.n_divergent, diagnostics.mean_tree_depth
    );

    // Print detailed sample analysis
    println!("\n=== Sample-by-Sample Analysis ===");

    for (i, (sample, info)) in samples.iter().zip(sample_info.iter()).enumerate() {
        let x = sample.as_slice()[0];
        let expected_log_p = (-0.5f64).mul_add((2.0 * std::f64::consts::PI).ln(), -(0.5 * x * x));

        // Verify this sample's log probability
        let (actual_log_p, actual_grad) = adapter.log_prob_and_gradient(sample)?;

        println!("Sample {i}: x={x:.6}");
        println!("  Expected log_p: {expected_log_p:.6}");
        println!(
            "  Actual log_p:   {:.6} (diff: {:.2e})",
            actual_log_p,
            (actual_log_p - expected_log_p).abs()
        );
        println!("  Expected grad:  {:.6}", -x);
        println!(
            "  Actual grad:    {:.6} (diff: {:.2e})",
            actual_grad.as_slice()[0],
            (actual_grad.as_slice()[0] - (-x)).abs()
        );
        println!("  Tree depth:     {}", info.tree_depth);
        println!("  Divergent:      {}", info.divergent);
        println!("  Accept stat:    {:.3}", info.accept_stat);
        println!("  Step size:      {:.6}", info.step_size);
        println!("  Energy:         {:.6}", info.energy);

        // Check for bias patterns
        if x.abs() > 0.5 {
            warn!("Sample {} far from mode: x={:.3}", i, x);
        }

        if info.divergent {
            warn!("Sample {} diverged during tree building", i);
        }

        if info.accept_stat < 0.5 {
            warn!("Sample {} has low acceptance: {:.3}", i, info.accept_stat);
        }

        println!();
    }

    // Compute sample statistics
    let values: Vec<f64> = samples.iter().map(|s| s.as_slice()[0]).collect();
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let variance = values.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / values.len() as f64;
    let std_dev = variance.sqrt();

    println!("\n=== Final Statistics ===");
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
    println!("Divergent samples: {}/{}", diagnostics.n_divergent, samples.len());
    println!("Mean tree depth:   {:.1}", diagnostics.mean_tree_depth);
    println!("Accept rate:       {:.1}%", diagnostics.mean_accept_stat * 100.0);

    // Check for systematic bias
    if mean.abs() > 0.01 {
        warn!("❌ Systematic bias detected: mean = {:.6}", mean);
    }

    if (std_dev - 1.0).abs() > 0.1 {
        warn!("❌ Incorrect variance detected: std = {:.6}", std_dev);
    }

    if diagnostics.n_divergent > 0 {
        warn!("❌ Divergences detected: {}", diagnostics.n_divergent);
    }

    println!("\n=== Key Findings ===");
    println!("- Single leapfrog steps are mathematically perfect");
    println!("- Compiler produces exact gradients and log probabilities");
    println!("- Issue must be in tree building, acceptance, or state management");

    if mean.abs() < 0.01 && (std_dev - 1.0).abs() < 0.1 && diagnostics.n_divergent == 0 {
        println!("✅ NUTS sampling appears to be working correctly!");
    } else {
        println!("❌ NUTS sampling shows bias/divergences - debug tree building logic");
    }

    Ok(())
}
