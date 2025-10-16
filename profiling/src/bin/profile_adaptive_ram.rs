//! Profile Adaptive Multivariate Metropolis-Hastings (RAM algorithm)
//!
//! Why this profiling target:
//! The Robust Adaptive Metropolis (RAM) algorithm uses multivariate proposals
//! with covariance matrix adaptation during warmup. This profiler focuses on
//! scenarios where adaptive MH shows the greatest benefit: correlated parameters.
//!
//! Performance characteristics to examine:
//! - Covariance matrix computation and decomposition overhead
//! - Multivariate proposal generation vs single-parameter updates
//! - Memory allocation patterns for `DVector` operations
//! - Linear algebra computational costs (Cholesky decomposition)
//! - Cache efficiency of joint parameter updates
//! - RAM adaptation convergence vs computational overhead
//!
//! Expected flamegraph insights:
//! - `nalgebra` linear algebra operations
//! - `RobustAdaptiveMetropolis::adapt` calls
//! - `DVector` allocation and manipulation
//! - Parameter transformation costs (constrained ↔ unconstrained)
//! - Proposal acceptance rate vs computational cost

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use aleator::metropolis_hastings::{MCMCConfig, MCMCContext, MCMCSampler, MetropolisHastings};
use aleator::{CoreDistribution, auto, auto_indexed};
use aleator_core::distributions::{gamma, normal};
use aleator_profiling::common;
use pprof::protos::Message;
use std::fs::File;
use std::io::Write;

/// Create a model with correlated parameters to demonstrate RAM benefits
///
/// This hierarchical model has strong posterior correlations between:
/// - Global mean and individual group means
/// - Global precision and observation precision
///
/// Such correlations make standard MH inefficient but are handled well by RAM.
fn correlated_hierarchical_model(ctx: &mut MCMCContext) -> Result<f64, aleator_core::ContextError> {
    // Global hyperparameters (these will be correlated in the posterior)
    let global_mean = ctx.sample(auto(), &normal(0.0, 2.0))?;
    let global_precision = ctx.sample(auto(), &gamma(1.0, 1.0))?; // Rate parameterization
    let global_std = (1.0 / global_precision).sqrt();

    // Group-level parameters (correlated with global parameters)
    let n_groups = 8;
    let n_obs_per_group = 12;

    let mut _total_log_likelihood = 0.0;

    for group in 0..n_groups {
        // Group mean (correlated with global_mean)
        let group_mean = ctx.sample(auto_indexed(group), &normal(global_mean, global_std))?;

        // Group precision (creates further correlations)
        let group_precision = ctx.sample(auto_indexed(group + 100), &gamma(2.0, global_precision))?;
        let group_std = (1.0 / group_precision).sqrt();

        // Observations within group (creates hierarchical correlations)
        for obs_idx in 0..n_obs_per_group {
            // Simulated data with known structure
            let true_value = 0.1f64.mul_add(obs_idx as f64 - 6.0, group_mean);
            let obs_address = group * n_obs_per_group + obs_idx;

            ctx.observe(auto_indexed(obs_address), &normal(group_mean, group_std), true_value)?;

            // Track likelihood for analysis
            _total_log_likelihood += normal(group_mean, group_std).log_prob(true_value);
        }
    }

    // Return the global mean for tracking
    Ok(global_mean)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Adaptive Multivariate MH (RAM) Profiling");
    println!("=========================================");
    println!("Profiling correlated hierarchical model with RAM algorithm...\n");

    // Create adaptive sampler with step size appropriate for high dimensions
    // RAM will adapt the covariance matrix during warmup
    let sampler = MetropolisHastings::new(0.5) // Larger step size for 18D problem
        .expect("Valid step size")
        .with_adaptive(true);

    // Configuration optimized for RAM:
    // - Longer warmup for covariance adaptation
    // - Moderate sample count to see adaptation benefits
    let config = MCMCConfig::new()
        .with_chains(2) // Single chain for clean profiling
        .with_warmup(2000) // Extended warmup for RAM adaptation
        .with_samples(8000); // Sufficient samples to see benefits

    let warmup = config.warmup;
    let samples = config.samples;
    let total_iterations = warmup + samples;

    println!("Configuration:");
    println!("- Model: Hierarchical with {} groups, {} obs/group", 8, 12);
    println!("- Total parameters: {} (global) + {} (group-level)", 2, 8 * 2);
    println!("- Warmup iterations: {warmup} (RAM adaptation)");
    println!("- Sampling iterations: {samples}");
    println!("- Expected strong posterior correlations\n");

    // Create results directory
    std::fs::create_dir_all("profiling_results")?;

    // Start profiling with optimized settings for adaptive algorithms
    let guard = common::create_profiler()?;
    println!(
        "Profiling adaptive MCMC with sampling frequency: {}Hz",
        common::get_sampling_frequency()
    );

    let start_time = std::time::Instant::now();

    // Run the RAM algorithm
    let result = sampler
        .sample(correlated_hierarchical_model, config)
        .expect("Adaptive sampling should succeed");

    let elapsed = start_time.elapsed();

    println!("\nAdaptive MCMC completed in {:.2}s", elapsed.as_secs_f64());
    println!("Generating profiling reports...");

    // Generate comprehensive profiling reports
    let report = guard.report().build()?;

    // Flamegraph for visual analysis
    let mut file = File::create("profiling_results/adaptive_ram_flamegraph.svg")?;
    report.flamegraph(&mut file)?;
    println!("✓ Flamegraph: profiling_results/adaptive_ram_flamegraph.svg");

    // Protobuf for detailed analysis
    let profile = report.pprof()?;
    let mut pb_file = File::create("profiling_results/adaptive_ram.pb")?;
    let mut content = Vec::new();
    profile.encode(&mut content)?;
    pb_file.write_all(&content)?;
    println!("✓ Profile data: profiling_results/adaptive_ram.pb");

    // Performance summary
    let mut summary_file = File::create("profiling_results/adaptive_ram_summary.txt")?;
    writeln!(&mut summary_file, "Adaptive Multivariate MH (RAM) Performance Summary")?;
    writeln!(&mut summary_file, "==================================================")?;
    writeln!(&mut summary_file)?;
    writeln!(&mut summary_file, "Model Configuration:")?;
    writeln!(&mut summary_file, "- Parameters: {} hierarchical", 2 + 8 * 2)?;
    writeln!(
        &mut summary_file,
        "- Posterior correlations: Strong (hierarchical structure)"
    )?;
    writeln!(&mut summary_file, "- Warmup: {warmup} iterations")?;
    writeln!(&mut summary_file, "- Samples: {samples} iterations")?;
    writeln!(&mut summary_file)?;
    writeln!(&mut summary_file, "Performance Results:")?;
    writeln!(&mut summary_file, "- Total runtime: {:.3}s", elapsed.as_secs_f64())?;
    writeln!(
        &mut summary_file,
        "- Iterations per second: {:.1}",
        total_iterations as f64 / elapsed.as_secs_f64()
    )?;
    writeln!(
        &mut summary_file,
        "- Final acceptance rate: {:.1}%",
        result.diagnostics().acceptance_rate * 100.0
    )?;
    writeln!(
        &mut summary_file,
        "- R-hat convergence: {:.4}",
        result.diagnostics().r_hat
    )?;
    writeln!(
        &mut summary_file,
        "- Effective sample size: {:.1}",
        result.diagnostics().ess
    )?;
    writeln!(
        &mut summary_file,
        "- ESS per second: {:.1}",
        result.diagnostics().ess_per_second
    )?;
    writeln!(&mut summary_file)?;
    writeln!(&mut summary_file, "Sample Statistics:")?;
    if !result.samples().is_empty() {
        let mean = result.samples().iter().sum::<f64>() / result.samples().len() as f64;
        let variance = result.samples().iter().map(|x| (x - mean).powi(2)).sum::<f64>() / result.samples().len() as f64;
        writeln!(&mut summary_file, "- Posterior mean: {mean:.4}")?;
        writeln!(&mut summary_file, "- Posterior std: {:.4}", variance.sqrt())?;
    }
    println!("✓ Performance summary: profiling_results/adaptive_ram_summary.txt");

    // Generate text-based profiling reports
    common::generate_text_reports(&report, "adaptive_ram")?;

    println!("\nKey performance areas to examine:");
    println!("1. Linear algebra overhead:");
    println!("   - nalgebra::DVector operations");
    println!("   - Cholesky decomposition costs");
    println!("   - Matrix-vector multiplication");
    println!("2. RAM adaptation overhead:");
    println!("   - Covariance matrix updates");
    println!("   - Parameter transformation costs");
    println!("   - Proposal generation complexity");
    println!("3. Memory allocation patterns:");
    println!("   - DVector allocations per proposal");
    println!("   - Covariance matrix storage");
    println!("   - Temporary linear algebra objects");

    println!("\nInteractive analysis:");
    println!("  go tool pprof -http=:8080 profiling_results/adaptive_ram.pb");

    println!("\nExpected insights:");
    println!("- Computational overhead vs convergence benefits of RAM");
    println!("- Linear algebra costs in multivariate proposals");
    println!("- Memory efficiency of adaptive covariance storage");
    println!("- Cache performance of joint parameter updates");

    Ok(())
}
