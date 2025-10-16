//! Profile Standard Random Scan Metropolis-Hastings
//!
//! Why this profiling target:
//! The standard MH algorithm provides the baseline for all other variants.
//! This profiler focuses on identifying core bottlenecks in the fundamental
//! random-walk MCMC implementation before considering adaptive improvements.
//!
//! Performance characteristics to examine:
//! - Component-wise proposal generation overhead
//! - Address system performance (auto vs indexed vs static)
//! - Context sample/observe operations in tight loops
//! - Trace storage and `HashMap` operations for moderate parameter counts
//! - Log probability accumulation and acceptance ratio calculations
//! - Memory allocation patterns in standard random walk
//!
//! Expected flamegraph insights:
//! - `MetropolisHastings::sample_chain` core loop efficiency
//! - `auto()` address generation vs `auto_indexed()` performance
//! - Context parameter storage and retrieval costs
//! - Distribution `log_prob` evaluation overhead
//! - Random number generation and proposal acceptance logic

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use aleator::metropolis_hastings::{MCMCConfig, MCMCContext, MCMCSampler, MetropolisHastings};
use aleator::{auto, auto_indexed};
use aleator_core::distributions::{gamma, normal};
use aleator_profiling::common;
use pprof::protos::Message;
use std::fs::File;
use std::io::Write;
use std::time::Instant;

/// Create a realistic hierarchical model for profiling standard MH
///
/// This model is designed to represent typical real-world usage:
/// - Moderate parameter count (not trivial, not extreme)
/// - Hierarchical structure with meaningful correlations
/// - Mixed address types for comprehensive profiling
/// - Realistic data generating process with known structure
fn realistic_hierarchical_model(ctx: &mut MCMCContext) -> Result<f64, aleator_core::ContextError> {
    // Hyperpriors - using auto() addresses for global parameters
    let global_mean = ctx.sample(auto(), &normal(0.0, 2.0))?;
    let global_precision = ctx.sample(auto(), &gamma(2.0, 1.0))?;
    let global_std = (1.0 / global_precision).sqrt();

    // Group-level parameters (8 groups for realistic complexity)
    let n_groups = 8;
    let n_obs_per_group = 15;

    for group in 0..n_groups {
        // Group mean - using auto_indexed() for systematic addressing
        let group_mean = ctx.sample(auto_indexed(group), &normal(global_mean, global_std))?;

        // Group precision - creating hierarchical dependencies
        let group_precision = ctx.sample(auto_indexed(group + 100), &gamma(1.5, global_precision))?;
        let group_std = (1.0 / group_precision).sqrt();

        // Observations within group
        for obs_idx in 0..n_obs_per_group {
            // Structured data with linear trend
            let true_value = 0.08f64.mul_add(obs_idx as f64 - 7.0, group_mean);
            let obs_address = group * n_obs_per_group + obs_idx;

            ctx.observe(auto_indexed(obs_address), &normal(group_mean, group_std), true_value)?;
        }
    }

    // Return global mean for tracking
    Ok(global_mean)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Standard Random Scan MH Profiling");
    println!("==================================");
    println!("Profiling baseline Metropolis-Hastings implementation...\n");

    // Standard MH with manually tuned step size
    let sampler = MetropolisHastings::new(0.1).expect("Valid step size");

    // Optimized configuration for standard MH profiling
    let config = MCMCConfig::new()
        .with_chains(1) // Single chain for clean profiling
        .with_warmup(1500) // Adequate warmup for convergence
        .with_samples(8000) // Good sample size for stable diagnostics
        .with_seed(Some(42)); // Reproducible results

    println!("Configuration:");
    println!("- Model: Hierarchical with {} groups, {} obs/group", 8, 15);
    println!("- Total parameters: {} (global) + {} (group-level)", 2, 8 * 2);
    println!("- Step size: 0.1 (manually tuned)");
    println!("- Warmup iterations: {}", config.warmup);
    println!("- Sampling iterations: {}", config.samples);
    println!("- Total observations: {}\n", 8 * 15);

    // Create results directory
    std::fs::create_dir_all("profiling_results")?;

    // Start profiling with optimized configuration
    let guard = common::create_profiler()?;
    println!(
        "Profiling standard MH with frequency: {}Hz",
        common::get_sampling_frequency()
    );

    let total_iterations = config.warmup + config.samples;
    let start_time = Instant::now();

    // Run the realistic hierarchical model
    let result = sampler
        .sample(realistic_hierarchical_model, config)
        .expect("Standard MH sampling should succeed");

    let elapsed = start_time.elapsed();

    println!("\nStandard MH completed in {:.2}s", elapsed.as_secs_f64());
    println!("Generating profiling reports...");

    // Generate comprehensive profiling reports
    let report = guard.report().build()?;

    // Flamegraph for visual analysis
    let mut file = File::create("profiling_results/standard_mh_flamegraph.svg")?;
    report.flamegraph(&mut file)?;
    println!("✓ Flamegraph: profiling_results/standard_mh_flamegraph.svg");

    // Protobuf for detailed analysis
    let profile = report.pprof()?;
    let mut pb_file = File::create("profiling_results/standard_mh.pb")?;
    let mut content = Vec::new();
    profile.encode(&mut content)?;
    pb_file.write_all(&content)?;
    println!("✓ Profile data: profiling_results/standard_mh.pb");

    // Detailed performance analysis
    let mut analysis_file = File::create("profiling_results/standard_mh_analysis.txt")?;
    writeln!(&mut analysis_file, "Standard Random Scan MH Performance Analysis")?;
    writeln!(&mut analysis_file, "===========================================")?;
    writeln!(&mut analysis_file)?;
    writeln!(&mut analysis_file, "Model Characteristics:")?;
    writeln!(
        &mut analysis_file,
        "- Hierarchical structure: {} groups with {} observations each",
        8, 15
    )?;
    writeln!(
        &mut analysis_file,
        "- Total parameters: {} (2 global + 16 group-level)",
        2 + 8 * 2
    )?;
    writeln!(
        &mut analysis_file,
        "- Address types: auto() for globals, auto_indexed() for groups/observations"
    )?;
    writeln!(
        &mut analysis_file,
        "- Model complexity: Moderate (representative of real applications)"
    )?;
    writeln!(&mut analysis_file)?;
    writeln!(&mut analysis_file, "Performance Results:")?;
    writeln!(&mut analysis_file, "- Total runtime: {:.3}s", elapsed.as_secs_f64())?;
    let iterations_per_sec = total_iterations as f64 / elapsed.as_secs_f64();
    writeln!(&mut analysis_file, "- Iterations per second: {iterations_per_sec:.1}")?;
    writeln!(
        &mut analysis_file,
        "- Final acceptance rate: {:.1}%",
        result.diagnostics().acceptance_rate * 100.0
    )?;
    writeln!(
        &mut analysis_file,
        "- R-hat convergence: {:.4}",
        result.diagnostics().r_hat
    )?;
    writeln!(
        &mut analysis_file,
        "- Effective sample size: {:.1}",
        result.diagnostics().ess
    )?;
    writeln!(
        &mut analysis_file,
        "- ESS per second: {:.1}",
        result.diagnostics().ess_per_second
    )?;
    writeln!(&mut analysis_file)?;

    // Sample quality analysis
    if !result.samples().is_empty() {
        let mean = result.samples().iter().sum::<f64>() / result.samples().len() as f64;
        let variance =
            result.samples().iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (result.samples().len() - 1) as f64;

        writeln!(&mut analysis_file, "Posterior Sample Quality:")?;
        writeln!(&mut analysis_file, "- Sample count: {}", result.samples().len())?;
        writeln!(&mut analysis_file, "- Posterior mean: {mean:.4}")?;
        writeln!(&mut analysis_file, "- Posterior std: {:.4}", variance.sqrt())?;
        writeln!(
            &mut analysis_file,
            "- ESS ratio: {:.3}",
            result.diagnostics().ess / result.samples().len() as f64
        )?;
    }

    println!("✓ Performance analysis: profiling_results/standard_mh_analysis.txt");

    // Generate text-based profiling reports
    common::generate_text_reports(&report, "standard_mh")?;

    println!("\nProfiling completed! Key performance areas to examine:");
    println!("1. Core MCMC loop efficiency:");
    println!("   - MetropolisHastings::sample_chain iteration overhead");
    println!("   - Random walk proposal generation costs");
    println!("   - Acceptance ratio calculation efficiency");
    println!("2. Address system performance:");
    println!("   - auto() vs auto_indexed() generation costs");
    println!("   - Parameter addressing and lookup overhead");
    println!("   - Context storage and retrieval patterns");
    println!("3. Distribution operations:");
    println!("   - normal() and gamma() log_prob evaluation");
    println!("   - Parameter transformation costs");
    println!("   - Numerical stability and computation");
    println!("4. Memory allocation patterns:");
    println!("   - Trace storage and HashMap operations");
    println!("   - Sample storage and accumulation");
    println!("   - Temporary object allocation in tight loops");

    println!("\nInteractive analysis:");
    println!("  go tool pprof -http=:8080 profiling_results/standard_mh.pb");

    println!("\nBaseline performance metrics:");
    println!("- {iterations_per_sec:.1} iterations/sec");
    println!("- {:.1}% acceptance rate", result.diagnostics().acceptance_rate * 100.0);
    println!("- {:.1} ESS/sec", result.diagnostics().ess_per_second);
    println!("\nUse this as baseline for comparing adaptive variants!");

    Ok(())
}
