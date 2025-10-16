//! Profile Auto-Tuned Adaptive Metropolis-Hastings
//!
//! Why this profiling target:
//! The auto-tuned variant (`MetropolisHastings::adaptive()`) provides full automation
//! with pilot runs, step size optimization, dual averaging, and extended warmup.
//! This represents the highest computational overhead but requires zero manual tuning.
//!
//! Performance characteristics to examine:
//! - Auto-tuning pilot run overhead (step size grid search)
//! - Dual averaging computational costs during warmup
//! - Extended warmup decision logic overhead
//! - Full RAM covariance adaptation with optimal step sizes
//! - Parameter transformation and bounds checking
//! - Overall automation cost vs manual tuning
//!
//! Expected flamegraph insights:
//! - `find_optimal_step_size` pilot run costs
//! - `StepSizeAdapter` dual averaging operations
//! - `run_tuned_adaptive_chain` vs standard adaptive chain
//! - Automatic warmup extension decision logic
//! - Grid search and statistical convergence checking

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use aleator::metropolis_hastings::{MCMCConfig, MCMCContext, MCMCSampler, MetropolisHastings};
use aleator::{auto, auto_indexed};
use aleator_core::distributions::{beta, gamma, normal};
use aleator_profiling::common;
use pprof::protos::Message;
use std::fs::File;
use std::io::Write;

/// Create a challenging model that benefits from auto-tuning
///
/// This model has:
/// - Mixed parameter scales (some large, some small)
/// - Different constraint types (bounded, positive, unconstrained)
/// - Complex posterior correlations
/// - Multiple modes (challenging for convergence)
///
/// Such complexity makes manual tuning difficult but is handled automatically.
fn challenging_mixed_model(ctx: &mut MCMCContext) -> Result<f64, aleator_core::ContextError> {
    // Unconstrained parameter (large scale)
    let global_bias = ctx.sample(auto(), &normal(10.0, 5.0))?;

    // Bounded parameters (small scale) - these have very different step size needs
    let correlation = ctx.sample(auto(), &beta(2.0, 2.0))?; // [0,1]
    let mixing_weight = ctx.sample(auto(), &beta(1.0, 3.0))?; // [0,1]

    // Positive parameters (medium scale) - different constraint type
    let precision1 = ctx.sample(auto(), &gamma(3.0, 1.0))?; // positive
    let precision2 = ctx.sample(auto(), &gamma(1.0, 2.0))?; // positive

    // Create complex correlations between parameters
    let combined_mean = 5.0f64.mul_add(correlation - 0.5, global_bias);
    let mixture_std1 = (1.0 / precision1).sqrt();
    let mixture_std2 = (1.0 / precision2).sqrt();

    // Multi-modal likelihood (creates challenging posterior geometry)
    let n_observations = 25;
    for i in 0..n_observations {
        let obs_val = if i < n_observations / 2 {
            // First mode
            0.1f64.mul_add(i as f64, combined_mean)
        } else {
            // Second mode (creates multi-modality)
            0.1f64.mul_add((i - n_observations / 2) as f64, combined_mean + 3.0)
        };

        // Mixture likelihood creates complex posterior landscape
        let component = if obs_val < combined_mean + 1.5 {
            normal(combined_mean, mixture_std1)
        } else {
            normal(combined_mean + 3.0, mixture_std2)
        };

        ctx.observe(auto_indexed(i), &component, obs_val)?;
    }

    // Add hierarchical structure for additional complexity
    for group in 0..5 {
        let group_effect = ctx.sample(auto_indexed(group + 100), &normal(0.0, correlation))?;

        // Group-specific observations
        for obs in 0..3 {
            let group_mean = global_bias + group_effect;
            let obs_idx = n_observations + group * 3 + obs;
            let true_val = 0.2f64.mul_add(obs as f64, group_mean);

            ctx.observe(auto_indexed(obs_idx), &normal(group_mean, 1.0), true_val)?;
        }
    }

    // Return a complex combination for tracking
    Ok(global_bias + correlation + mixing_weight)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Auto-Tuned Adaptive MH Profiling");
    println!("=================================");
    println!("Profiling fully automated MCMC with pilot runs and auto-tuning...\n");

    // Create auto-tuned sampler - this triggers all automation
    let sampler = MetropolisHastings::adaptive().expect("Auto-tuned sampler creation should succeed");

    // Moderate configuration - auto-tuning will extend warmup if needed
    let config = MCMCConfig::new()
        .with_chains(1) // Single chain for profiling clarity
        .with_warmup(1500) // Base warmup - may be extended automatically
        .with_samples(6000) // Sufficient samples to see convergence
        .with_seed(Some(12345)); // Reproducible results

    let total_iterations = config.warmup + config.samples;

    println!("Configuration:");
    println!("- Model: Mixed-scale parameters with complex correlations");
    println!("- Parameter types: Unconstrained, bounded [0,1], positive");
    println!("- Total parameters: {} (global) + {} (hierarchical)", 6, 5);
    println!("- Auto-tuning: Pilot runs + dual averaging + adaptive warmup");
    println!("- Base warmup: {} (may be extended)", config.warmup);
    println!("- Sampling iterations: {}", config.samples);
    println!("- Expected: Multi-modal posterior with correlations\n");

    // Create results directory
    std::fs::create_dir_all("profiling_results")?;

    // Start profiling - this will capture all auto-tuning overhead
    let guard = common::create_profiler()?;
    println!(
        "Profiling auto-tuned MCMC with frequency: {}Hz",
        common::get_sampling_frequency()
    );
    println!("This includes pilot runs and adaptation overhead...");

    let start_time = std::time::Instant::now();

    // Run the auto-tuned algorithm - this does everything automatically
    let result = sampler
        .sample(challenging_mixed_model, config)
        .expect("Auto-tuned sampling should succeed");

    let elapsed = start_time.elapsed();

    println!("\nAuto-tuned MCMC completed in {:.2}s", elapsed.as_secs_f64());
    println!("(Includes pilot runs, auto-tuning, and adaptive warmup extension)");
    println!("Generating profiling reports...");

    // Generate comprehensive profiling reports
    let report = guard.report().build()?;

    // Flamegraph for visual analysis of auto-tuning overhead
    let mut file = File::create("profiling_results/auto_tuned_flamegraph.svg")?;
    report.flamegraph(&mut file)?;
    println!("✓ Flamegraph: profiling_results/auto_tuned_flamegraph.svg");

    // Protobuf for detailed analysis
    let profile = report.pprof()?;
    let mut pb_file = File::create("profiling_results/auto_tuned.pb")?;
    let mut content = Vec::new();
    profile.encode(&mut content)?;
    pb_file.write_all(&content)?;
    println!("✓ Profile data: profiling_results/auto_tuned.pb");

    // Detailed performance analysis
    let mut analysis_file = File::create("profiling_results/auto_tuned_analysis.txt")?;
    writeln!(&mut analysis_file, "Auto-Tuned Adaptive MH Performance Analysis")?;
    writeln!(&mut analysis_file, "==========================================")?;
    writeln!(&mut analysis_file)?;
    writeln!(&mut analysis_file, "Model Characteristics:")?;
    writeln!(&mut analysis_file, "- Mixed parameter scales (large, medium, small)")?;
    writeln!(
        &mut analysis_file,
        "- Multiple constraint types (unconstrained, bounded, positive)"
    )?;
    writeln!(&mut analysis_file, "- Complex posterior correlations")?;
    writeln!(&mut analysis_file, "- Multi-modal likelihood structure")?;
    writeln!(
        &mut analysis_file,
        "- {} total parameters with hierarchical structure",
        6 + 5
    )?;
    writeln!(&mut analysis_file)?;
    writeln!(&mut analysis_file, "Auto-Tuning Performance:")?;
    writeln!(&mut analysis_file, "- Total runtime: {:.3}s", elapsed.as_secs_f64())?;
    writeln!(
        &mut analysis_file,
        "- Runtime includes: pilot runs + step size optimization + adaptation"
    )?;

    let iterations_per_sec = total_iterations as f64 / elapsed.as_secs_f64();
    writeln!(
        &mut analysis_file,
        "- Effective iterations per second: {iterations_per_sec:.1}"
    )?;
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

    // Computational efficiency analysis
    let ess_per_total_time = result.diagnostics().ess / elapsed.as_secs_f64();
    writeln!(&mut analysis_file, "Automation Efficiency:")?;
    writeln!(
        &mut analysis_file,
        "- ESS per wall-clock second: {ess_per_total_time:.1}"
    )?;
    writeln!(
        &mut analysis_file,
        "- Automation overhead justified by: zero manual tuning"
    )?;
    writeln!(
        &mut analysis_file,
        "- Convergence quality: automatic (no manual diagnostics needed)"
    )?;
    writeln!(&mut analysis_file)?;

    // Sample quality analysis
    if !result.samples().is_empty() {
        let mean = result.samples().iter().sum::<f64>() / result.samples().len() as f64;
        let variance =
            result.samples().iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (result.samples().len() - 1) as f64;
        let min_val = result.samples().iter().fold(f64::INFINITY, |a, &b| a.min(b));
        let max_val = result.samples().iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));

        writeln!(&mut analysis_file, "Posterior Sample Quality:")?;
        writeln!(&mut analysis_file, "- Sample count: {}", result.samples().len())?;
        writeln!(&mut analysis_file, "- Posterior mean: {mean:.4}")?;
        writeln!(&mut analysis_file, "- Posterior std: {:.4}", variance.sqrt())?;
        writeln!(&mut analysis_file, "- Sample range: [{min_val:.3}, {max_val:.3}]")?;
        writeln!(
            &mut analysis_file,
            "- ESS ratio: {:.3}",
            result.diagnostics().ess / result.samples().len() as f64
        )?;
    }

    println!("✓ Performance analysis: profiling_results/auto_tuned_analysis.txt");

    // Generate text-based profiling reports
    common::generate_text_reports(&report, "auto_tuned")?;

    println!("\nProfiling completed! Key performance areas to examine:");
    println!("1. Auto-tuning overhead:");
    println!("   - find_optimal_step_size pilot runs");
    println!("   - Grid search and acceptance rate evaluation");
    println!("   - Step size optimization algorithms");
    println!("2. Dual averaging costs:");
    println!("   - StepSizeAdapter update operations");
    println!("   - Target acceptance rate tracking");
    println!("   - Robbins-Monro averaging calculations");
    println!("3. Adaptive warmup extension:");
    println!("   - Convergence diagnostic checks");
    println!("   - Automatic warmup length decisions");
    println!("   - Stability assessment overhead");
    println!("4. Full automation efficiency:");
    println!("   - Total automation cost vs manual tuning");
    println!("   - ESS per wall-clock time");
    println!("   - Convergence quality vs computational cost");

    println!("\nInteractive analysis:");
    println!("  go tool pprof -http=:8080 profiling_results/auto_tuned.pb");

    println!("\nExpected insights:");
    println!("- Cost-benefit analysis of full automation");
    println!("- Pilot run efficiency and optimization");
    println!("- Dual averaging computational overhead");
    println!("- Parameter space transformation costs");
    println!("- Automatic adaptation vs manual tuning trade-offs");

    Ok(())
}
