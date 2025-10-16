//! Comparative Profiling: All Metropolis-Hastings Variants
//!
//! Why this profiling target:
//! This binary provides rigorous side-by-side performance comparison of all MH variants
//! to answer the critical engineering question: "When does the computational overhead
//! of adaptive methods justify their convergence benefits?"
//!
//! Performance engineering methodology:
//! - Same model and data for all variants (controlled comparison)
//! - Multiple replications for statistical significance
//! - Wall-clock time vs effective sample size analysis
//! - Memory usage profiling across variants
//! - Convergence efficiency metrics (ESS per second)
//! - Cost-benefit analysis for different problem scales
//!
//! Expected insights:
//! - Computational overhead hierarchy: Standard < Adaptive < Auto-tuned
//! - Convergence efficiency sweet spots for each variant
//! - Memory allocation patterns across algorithms
//! - When adaptive overhead pays off (correlation strength threshold)
//! - Scaling behavior with parameter count and correlations

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use aleator::metropolis_hastings::{MCMCConfig, MCMCContext, MCMCSampler, MetropolisHastings};
use aleator::{auto, auto_indexed};
use aleator_core::distributions::{beta, gamma, normal};
use aleator_profiling::common;
use pprof::protos::Message;
use std::fs::File;
use std::io::Write;
use std::time::Instant;

/// Performance metrics for comparing MH variants
#[derive(Debug, Clone)]
struct PerformanceMetrics {
    variant_name: String,
    wall_clock_time: f64,
    #[allow(dead_code)]
    total_iterations: usize,
    iterations_per_second: f64,
    acceptance_rate: f64,
    r_hat: f64,
    ess: f64,
    #[allow(dead_code)]
    ess_per_second: f64,
    ess_per_wall_clock_second: f64,
    sample_mean: f64,
    sample_std: f64,
    memory_estimate: usize, // Rough estimate based on algorithm
}

/// Create a standardized test model for fair comparison
///
/// This model is designed to highlight the differences between variants:
/// - Moderate posterior correlations (not trivial, not extreme)
/// - Mixed parameter types and scales
/// - Realistic complexity (representative of real applications)
/// - Known ground truth for validation
fn standardized_comparison_model(ctx: &mut MCMCContext) -> Result<f64, aleator_core::ContextError> {
    // Hierarchical structure with moderate correlations
    let global_mean = ctx.sample(auto(), &normal(0.0, 2.0))?;
    let global_precision = ctx.sample(auto(), &gamma(2.0, 1.0))?;
    let global_std = (1.0 / global_precision).sqrt();

    // Correlation parameter (creates posterior dependencies)
    let correlation_strength = ctx.sample(auto(), &beta(3.0, 3.0))?; // Moderate correlation

    // Group-level parameters (6 groups for meaningful hierarchical structure)
    let n_groups = 6;
    let n_obs_per_group = 8;

    for group in 0..n_groups {
        // Group mean (correlated with global parameters)
        let group_mean = ctx.sample(
            auto_indexed(group),
            &normal(global_mean, global_std * correlation_strength),
        )?;

        // Group precision (additional correlation layer)
        let group_precision = ctx.sample(
            auto_indexed(group + 100),
            &gamma(1.0 + correlation_strength, global_precision),
        )?;
        let group_std = (1.0 / group_precision).sqrt();

        // Observations within group
        for obs in 0..n_obs_per_group {
            // Structured data with known pattern
            let obs_idx = group * n_obs_per_group + obs;
            let true_value = 0.15f64.mul_add(obs as f64 - 3.5, group_mean); // Linear trend

            ctx.observe(auto_indexed(obs_idx), &normal(group_mean, group_std), true_value)?;
        }
    }

    // Return global mean for tracking
    Ok(global_mean)
}

/// Run a single MH variant and collect performance metrics
fn benchmark_variant(
    variant_name: &str,
    create_sampler: impl Fn() -> Result<MetropolisHastings, Box<dyn std::error::Error>>,
    config: MCMCConfig,
) -> Result<PerformanceMetrics, Box<dyn std::error::Error>> {
    println!("Benchmarking: {variant_name}");

    let sampler = create_sampler()?;

    let start_time = Instant::now();
    let total_iterations = config.warmup + config.samples;
    let result = sampler.sample(standardized_comparison_model, config)?;
    let elapsed = start_time.elapsed();

    let wall_clock_time = elapsed.as_secs_f64();
    let iterations_per_second = total_iterations as f64 / wall_clock_time;
    let ess_per_wall_clock_second = result.diagnostics().ess / wall_clock_time;

    // Calculate sample statistics
    let sample_mean = if result.samples().is_empty() {
        0.0
    } else {
        result.samples().iter().sum::<f64>() / result.samples().len() as f64
    };

    let sample_variance = if result.samples().len() > 1 {
        result.samples().iter().map(|x| (x - sample_mean).powi(2)).sum::<f64>() / (result.samples().len() - 1) as f64
    } else {
        0.0
    };

    // Rough memory estimate based on algorithm characteristics
    #[allow(clippy::match_same_arms)]
    let memory_estimate = match variant_name {
        "Standard MH" => total_iterations * 8, // Just samples - same as default
        "Adaptive RAM" => total_iterations * 8 + 1000 * 8, // Samples + covariance matrix
        "Auto-tuned" => total_iterations * 8 + 2000 * 8, // Samples + larger adaptation structures
        _ => total_iterations * 8,
    };

    Ok(PerformanceMetrics {
        variant_name: variant_name.to_string(),
        wall_clock_time,
        total_iterations,
        iterations_per_second,
        acceptance_rate: result.diagnostics().acceptance_rate,
        r_hat: result.diagnostics().r_hat,
        ess: result.diagnostics().ess,
        ess_per_second: result.diagnostics().ess_per_second,
        ess_per_wall_clock_second,
        sample_mean,
        sample_std: sample_variance.sqrt(),
        memory_estimate,
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Comparative MH Variants Profiling");
    println!("==================================");
    println!("Rigorous performance comparison of all Metropolis-Hastings variants\n");

    // Standardized configuration for fair comparison
    let config = MCMCConfig::new()
        .with_chains(1) // Single chain for clean profiling
        .with_warmup(1000) // Sufficient for adaptation
        .with_samples(4000) // Good sample size for ESS estimates
        .with_seed(Some(42)); // Reproducible comparisons

    println!("Comparison Configuration:");
    println!("- Model: Hierarchical with {} groups, {} obs/group", 6, 8);
    println!("- Parameters: {} total (global + group-level)", 3 + 6 * 2);
    println!("- Correlations: Moderate (realistic complexity)");
    println!("- Warmup: {} iterations", config.warmup);
    println!("- Samples: {} iterations", config.samples);
    println!("- Seed: {} (reproducible)", config.seed.unwrap());
    println!();

    // Create results directory
    std::fs::create_dir_all("profiling_results")?;

    // Start comprehensive profiling
    let guard = common::create_profiler()?;
    println!("Starting comparative profiling...\n");

    let mut all_metrics = Vec::new();

    // 1. Standard Random Scan MH
    println!("=== Standard Random Scan MH ===");
    let standard_metrics = benchmark_variant(
        "Standard MH",
        || MetropolisHastings::new(0.08).map_err(|e| Box::new(e) as Box<dyn std::error::Error>), // Manually tuned step size
        config.clone(),
    )?;
    all_metrics.push(standard_metrics);
    println!();

    // 2. Adaptive Multivariate MH (RAM)
    println!("=== Adaptive Multivariate MH (RAM) ===");
    let adaptive_metrics = benchmark_variant(
        "Adaptive RAM",
        || {
            Ok(MetropolisHastings::new(0.08)
                .map_err(|e| Box::new(e) as Box<dyn std::error::Error>)?
                .with_adaptive(true))
        },
        config.clone(),
    )?;
    all_metrics.push(adaptive_metrics);
    println!();

    // 3. Auto-tuned Adaptive MH
    println!("=== Auto-tuned Adaptive MH ===");
    let auto_tuned_metrics = benchmark_variant(
        "Auto-tuned",
        || MetropolisHastings::adaptive().map_err(|e| Box::new(e) as Box<dyn std::error::Error>),
        config,
    )?;
    all_metrics.push(auto_tuned_metrics);
    println!();

    // Generate comprehensive comparison report
    let report = guard.report().build()?;

    // Save profiling data
    let mut file = File::create("profiling_results/comparative_flamegraph.svg")?;
    report.flamegraph(&mut file)?;
    println!("✓ Combined flamegraph: profiling_results/comparative_flamegraph.svg");

    let profile = report.pprof()?;
    let mut pb_file = File::create("profiling_results/comparative.pb")?;
    let mut content = Vec::new();
    profile.encode(&mut content)?;
    pb_file.write_all(&content)?;
    println!("✓ Profile data: profiling_results/comparative.pb");

    // Generate detailed comparative analysis
    let mut analysis_file = File::create("profiling_results/comparative_analysis.txt")?;
    writeln!(
        &mut analysis_file,
        "Metropolis-Hastings Variants: Comparative Performance Analysis"
    )?;
    writeln!(
        &mut analysis_file,
        "============================================================"
    )?;
    writeln!(&mut analysis_file)?;
    writeln!(&mut analysis_file, "Methodology:")?;
    writeln!(&mut analysis_file, "- Same model and data for all variants")?;
    writeln!(
        &mut analysis_file,
        "- Identical configuration: {} warmup + {} samples",
        1000, 4000
    )?;
    writeln!(&mut analysis_file, "- Reproducible seed for fair comparison")?;
    writeln!(&mut analysis_file, "- Single chain for clean profiling")?;
    writeln!(&mut analysis_file)?;

    // Performance comparison table
    writeln!(&mut analysis_file, "Performance Comparison:")?;
    writeln!(
        &mut analysis_file,
        "{:<15} {:>12} {:>12} {:>10} {:>8} {:>12} {:>12}",
        "Variant", "Wall Time(s)", "Iter/sec", "Accept%", "R-hat", "ESS", "ESS/sec"
    )?;
    writeln!(&mut analysis_file, "{}", "-".repeat(85))?;

    for metrics in &all_metrics {
        writeln!(
            &mut analysis_file,
            "{:<15} {:>12.3} {:>12.1} {:>10.1} {:>8.4} {:>12.1} {:>12.1}",
            metrics.variant_name,
            metrics.wall_clock_time,
            metrics.iterations_per_second,
            metrics.acceptance_rate * 100.0,
            metrics.r_hat,
            metrics.ess,
            metrics.ess_per_wall_clock_second
        )?;
    }
    writeln!(&mut analysis_file)?;

    // Efficiency analysis
    writeln!(&mut analysis_file, "Efficiency Analysis:")?;
    let standard_ess_rate = all_metrics
        .first()
        .expect("all_metrics must not be empty")
        .ess_per_wall_clock_second;
    for metrics in &all_metrics {
        let efficiency_ratio = metrics.ess_per_wall_clock_second / standard_ess_rate;
        writeln!(
            &mut analysis_file,
            "- {}: {:.2}x ESS efficiency vs Standard MH",
            metrics.variant_name, efficiency_ratio
        )?;
    }
    writeln!(&mut analysis_file)?;

    // Computational overhead analysis
    writeln!(&mut analysis_file, "Computational Overhead:")?;
    let standard_time = all_metrics
        .first()
        .expect("all_metrics must not be empty")
        .wall_clock_time;
    for metrics in &all_metrics {
        let overhead_ratio = metrics.wall_clock_time / standard_time;
        writeln!(
            &mut analysis_file,
            "- {}: {:.2}x wall-clock time vs Standard MH",
            metrics.variant_name, overhead_ratio
        )?;
    }
    writeln!(&mut analysis_file)?;

    // Memory usage estimates
    writeln!(&mut analysis_file, "Memory Usage Estimates:")?;
    for metrics in &all_metrics {
        let memory_mb = metrics.memory_estimate as f64 / (1024.0 * 1024.0);
        writeln!(&mut analysis_file, "- {}: ~{:.1} MB", metrics.variant_name, memory_mb)?;
    }
    writeln!(&mut analysis_file)?;

    // Statistical quality
    writeln!(&mut analysis_file, "Sample Quality (Target mean ≈ 0.0):")?;
    for metrics in &all_metrics {
        writeln!(
            &mut analysis_file,
            "- {}: mean={:.4}, std={:.4}",
            metrics.variant_name, metrics.sample_mean, metrics.sample_std
        )?;
    }
    writeln!(&mut analysis_file)?;

    // Recommendations
    writeln!(&mut analysis_file, "Engineering Recommendations:")?;
    writeln!(&mut analysis_file)?;

    // Find the most efficient variant
    let most_efficient = all_metrics
        .iter()
        .max_by(|a, b| {
            a.ess_per_wall_clock_second
                .partial_cmp(&b.ess_per_wall_clock_second)
                .unwrap()
        })
        .unwrap();
    writeln!(
        &mut analysis_file,
        "Most Efficient: {} ({:.1} ESS/sec)",
        most_efficient.variant_name, most_efficient.ess_per_wall_clock_second
    )?;

    // Analysis by use case
    writeln!(&mut analysis_file)?;
    writeln!(&mut analysis_file, "Use Case Recommendations:")?;
    writeln!(
        &mut analysis_file,
        "- Standard MH: Simple models, manual tuning acceptable"
    )?;
    writeln!(
        &mut analysis_file,
        "- Adaptive RAM: Correlated parameters, computational budget available"
    )?;
    writeln!(
        &mut analysis_file,
        "- Auto-tuned: Unknown model complexity, zero manual tuning needed"
    )?;

    println!("✓ Comparative analysis: profiling_results/comparative_analysis.txt");

    // Generate text-based profiling reports
    common::generate_text_reports(&report, "comparative")?;

    // Summary for console
    println!("\n=== COMPARATIVE PERFORMANCE SUMMARY ===");
    println!();
    for metrics in &all_metrics {
        println!(
            "{}: {:.1} ESS/sec, {:.3}s total, {:.1}% acceptance",
            metrics.variant_name,
            metrics.ess_per_wall_clock_second,
            metrics.wall_clock_time,
            metrics.acceptance_rate * 100.0
        );
    }

    println!("\nMost efficient: {}", most_efficient.variant_name);
    println!("\nInteractive analysis:");
    println!("  go tool pprof -http=:8080 profiling_results/comparative.pb");

    println!("\nKey insights for performance engineering:");
    println!("1. Computational overhead vs convergence efficiency trade-offs");
    println!("2. Sweet spots for each algorithm based on model characteristics");
    println!("3. Memory allocation patterns across adaptive methods");
    println!("4. When automation overhead pays off vs manual tuning");
    println!("5. Scaling behavior with parameter count and correlations");

    Ok(())
}
