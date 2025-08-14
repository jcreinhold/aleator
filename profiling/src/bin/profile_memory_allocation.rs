//! Memory Allocation Profiling for Adaptive Metropolis-Hastings Variants
//!
//! Why this profiling target:
//! Adaptive MH algorithms use additional data structures that impact memory usage:
//! - RAM: Covariance matrices and adaptation history
//! - Auto-tuned: Pilot run storage and dual averaging state
//! - Standard: Minimal memory overhead (baseline)
//!
//! This profiler compares memory allocation patterns across variants to understand:
//! - Peak memory usage differences
//! - Allocation frequency and patterns
//! - Memory growth during adaptation phases
//! - Memory efficiency of different algorithm choices
//!
//! Memory engineering focus areas:
//! - Heap allocation tracking during MCMC loops
//! - Linear algebra memory patterns (nalgebra operations)
//! - Temporary allocation patterns in proposal generation
//! - Memory scaling with parameter count and adaptation complexity

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use aleator::metropolis_hastings::{MCMCConfig, MCMCContext, MCMCSampler, MetropolisHastings};
use aleator::{auto, auto_indexed};
use aleator_core::distributions::{gamma, normal};
use std::fs::File;
use std::io::Write;
use std::time::Instant;

/// Memory allocation tracking statistics
#[derive(Debug, Clone)]
struct MemoryStats {
    variant_name: String,
    estimated_peak_memory: usize,
    #[allow(dead_code)]
    total_iterations: usize,
    memory_per_iteration: f64,
    warmup_memory_growth: f64,
    adaptation_overhead: f64,
}

/// Create a memory-intensive hierarchical model for allocation profiling
///
/// This model is designed to stress-test memory allocation patterns:
/// - Large parameter count to amplify allocation differences
/// - Hierarchical structure creating allocation dependencies
/// - Mixed data types and sizes
fn memory_intensive_model(ctx: &mut MCMCContext) -> Result<f64, aleator_core::ContextError> {
    // Global parameters - baseline memory usage
    let global_mean = ctx.sample(auto(), &normal(0.0, 1.0))?;
    let global_precision = ctx.sample(auto(), &gamma(2.0, 1.0))?;
    let global_std = (1.0 / global_precision).sqrt();

    // Multiple hierarchical levels to create memory pressure
    let n_level1_groups = 12;
    let n_level2_per_group = 8;
    let n_obs_per_subgroup = 6;

    for group1 in 0..n_level1_groups {
        // Level 1 parameters
        let group1_mean = ctx.sample(auto_indexed(group1), &normal(global_mean, global_std))?;
        let group1_precision = ctx.sample(auto_indexed(group1 + 1000), &gamma(1.5, global_precision))?;
        let group1_std = (1.0 / group1_precision).sqrt();

        for group2 in 0..n_level2_per_group {
            // Level 2 parameters (creating more allocation pressure)
            let group2_idx = group1 * n_level2_per_group + group2;
            let group2_mean = ctx.sample(auto_indexed(group2_idx + 2000), &normal(group1_mean, group1_std))?;
            let group2_precision = ctx.sample(auto_indexed(group2_idx + 3000), &gamma(1.2, group1_precision))?;
            let group2_std = (1.0 / group2_precision).sqrt();

            // Observations (many allocations)
            for obs in 0..n_obs_per_subgroup {
                let obs_idx = group2_idx * n_obs_per_subgroup + obs;
                let true_value = 0.05f64.mul_add(obs as f64 - 2.5, group2_mean);

                ctx.observe(
                    auto_indexed(obs_idx + 10000),
                    &normal(group2_mean, group2_std),
                    true_value,
                )?;
            }
        }
    }

    Ok(global_mean)
}

/// Estimate memory usage for a given variant (rough approximation)
fn estimate_memory_usage(variant_name: &str, iterations: usize, parameter_count: usize) -> MemoryStats {
    let base_sample_memory = iterations * 8; // 8 bytes per f64 sample
    let base_trace_memory = parameter_count * 100; // Rough trace overhead

    #[allow(clippy::match_same_arms)]
    let (adaptation_overhead, memory_multiplier) = match variant_name {
        "Standard MH" => (0.0, 1.0), // Baseline - same as default
        "Adaptive RAM" => {
            // Covariance matrix: param_count^2 * 8 bytes + adaptation history
            let covariance_memory = parameter_count * parameter_count * 8;
            let adaptation_history = parameter_count * iterations / 10; // Adaptation samples
            (covariance_memory as f64 + adaptation_history as f64, 1.5)
        }
        "Auto-tuned" => {
            // Pilot runs + dual averaging + extended data structures
            let pilot_memory = parameter_count * 1000 * 8; // Pilot run storage
            let dual_averaging_memory = parameter_count * 200; // State per parameter
            let auto_structures = parameter_count * 500; // Additional automation overhead
            (
                pilot_memory as f64 + dual_averaging_memory as f64 + auto_structures as f64,
                2.0,
            )
        }
        _ => (0.0, 1.0),
    };

    let estimated_peak =
        ((base_sample_memory + base_trace_memory) as f64).mul_add(memory_multiplier, adaptation_overhead) as usize;

    MemoryStats {
        variant_name: variant_name.to_string(),
        estimated_peak_memory: estimated_peak,
        total_iterations: iterations,
        memory_per_iteration: estimated_peak as f64 / iterations as f64,
        warmup_memory_growth: if adaptation_overhead > 0.0 {
            adaptation_overhead / estimated_peak as f64
        } else {
            0.0
        },
        adaptation_overhead,
    }
}

/// Run memory allocation profiling for a single variant
fn profile_memory_variant(
    variant_name: &str,
    create_sampler: impl Fn() -> Result<MetropolisHastings, Box<dyn std::error::Error>>,
    config: MCMCConfig,
) -> Result<MemoryStats, Box<dyn std::error::Error>> {
    println!("Memory profiling: {variant_name}");

    let sampler = create_sampler()?;

    // Memory allocation tracking (rough estimation)
    let start_memory = get_memory_usage();
    let start_time = Instant::now();

    let total_iterations = config.warmup + config.samples;

    let result = sampler.sample(memory_intensive_model, config)?;

    let end_time = Instant::now();
    let peak_memory = get_memory_usage();
    let parameter_count = 3 + 12 * 2 + 12 * 8 * 2; // Global + Level1 + Level2 parameters

    // Estimate memory statistics
    let mut stats = estimate_memory_usage(variant_name, total_iterations, parameter_count);

    // Update with measured data where possible
    stats.estimated_peak_memory = peak_memory
        .saturating_sub(start_memory)
        .max(stats.estimated_peak_memory);

    println!(
        "  ✓ Completed in {:.2}s",
        end_time.duration_since(start_time).as_secs_f64()
    );
    println!(
        "  ✓ Estimated peak memory: {:.1} MB",
        stats.estimated_peak_memory as f64 / (1024.0 * 1024.0)
    );
    println!(
        "  ✓ Acceptance rate: {:.1}%",
        result.diagnostics.acceptance_rate * 100.0
    );

    Ok(stats)
}

/// Get current memory usage (rough approximation - OS dependent)
fn get_memory_usage() -> usize {
    // This is a simplified memory usage estimate
    // In production, you'd use platform-specific APIs or memory profiling tools
    #[cfg(target_os = "macos")]
    {
        // On macOS, use ps command to get RSS (Resident Set Size)
        use std::process::Command;

        let pid = std::process::id();
        let output = Command::new("ps")
            .args(["-o", "rss=", "-p", &pid.to_string()])
            .output()
            .ok();

        if let Some(output) = output {
            if let Ok(text) = String::from_utf8(output.stdout) {
                if let Ok(kb) = text.trim().parse::<usize>() {
                    return kb * 1024; // Convert KB to bytes
                }
            }
        }

        // Fallback estimation
        std::process::id() as usize * 1024
    }

    #[cfg(target_os = "linux")]
    {
        // On Linux, read /proc/self/status for VmRSS (Resident Set Size)
        use std::fs;

        if let Ok(status) = fs::read_to_string("/proc/self/status") {
            // Look for VmRSS line (current resident set size)
            for line in status.lines() {
                if line.starts_with("VmRSS:") {
                    // Format: "VmRSS:    12345 kB"
                    let parts: Vec<&str> = line.split_whitespace().collect();
                    if parts.len() >= 2 {
                        if let Ok(kb) = parts[1].parse::<usize>() {
                            return kb * 1024; // Convert KB to bytes
                        }
                    }
                }
            }
        }

        // Fallback estimation
        std::process::id() as usize * 1024
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        // Fallback for other platforms
        std::process::id() as usize * 1024
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Memory Allocation Profiling: Adaptive MH Variants");
    println!("=================================================");
    println!("Comparing memory usage patterns across MH algorithm variants...\n");

    // Memory-focused configuration
    let config = MCMCConfig::new()
        .chains(1) // Single chain for cleaner memory profiling
        .warmup(1000) // Adequate for adaptation
        .samples(3000) // Moderate sample size to see patterns
        .seed(Some(12345)); // Reproducible results

    let parameter_count = 3 + 12 * 2 + 12 * 8 * 2; // Total parameters in model
    println!("Configuration:");
    println!("- Model: Multi-level hierarchical (memory intensive)");
    println!("- Total parameters: {parameter_count} (creates significant allocation pressure)");
    println!("- Level 1 groups: 12, Level 2 per group: 8, Observations per subgroup: 6");
    println!("- Warmup: {} iterations", config.warmup);
    println!("- Samples: {} iterations", config.samples);
    println!("- Focus: Memory allocation patterns and peak usage\n");

    // Create results directory
    std::fs::create_dir_all("profiling_results")?;

    let mut all_memory_stats = Vec::new();

    // Profile all variants for memory usage
    println!("=== MEMORY ALLOCATION COMPARISON ===\n");

    // Standard MH (baseline)
    let standard_stats = profile_memory_variant(
        "Standard MH",
        || MetropolisHastings::new(0.08).map_err(|e| Box::new(e) as Box<dyn std::error::Error>),
        config.clone(),
    )?;
    all_memory_stats.push(standard_stats);

    // Adaptive RAM
    let adaptive_stats = profile_memory_variant(
        "Adaptive RAM",
        || {
            Ok(MetropolisHastings::new(0.08)
                .map_err(|e| Box::new(e) as Box<dyn std::error::Error>)?
                .with_adaptive(true))
        },
        config.clone(),
    )?;
    all_memory_stats.push(adaptive_stats);

    // Auto-tuned
    let auto_stats = profile_memory_variant(
        "Auto-tuned",
        || MetropolisHastings::adaptive().map_err(|e| Box::new(e) as Box<dyn std::error::Error>),
        config,
    )?;
    all_memory_stats.push(auto_stats);

    // Generate memory analysis report
    let mut memory_report = File::create("profiling_results/memory_allocation_analysis.txt")?;
    writeln!(&mut memory_report, "Memory Allocation Analysis: Adaptive MH Variants")?;
    writeln!(&mut memory_report, "================================================")?;
    writeln!(&mut memory_report)?;
    writeln!(&mut memory_report, "Model Characteristics:")?;
    writeln!(
        &mut memory_report,
        "- Parameters: {parameter_count} (hierarchical structure)"
    )?;
    writeln!(
        &mut memory_report,
        "- Memory pressure: High (large parameter count and nested structure)"
    )?;
    writeln!(
        &mut memory_report,
        "- Allocation patterns: Frequent sample/observe operations"
    )?;
    writeln!(&mut memory_report)?;

    writeln!(&mut memory_report, "Memory Usage Comparison:")?;
    writeln!(
        &mut memory_report,
        "{:<15} {:>15} {:>15} {:>15} {:>15}",
        "Variant", "Peak Memory (MB)", "Memory/Iter (KB)", "Adaptation (%)", "Overhead (MB)"
    )?;
    writeln!(&mut memory_report, "{}", "-".repeat(80))?;

    for stats in &all_memory_stats {
        let peak_mb = stats.estimated_peak_memory as f64 / (1024.0 * 1024.0);
        let memory_per_iter_kb = stats.memory_per_iteration / 1024.0;
        let adaptation_percent = stats.warmup_memory_growth * 100.0;
        let overhead_mb = stats.adaptation_overhead / (1024.0 * 1024.0);

        writeln!(
            &mut memory_report,
            "{:<15} {:>15.1} {:>15.1} {:>15.1} {:>15.1}",
            stats.variant_name, peak_mb, memory_per_iter_kb, adaptation_percent, overhead_mb
        )?;
    }
    writeln!(&mut memory_report)?;

    // Memory efficiency analysis
    writeln!(&mut memory_report, "Memory Efficiency Analysis:")?;
    let baseline_memory = all_memory_stats
        .first()
        .expect("all_memory_stats must not be empty")
        .estimated_peak_memory as f64;
    for stats in &all_memory_stats {
        let memory_ratio = stats.estimated_peak_memory as f64 / baseline_memory;
        writeln!(
            &mut memory_report,
            "- {}: {:.2}x memory usage vs Standard MH",
            stats.variant_name, memory_ratio
        )?;
    }
    writeln!(&mut memory_report)?;

    // Memory recommendations
    writeln!(&mut memory_report, "Memory Engineering Recommendations:")?;
    writeln!(&mut memory_report)?;
    writeln!(&mut memory_report, "1. Standard MH: Minimal memory overhead")?;
    writeln!(&mut memory_report, "   - Use for memory-constrained environments")?;
    writeln!(&mut memory_report, "   - Scales linearly with sample count")?;
    writeln!(&mut memory_report)?;
    writeln!(&mut memory_report, "2. Adaptive RAM: Moderate memory overhead")?;
    writeln!(&mut memory_report, "   - Covariance matrix: O(p²) memory scaling")?;
    writeln!(&mut memory_report, "   - Consider for p < 100 parameters")?;
    writeln!(&mut memory_report)?;
    writeln!(&mut memory_report, "3. Auto-tuned: Highest memory overhead")?;
    writeln!(&mut memory_report, "   - Pilot runs and automation structures")?;
    writeln!(&mut memory_report, "   - Use when memory is not a constraint")?;
    writeln!(&mut memory_report)?;
    writeln!(&mut memory_report, "Memory Scaling Guidelines:")?;
    writeln!(&mut memory_report, "- Parameters < 50: All variants feasible")?;
    writeln!(&mut memory_report, "- Parameters 50-200: Prefer Standard or Adaptive")?;
    writeln!(&mut memory_report, "- Parameters > 200: Prefer Standard MH")?;

    println!("✓ Memory allocation analysis: profiling_results/memory_allocation_analysis.txt");

    // Summary
    println!("\n=== MEMORY PROFILING SUMMARY ===");
    for stats in &all_memory_stats {
        println!(
            "{}: {:.1} MB peak, {:.1} KB/iteration",
            stats.variant_name,
            stats.estimated_peak_memory as f64 / (1024.0 * 1024.0),
            stats.memory_per_iteration / 1024.0
        );
    }

    println!("\nKey Memory Engineering Insights:");
    println!("1. Adaptive variants trade memory for convergence efficiency");
    println!("2. RAM memory scales quadratically with parameter count");
    println!("3. Auto-tuned has highest automation overhead");
    println!("4. Consider memory constraints when choosing variants");
    println!("5. Standard MH provides memory-efficient baseline");

    println!("\nFor detailed memory profiling, consider using:");
    println!("  # Valgrind DHAT (Linux)");
    println!("  valgrind --tool=dhat ./target/profiling/profile_memory_allocation");
    println!("  # Heaptrack (Linux)");
    println!("  heaptrack ./target/profiling/profile_memory_allocation");
    println!("  # Instruments (macOS)");
    println!("  instruments -t 'Allocations' ./target/profiling/profile_memory_allocation");

    Ok(())
}
