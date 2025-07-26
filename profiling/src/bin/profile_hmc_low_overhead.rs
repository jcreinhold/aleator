//! Low-overhead pprof-rs profiling to avoid profiler distortion

use aleator::Context;
use aleator::inference::mcmc::hmc::{HMC, HMCConfig};
use aleator::inference::{MCMCConfig, Program};
use aleator_core::backend::burn::BurnBackend;
use aleator_core::backend::{ComputeBackend, TensorOps};
use aleator_core::distributions::{bernoulli, beta};
use burn::backend::{Autodiff, NdArray};
use pprof::ProfilerGuard;
use pprof::protos::Message;
use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::iter::zip;
use std::time::Instant;

type Backend = BurnBackend<Autodiff<NdArray<f64>>>;

/// Simple coin flip model for testing
#[derive(Clone)]
struct CoinFlipModel {
    observations: Vec<bool>,
}

impl CoinFlipModel {
    const fn new(observations: Vec<bool>) -> Self {
        Self { observations }
    }
}

impl Program<Backend> for CoinFlipModel {
    type Output = ();

    fn call(&self, ctx: &mut Context<Backend>) -> Result<Self::Output, aleator::context::ContextError> {
        let bias = ctx.sample("bias", &beta(ctx.backend(), 1.0, 1.0))?;

        for (i, &obs) in zip(
            0u32..u32::try_from(self.observations.len()).unwrap(),
            self.observations.iter(),
        ) {
            ctx.observe(
                ("flip", i),
                &bernoulli(ctx.backend(), bias.as_scalar()),
                ctx.backend().scalar(if obs { 1.0 } else { 0.0 }),
            )?;
        }

        Ok(())
    }
}

fn extract_stack_trace(profile: &pprof::protos::Profile, sample: &pprof::protos::Sample) -> Vec<String> {
    let mut stack_trace = Vec::new();

    for &location_id in &sample.location_id {
        if let Some(location) = profile.location.iter().find(|l| l.id == location_id) {
            for line in &location.line {
                if line.function_id > 0 {
                    if let Some(function) = profile.function.iter().find(|f| f.id == line.function_id) {
                        if function.name > 0 && usize::try_from(function.name).unwrap_or(0) < profile.string_table.len()
                        {
                            let function_name = &profile.string_table[usize::try_from(function.name).unwrap_or(0)];
                            if !function_name.is_empty() {
                                stack_trace.push(function_name.clone());
                            }
                        }
                    }
                }
            }
        }
    }

    stack_trace
}

fn analyze_low_overhead_profile(profile: &pprof::protos::Profile) -> Result<(), Box<dyn std::error::Error>> {
    println!("\n📊 Low-Overhead Profile Analysis:");
    println!("==================================");

    let mut inclusive_function_samples: HashMap<String, i64> = HashMap::new();
    let mut exclusive_function_samples: HashMap<String, i64> = HashMap::new();
    let mut total_samples = 0i64;

    // Create analysis file
    let mut analysis_file = File::create("hmc_low_overhead_analysis.txt")?;
    writeln!(analysis_file, "HMC Low-Overhead Profile Analysis")?;
    writeln!(analysis_file, "==================================\n")?;

    for sample in &profile.sample {
        if let Some(&sample_count) = sample.value.first() {
            total_samples += sample_count;

            let stack_trace = extract_stack_trace(profile, sample);
            let mut functions_in_stack = std::collections::HashSet::new();

            // Find the most meaningful non-profiling frame for exclusive time
            let mut most_meaningful_frame = None;
            for frame in &stack_trace {
                // Skip profiling overhead and utility functions to find meaningful application functions
                if !frame.starts_with("backtrace::")
                    && !frame.starts_with("pprof::")
                    && !frame.starts_with("std::backtrace")
                    && !frame.starts_with("std::")
                    && !frame.starts_with("core::")
                    && !frame.starts_with("alloc::")
                    && !frame.starts_with("hashbrown::")
                    && !frame.contains("::with_parameters") // Skip generic parameter handling
                    && !frame.contains("HashMap") // Skip hash map operations
                    && !frame.contains("Vec<T>") // Skip generic vector operations
                    && !frame.contains("BuildHasher")
                // Skip hash builder operations
                {
                    // This is a meaningful application function
                    most_meaningful_frame = Some(frame.clone());
                    break; // Take the first meaningful frame (closest to stack top)
                }
            }

            // Use the most meaningful frame, or fallback to Context function if none found
            let frame_to_use = most_meaningful_frame.unwrap_or_else(|| {
                // Fallback: find any non-profiling frame
                stack_trace
                    .iter()
                    .find(|f| {
                        !f.starts_with("backtrace::") && !f.starts_with("pprof::") && !f.starts_with("std::backtrace")
                    })
                    .cloned()
                    .unwrap_or_else(|| "unknown".to_string())
            });

            *exclusive_function_samples.entry(frame_to_use).or_insert(0) += sample_count;

            // For inclusive time, filter more aggressively to focus on relevant functions
            for frame in &stack_trace {
                if !frame.starts_with("backtrace::")
                    && !frame.starts_with("pprof::")
                    && !frame.starts_with("std::")
                    && !frame.starts_with("core::")
                    && !frame.starts_with("alloc::")
                {
                    functions_in_stack.insert(frame.clone());
                }
            }

            // Count inclusive time
            for function_name in functions_in_stack {
                *inclusive_function_samples.entry(function_name).or_insert(0) += sample_count;
            }
        }
    }

    // Generate summary focusing on HMC-relevant functions
    writeln!(analysis_file, "Total weighted samples: {total_samples}")?;
    writeln!(analysis_file, "Unique stack traces: {}", profile.sample.len())?;
    writeln!(
        analysis_file,
        "Relevant functions: {}\n",
        inclusive_function_samples.len()
    )?;

    writeln!(
        analysis_file,
        "Top Functions by EXCLUSIVE Time (excluding profiling overhead):"
    )?;
    writeln!(analysis_file, "{}", "-".repeat(90))?;

    let mut sorted_exclusive: Vec<_> = exclusive_function_samples.iter().collect();
    sorted_exclusive.sort_by(|a, b| b.1.cmp(a.1));

    for (function, samples) in &sorted_exclusive {
        let percentage = (**samples as f64 / total_samples as f64) * 100.0;
        writeln!(analysis_file, "{function:<70} {samples:>8} {percentage:>8.2}%")?;
    }

    writeln!(
        analysis_file,
        "\nTop Functions by INCLUSIVE Time (excluding profiling overhead):"
    )?;
    writeln!(analysis_file, "{}", "-".repeat(90))?;

    let mut sorted_inclusive: Vec<_> = inclusive_function_samples.iter().collect();
    sorted_inclusive.sort_by(|a, b| b.1.cmp(a.1));

    for (function, samples) in &sorted_inclusive {
        let percentage = (**samples as f64 / total_samples as f64) * 100.0;
        writeln!(analysis_file, "{function:<70} {samples:>8} {percentage:>8.2}%")?;
    }

    // Console output focusing on HMC components
    println!("\n🔥 Top HMC Functions by EXCLUSIVE Time:");
    println!("{:-<100}", "");
    println!("{:<70} {:>10} {:>8}", "Function", "Samples", "Percent");
    println!("{:-<100}", "");

    for (function, samples) in sorted_exclusive.iter().take(15) {
        let percentage = (**samples as f64 / total_samples as f64) * 100.0;

        // Highlight HMC-related functions
        let display_name = if function.len() > 68 {
            format!("{}...", &function[..65])
        } else {
            (*function).clone()
        };

        // Color-code by component
        let prefix = if function.contains("gradient") || function.contains("autodiff") {
            "🧮 " // Gradient computation
        } else if function.contains("leapfrog") || function.contains("hmc") {
            "🚀 " // HMC algorithm
        } else if function.contains("burn") || function.contains("ndarray") {
            "⚡ " // Backend/tensor operations
        } else if function.contains("sample") || function.contains("observe") {
            "🎲 " // Probabilistic operations
        } else {
            "   "
        };

        println!("{prefix}{display_name:<68} {samples:>10} {percentage:>7.2}%");
    }

    println!("\n📊 HMC Components by INCLUSIVE Time:");
    println!("{:-<100}", "");
    println!("{:<70} {:>10} {:>8}", "Component", "Samples", "Percent");
    println!("{:-<100}", "");

    // Group by major components using EXCLUSIVE samples to avoid double-counting
    let mut component_samples: HashMap<&str, i64> = HashMap::new();
    for (function, samples) in &exclusive_function_samples {
        let component = if function.contains("gradient") || function.contains("autodiff") {
            "Gradient Computation"
        } else if function.contains("leapfrog") || function.contains("hmc") {
            "HMC Algorithm"
        } else if function.contains("burn") || function.contains("ndarray") {
            "Backend/Tensor Operations"
        } else if function.contains("sample") || function.contains("observe") {
            "Probabilistic Operations"
        } else {
            "Other"
        };
        *component_samples.entry(component).or_insert(0) += *samples;
    }

    let mut sorted_components: Vec<_> = component_samples.iter().collect();
    sorted_components.sort_by(|a, b| b.1.cmp(a.1));

    for (component, samples) in sorted_components {
        let percentage = (*samples as f64 / total_samples as f64) * 100.0;
        println!("{component:<70} {samples:>10} {percentage:>7.2}%");
    }

    println!("\n📈 Profile Statistics (Low Overhead):");
    println!("  Total samples: {total_samples}");
    println!("  Relevant functions: {}", inclusive_function_samples.len());
    println!("  Unique stack traces: {}", profile.sample.len());

    println!("\n📁 Analysis saved to: hmc_low_overhead_analysis.txt");

    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Low-Overhead pprof-rs HMC Profiling Analysis");
    println!("===========================================");
    println!("Using low sampling rate to minimize profiler interference");

    let model = CoinFlipModel::new(vec![true, false, true, true, false]);
    let hmc_config = HMCConfig::new().step_size(0.1).num_leapfrog_steps(25);
    let mcmc_config = MCMCConfig::new().chains(1).warmup(1000).samples(2000).seed(Some(42));

    let backend = Backend::new();
    let hmc = HMC::new(hmc_config)?;

    // Use low sampling rate to minimize profiler overhead
    let guard = ProfilerGuard::new(100)?; // 100Hz

    let start = Instant::now();
    let result = hmc.sample(&model, &backend, &mcmc_config)?;
    let elapsed = start.elapsed();

    // Build the report and extract protobuf
    let report = guard.report().build()?;
    let profile = report.pprof()?;

    // Save files
    let mut pb_file = File::create("test_low_overhead_profile.pb")?;
    let mut content = Vec::new();
    profile.encode(&mut content)?;
    pb_file.write_all(&content)?;

    let flamegraph_file = File::create("test_low_overhead_flamegraph.svg")?;
    report.flamegraph(flamegraph_file)?;

    println!("\n📊 Test Results:");
    println!("  ⏱️  Total time: {elapsed:.2?}");
    println!(
        "  🚀 Samples/sec: {:.0}",
        mcmc_config.samples as f64 / elapsed.as_secs_f64()
    );
    println!(
        "  ✅ Acceptance rate: {:.1}%",
        result.diagnostics.acceptance_rate * 100.0
    );

    // Analyze the profile with low overhead focus
    analyze_low_overhead_profile(&profile)?;

    println!("\n📁 Generated Files:");
    println!("  • test_low_overhead_profile.pb - Protobuf profile");
    println!("  • test_low_overhead_flamegraph.svg - Flamegraph");
    println!("  • hmc_low_overhead_analysis.txt - Component analysis");

    println!("\n✅ Low-overhead profiling complete!");
    println!("🎯 Should show actual HMC performance without profiler interference");

    Ok(())
}
