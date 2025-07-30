//! Infer optimal profiling sampling rate using Bayesian inference
//!
//! This models the profiling process probabilistically to find the optimal
//! sampling frequency that maximizes information gain while minimizing overhead.
//!
//! Model:
//! - Overhead increases with sampling frequency (exponential relationship)
//! - Stack capture probability increases with frequency (sigmoid relationship)
//! - Contamination increases with frequency (logistic growth)
//! - Optimal rate balances information vs contamination

#![allow(clippy::indexing_slicing)]

use aleator::IntoAddress;
use aleator::context::MCMCContext;
use aleator::inference::{
    MCMCConfig,
    mcmc::{MCMCSampler, MetropolisHastings},
};
use aleator_core::distributions::{beta, gamma, normal, uniform};
use std::time::Instant;

/// Measure actual overhead at a given sampling frequency
fn measure_overhead(frequency: f64, test_iterations: usize) -> f64 {
    // Baseline without profiling
    let baseline_start = Instant::now();
    let mut sum = 0.0;
    for i in 0..test_iterations {
        sum += (i as f64).sin() * (i as f64).cos();
    }
    let baseline_duration = baseline_start.elapsed();
    std::hint::black_box(sum);

    // With profiling
    let profiled_start = Instant::now();
    let guard = pprof::ProfilerGuardBuilder::default()
        .frequency(frequency as i32)
        .blocklist(&["libc", "libsystem", "pthread"])
        .build()
        .ok();

    let mut sum = 0.0;
    for i in 0..test_iterations {
        sum += (i as f64).sin() * (i as f64).cos();
    }
    let profiled_duration = profiled_start.elapsed();
    std::hint::black_box(sum);

    drop(guard);

    // Calculate overhead percentage
    let overhead =
        (profiled_duration.as_secs_f64() - baseline_duration.as_secs_f64()) / baseline_duration.as_secs_f64() * 100.0;

    overhead.max(0.0) // Ensure non-negative
}

/// Count unique stack traces captured
fn count_unique_stacks(frequency: f64, test_iterations: usize) -> usize {
    let guard = pprof::ProfilerGuardBuilder::default()
        .frequency(frequency as i32)
        .blocklist(&["libc", "libsystem", "pthread"])
        .build()
        .ok();

    if let Some(guard) = guard {
        // Run test workload
        let mut sum = 0.0;
        for i in 0..test_iterations {
            sum += (i as f64).sin() * (i as f64).cos();
            if i % 1000 == 0 {
                std::hint::black_box(sum);
            }
        }

        // Get report and count unique stacks
        if let Ok(report) = guard.report().build() {
            // This is a simplified count - in reality we'd parse the report
            return (report.timing.duration.as_secs_f64() * frequency).min(100.0) as usize;
        }
    }

    0
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Bayesian Inference of Optimal Profiling Sampling Rate");
    println!("=====================================================\n");

    // Collect empirical data
    println!("Collecting empirical measurements...");
    let test_frequencies = vec![10.0, 25.0, 50.0, 99.0, 100.0, 250.0, 500.0, 999.0];
    let test_iterations = 100_000;

    let mut measurements = Vec::new();
    for &freq in &test_frequencies {
        print!("Testing {freq}Hz... ");
        let overhead = measure_overhead(freq, test_iterations);
        let stacks = count_unique_stacks(freq, test_iterations);
        let contamination = if stacks > 0 && overhead > 50.0 {
            100.0
        } else {
            overhead.min(100.0)
        };

        measurements.push((freq, overhead, stacks, contamination));
        println!("overhead: {overhead:.1}%, stacks: {stacks}, contamination: {contamination:.1}%");
    }

    println!("\nRunning Bayesian inference to find optimal rate...");

    // Define the probabilistic model
    let sampler = MetropolisHastings::new(0.1)?;
    let config = MCMCConfig::new().chains(4).warmup(1000).samples(5000);

    let result = sampler.sample(
        |ctx: &mut MCMCContext| {
            // Model parameters with uncertainty

            // Overhead model: overhead = a * exp(b * log(freq))
            let overhead_scale = ctx.sample("overhead_scale", &gamma(2.0, 1.0))?;
            let overhead_exp = ctx.sample("overhead_exp", &normal(0.5, 0.2))?;

            // Stack capture model: stacks = max_stacks / (1 + exp(-k*(freq - f0)))
            let max_stacks = ctx.sample("max_stacks", &uniform(50.0, 200.0))?;
            let capture_rate = ctx.sample("capture_rate", &gamma(2.0, 2.0))?;
            let capture_midpoint = ctx.sample("capture_midpoint", &uniform(10.0, 100.0))?;

            // Contamination threshold
            let contamination_threshold = ctx.sample("contamination_threshold", &beta(2.0, 5.0))?;

            // Observe empirical data
            for (freq, observed_overhead, observed_stacks, observed_contamination) in &measurements {
                // Model overhead with noise
                let predicted_overhead = overhead_scale * (*freq).ln().exp().powf(overhead_exp);
                let overhead_noise = ctx.sample(("overhead_noise", *freq as usize), &gamma(10.0, 0.1))?;
                ctx.observe(
                    ("overhead", *freq as usize),
                    &normal(predicted_overhead, overhead_noise),
                    *observed_overhead,
                )?;

                // Model stack capture
                let sigmoid_input = capture_rate * (freq - capture_midpoint);
                let predicted_stacks = max_stacks / (1.0 + (-sigmoid_input).exp());
                let stack_noise = ctx.sample(("stack_noise", *freq as usize), &gamma(5.0, 0.2))?;
                ctx.observe(
                    ("stacks", *freq as usize),
                    &normal(predicted_stacks, stack_noise),
                    *observed_stacks as f64,
                )?;

                // Model contamination
                let contamination_prob = if predicted_overhead > 50.0 {
                    0.99
                } else {
                    contamination_threshold * (predicted_overhead / 100.0)
                };
                ctx.observe(
                    ("contamination", *freq as usize),
                    &beta(contamination_prob * 10.0, (1.0 - contamination_prob) * 10.0),
                    observed_contamination / 100.0,
                )?;
            }

            // Return a metric we care about - perhaps the capture midpoint
            Ok(capture_midpoint)
        },
        config,
    )?;

    // Analyze posterior to find optimal frequency
    println!("\nPosterior Analysis:");
    println!("==================");

    // Get parameter samples
    let overhead_scales: Vec<f64> = result
        .parameter_samples
        .samples
        .get(&"overhead_scale".into_address())
        .cloned()
        .unwrap_or_default();

    let overhead_exps: Vec<f64> = result
        .parameter_samples
        .samples
        .get(&"overhead_exp".into_address())
        .cloned()
        .unwrap_or_default();

    let max_stacks_samples: Vec<f64> = result
        .parameter_samples
        .samples
        .get(&"max_stacks".into_address())
        .cloned()
        .unwrap_or_default();

    // Find optimal frequency by evaluating utility function
    let candidate_freqs: Vec<f64> = (1..=100).map(f64::from).collect();
    let mut best_freq = 10.0;
    let mut best_utility = f64::NEG_INFINITY;

    for &freq in &candidate_freqs {
        let mut utility_sum = 0.0;
        let n_samples = overhead_scales.len().min(100); // Use subset for speed

        for i in 0..n_samples {
            // Sample from posterior
            let overhead_scale = overhead_scales[i];
            let overhead_exp = overhead_exps[i];
            let max_stacks = max_stacks_samples[i];

            // Predict metrics
            let predicted_overhead = overhead_scale * freq.ln().exp().powf(overhead_exp);
            let predicted_stacks = max_stacks / (1.0 + (-(freq - 50.0)).exp());

            // Utility function: maximize information (stacks) while minimizing overhead
            // Penalize heavily if overhead > 20% or contamination likely
            let utility = if predicted_overhead > 20.0 {
                -predicted_overhead
            } else {
                predicted_overhead.mul_add(-2.0, predicted_stacks)
            };

            utility_sum += utility;
        }

        let mean_utility = utility_sum / n_samples as f64;
        if mean_utility > best_utility {
            best_utility = mean_utility;
            best_freq = freq;
        }
    }

    println!("\nOptimal sampling frequency: {best_freq}Hz");
    println!("Expected utility: {best_utility:.2}");

    // Posterior predictive check
    println!("\nPosterior Predictive at Optimal Frequency:");
    let mean_overhead_scale = overhead_scales.iter().sum::<f64>() / overhead_scales.len() as f64;
    let mean_overhead_exp = overhead_exps.iter().sum::<f64>() / overhead_exps.len() as f64;
    let mean_max_stacks = max_stacks_samples.iter().sum::<f64>() / max_stacks_samples.len() as f64;

    let predicted_overhead = mean_overhead_scale * best_freq.ln().exp().powf(mean_overhead_exp);
    let predicted_stacks = mean_max_stacks / (1.0 + (-(best_freq - 50.0)).exp());

    println!("- Expected overhead: {predicted_overhead:.1}%");
    println!("- Expected unique stacks: {predicted_stacks:.0}");
    println!(
        "- Contamination risk: {}",
        if predicted_overhead > 50.0 { "HIGH" } else { "LOW" }
    );

    // Generate recommendation
    println!("\n📊 Recommendation:");
    println!("==================");
    if best_freq < 50.0 {
        println!("Use sampling frequency: {best_freq}Hz");
        println!("This balances stack capture with minimal overhead.");
        println!("\nFor ultra-optimized code like Aleator, consider:");
        println!("- Manual instrumentation with tracing");
        println!("- Frame-based profiling (tracy)");
        println!("- Criterion benchmarks for specific operations");
    } else {
        println!("⚠️  Standard profiling may not be suitable for this code.");
        println!("The code runs too fast for sampling profilers.");
        println!("\nRecommended alternatives:");
        println!("1. Tracy integration for manual instrumentation");
        println!("2. Criterion benchmarks for statistical analysis");
        println!("3. Hardware performance counters");
    }

    // Save model parameters for reproducibility
    println!("\nSaving inference results...");
    std::fs::write(
        "profiling_results/optimal_sampling_inference.json",
        serde_json::to_string_pretty(&serde_json::json!({
            "optimal_frequency_hz": best_freq,
            "expected_utility": best_utility,
            "model_parameters": {
                "overhead_scale": mean_overhead_scale,
                "overhead_exp": mean_overhead_exp,
                "max_stacks": mean_max_stacks,
            },
            "predictions": {
                "overhead_percent": predicted_overhead,
                "unique_stacks": predicted_stacks,
            },
            "empirical_data": measurements,
        }))?,
    )?;

    Ok(())
}
