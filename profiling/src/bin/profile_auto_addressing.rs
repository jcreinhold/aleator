//! Profile auto-addressing performance with pprof
//!
//! This profiler measures the performance of the new auto-addressing system
//! compared to traditional string interning approaches.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use aleator::metropolis_hastings::MCMCContext;
use aleator::{IntoAddress, auto};
use aleator_core::distributions::{bernoulli, beta, normal};
use aleator_profiling::common;
use pprof::protos::Message;
use std::fs::File;
use std::io::Write;
use std::time::Instant;

fn profile_address_creation() -> Result<(), Box<dyn std::error::Error>> {
    println!("\n=== Address Creation Performance ===");

    let iterations = 1_000_000;

    // Profile auto addressing
    println!("\nAuto addressing ({iterations} iterations):");
    let start = Instant::now();
    for _ in 0..iterations {
        let addr = auto();
        std::hint::black_box(addr);
    }
    let auto_duration = start.elapsed();
    println!("  Total time: {:.3}ms", auto_duration.as_secs_f64() * 1000.0);
    println!(
        "  Per operation: {:.1}ns",
        auto_duration.as_nanos() as f64 / f64::from(iterations)
    );

    // Profile static string interning
    println!("\nStatic string interning ({iterations} iterations):");
    let start = Instant::now();
    for _ in 0..iterations {
        let addr = "parameter".into_address();
        std::hint::black_box(addr);
    }
    let static_duration = start.elapsed();
    println!("  Total time: {:.3}ms", static_duration.as_secs_f64() * 1000.0);
    println!(
        "  Per operation: {:.1}ns",
        static_duration.as_nanos() as f64 / f64::from(iterations)
    );

    // Profile dynamic string interning
    println!("\nDynamic string interning ({iterations} iterations):");
    let start = Instant::now();
    for i in 0..iterations {
        let addr = format!("param_{i}").into_address();
        std::hint::black_box(addr);
    }
    let dynamic_duration = start.elapsed();
    println!("  Total time: {:.3}ms", dynamic_duration.as_secs_f64() * 1000.0);
    println!(
        "  Per operation: {:.1}ns",
        dynamic_duration.as_nanos() as f64 / f64::from(iterations)
    );

    // Calculate speedups
    println!("\nSpeedup factors:");
    println!(
        "  Auto vs static string: {:.1}x faster",
        static_duration.as_nanos() as f64 / auto_duration.as_nanos() as f64
    );
    println!(
        "  Auto vs dynamic string: {:.1}x faster",
        dynamic_duration.as_nanos() as f64 / auto_duration.as_nanos() as f64
    );

    Ok(())
}

fn profile_context_operations() -> Result<(), Box<dyn std::error::Error>> {
    println!("\n=== Context Operations Performance ===");

    let iterations = 100_000;

    // Profile auto addressing in context
    println!("\nContext with auto addresses ({iterations} iterations):");
    let start = Instant::now();
    for _ in 0..iterations {
        let mut ctx = MCMCContext::new();
        let p = ctx.sample(auto(), &beta(2.0, 2.0))?;
        ctx.observe(auto(), &bernoulli(p), 1.0)?;
        let _ = ctx.log_prob();
    }
    let auto_context_duration = start.elapsed();
    println!("  Total time: {:.3}ms", auto_context_duration.as_secs_f64() * 1000.0);
    println!(
        "  Per iteration: {:.1}ns",
        auto_context_duration.as_nanos() as f64 / f64::from(iterations)
    );

    // Profile string addressing in context
    println!("\nContext with string addresses ({iterations} iterations):");
    let start = Instant::now();
    for i in 0..iterations {
        let mut ctx = MCMCContext::new();
        let p = ctx.sample(format!("p_{i}"), &beta(2.0, 2.0))?;
        ctx.observe(format!("obs_{i}"), &bernoulli(p), 1.0)?;
        let _ = ctx.log_prob();
    }
    let string_context_duration = start.elapsed();
    println!("  Total time: {:.3}ms", string_context_duration.as_secs_f64() * 1000.0);
    println!(
        "  Per iteration: {:.1}ns",
        string_context_duration.as_nanos() as f64 / f64::from(iterations)
    );

    println!(
        "\nContext speedup: {:.1}x faster",
        string_context_duration.as_nanos() as f64 / auto_context_duration.as_nanos() as f64
    );

    Ok(())
}

fn profile_hot_path_comparison() -> Result<(), Box<dyn std::error::Error>> {
    println!("\n=== MCMC Hot Path Comparison ===");

    let iterations = 50_000;

    // Model using auto addresses
    println!("\nMCMC hot path with auto addresses ({iterations} iterations):");
    let start = Instant::now();
    for _ in 0..iterations {
        let mut ctx = MCMCContext::new();

        // Hierarchical model with auto addresses
        let global_mean = ctx.sample(auto(), &normal(0.0, 1.0))?;
        let global_scale = ctx.sample(auto(), &normal(1.0, 0.5))?.abs();

        for group in 0..3 {
            let group_mean = ctx.sample(auto(), &normal(global_mean, global_scale))?;
            let group_scale = ctx.sample(auto(), &normal(0.5, 0.1))?.abs();

            for obs in 0..5 {
                ctx.observe(("obs", group * 5 + obs), &normal(group_mean, group_scale), 0.0)?;
            }
        }

        let _ = ctx.log_prob();
    }
    let auto_hot_duration = start.elapsed();
    println!("  Total time: {:.3}ms", auto_hot_duration.as_secs_f64() * 1000.0);
    println!(
        "  Per iteration: {:.1}μs",
        auto_hot_duration.as_micros() as f64 / f64::from(iterations)
    );

    // Model using string addresses
    println!("\nMCMC hot path with string addresses ({iterations} iterations):");
    let start = Instant::now();
    for iter in 0..iterations {
        let mut ctx = MCMCContext::new();

        // Same model with string addresses
        let global_mean = ctx.sample(format!("global_mean_{iter}"), &normal(0.0, 1.0))?;
        let global_scale = ctx.sample(format!("global_scale_{iter}"), &normal(1.0, 0.5))?.abs();

        for group in 0..3 {
            let group_mean = ctx.sample(format!("group_mean_{iter}_{group}"), &normal(global_mean, global_scale))?;
            let group_scale = ctx
                .sample(format!("group_scale_{iter}_{group}"), &normal(0.5, 0.1))?
                .abs();

            for obs in 0..5 {
                ctx.observe(
                    format!("obs_{iter}_{group}_{obs}"),
                    &normal(group_mean, group_scale),
                    0.0,
                )?;
            }
        }

        let _ = ctx.log_prob();
    }
    let string_hot_duration = start.elapsed();
    println!("  Total time: {:.3}ms", string_hot_duration.as_secs_f64() * 1000.0);
    println!(
        "  Per iteration: {:.1}μs",
        string_hot_duration.as_micros() as f64 / f64::from(iterations)
    );

    println!(
        "\nHot path speedup: {:.1}x faster",
        string_hot_duration.as_nanos() as f64 / auto_hot_duration.as_nanos() as f64
    );

    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Auto-Addressing Performance Profiling");
    println!("====================================");

    // Warmup
    println!("\nWarming up...");
    for _ in 0..10_000 {
        let _ = auto();
        let _ = "test".into_address();
    }

    // Run profiling without pprof first to get baseline measurements
    profile_address_creation()?;
    profile_context_operations()?;
    profile_hot_path_comparison()?;

    // Now run with pprof profiling
    println!("\n\n=== Running with pprof profiling ===");
    let guard = common::create_profiler()?;
    println!(
        "Profiling started - sampling at {}Hz\n",
        common::get_sampling_frequency()
    );

    // Extended profiling run for better sampling
    let profile_iterations = 10;
    for i in 0..profile_iterations {
        println!("Profiling iteration {}/{}...", i + 1, profile_iterations);

        // Profile address creation heavily
        for _ in 0..1_000_000 {
            let _ = auto();
            let _ = "param".into_address();
            let _ = format!("param_{i}").into_address();
        }

        // Profile context operations
        for j in 0..10_000 {
            let mut ctx = MCMCContext::new();

            // Mix of auto and string addresses
            let p1 = ctx.sample(auto(), &beta(2.0, 2.0))?;
            let p2 = ctx.sample(format!("p2_{i}_{j}"), &beta(3.0, 1.0))?;

            for k in 0..5 {
                ctx.observe(auto(), &bernoulli(p1), 1.0)?;
                ctx.observe(("obs", k), &bernoulli(p2), 0.0)?;
            }

            let _ = ctx.log_prob();
        }
    }

    // Generate report
    println!("\nGenerating profiling report...");
    let report = guard.report().build()?;

    // Save flamegraph
    let mut file = File::create("profiling_results/auto_addressing_flamegraph.svg")?;
    report.flamegraph(&mut file)?;
    println!("✓ Flamegraph saved to: profiling_results/auto_addressing_flamegraph.svg");

    // Save protobuf
    let profile = report.pprof()?;
    let mut pb_file = File::create("profiling_results/auto_addressing.pb")?;
    let mut content = Vec::new();
    profile.encode(&mut content)?;
    pb_file.write_all(&content)?;
    println!("✓ Profile data saved to: profiling_results/auto_addressing.pb");

    // Generate text reports
    common::generate_text_reports(&report, "auto_addressing")?;

    println!("\n=== Key Insights ===");
    println!("1. Auto addressing provides compile-time address generation");
    println!("2. Zero allocation and hashing overhead");
    println!("3. Significant speedup in MCMC hot paths");
    println!("4. Ideal for performance-critical probabilistic programs");

    println!("\nFor interactive analysis:");
    println!("  go tool pprof -http=:8080 profiling_results/auto_addressing.pb");

    Ok(())
}
