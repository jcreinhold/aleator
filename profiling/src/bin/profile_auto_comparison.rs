//! Focused comparison between auto addressing and string interning
//!
//! This profiler specifically measures the overhead difference between
//! `auto()` calls and string interning to quantify the performance gain.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use aleator::metropolis_hastings::MCMCContext;
use aleator::{IntoAddress, auto};
use aleator_core::distributions::{bernoulli, beta};
use aleator_profiling::common;
use pprof::protos::Message;
use std::fs::File;
use std::io::Write;
use std::time::Instant;

fn isolated_auto_test() -> Result<(), Box<dyn std::error::Error>> {
    println!("\n=== Isolated Auto Addressing Test ===");
    let iterations = 5_000_000;

    let start = Instant::now();
    for _ in 0..iterations {
        let addr = auto();
        std::hint::black_box(addr);
    }
    let duration = start.elapsed();

    println!(
        "Auto addressing: {:.1}ns per operation",
        duration.as_nanos() as f64 / f64::from(iterations)
    );

    Ok(())
}

fn isolated_string_test() -> Result<(), Box<dyn std::error::Error>> {
    println!("\n=== Isolated String Interning Test ===");
    let iterations = 5_000_000;

    let start = Instant::now();
    for _ in 0..iterations {
        let addr = "parameter".into_address();
        std::hint::black_box(addr);
    }
    let duration = start.elapsed();

    println!(
        "String interning: {:.1}ns per operation",
        duration.as_nanos() as f64 / f64::from(iterations)
    );

    Ok(())
}

fn context_overhead_test() -> Result<(), Box<dyn std::error::Error>> {
    println!("\n=== Context Overhead Comparison ===");
    let iterations = 1_000_000;

    // Auto addressing in context
    let start = Instant::now();
    for _ in 0..iterations {
        let mut ctx = MCMCContext::new();
        let p = ctx.sample(auto(), &beta(2.0, 2.0))?;
        ctx.observe(auto(), &bernoulli(p), 1.0)?;
        std::hint::black_box(ctx.log_prob());
    }
    let auto_context_duration = start.elapsed();

    // String addressing in context
    let start = Instant::now();
    for i in 0..iterations {
        let mut ctx = MCMCContext::new();
        let p = ctx.sample(format!("p_{i}"), &beta(2.0, 2.0))?;
        ctx.observe(format!("obs_{i}"), &bernoulli(p), 1.0)?;
        std::hint::black_box(ctx.log_prob());
    }
    let string_context_duration = start.elapsed();

    println!(
        "Auto context: {:.1}ns per operation",
        auto_context_duration.as_nanos() as f64 / f64::from(iterations)
    );
    println!(
        "String context: {:.1}ns per operation",
        string_context_duration.as_nanos() as f64 / f64::from(iterations)
    );
    println!(
        "Context speedup: {:.1}x",
        string_context_duration.as_nanos() as f64 / auto_context_duration.as_nanos() as f64
    );

    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Auto-Addressing vs String Interning Comparison");
    println!("==============================================");

    // Run baseline tests
    isolated_auto_test()?;
    isolated_string_test()?;
    context_overhead_test()?;

    // Start profiling
    println!("\n=== Profiling Address Creation Comparison ===");
    let guard = common::create_profiler()?;
    println!(
        "Profiling started - sampling at {}Hz\n",
        common::get_sampling_frequency()
    );

    let profile_iterations = 10_000_000;

    // Profile auto addressing exclusively
    println!("Profiling auto addressing...");
    for _ in 0..profile_iterations {
        let addr = auto();
        std::hint::black_box(addr);
    }

    // Profile string interning exclusively
    println!("Profiling string interning...");
    for i in 0..profile_iterations {
        // Mix of static and dynamic strings
        if i % 2 == 0 {
            let addr = "static_param".into_address();
            std::hint::black_box(addr);
        } else {
            let addr = format!("dynamic_{i}").into_address();
            std::hint::black_box(addr);
        }
    }

    // Profile mixed usage in realistic context
    println!("Profiling mixed usage in context...");
    for i in 0..1_000_000 {
        let mut ctx = MCMCContext::new();

        // Mix auto and string addresses
        let p1 = ctx.sample(auto(), &beta(2.0, 2.0))?;
        let p2 = ctx.sample(format!("param_{i}"), &beta(3.0, 1.0))?;

        ctx.observe(auto(), &bernoulli(p1), 1.0)?;
        ctx.observe(("indexed", i), &bernoulli(p2), 0.0)?;

        std::hint::black_box(ctx.log_prob());
    }

    // Generate report
    println!("\nGenerating comparison report...");
    let report = guard.report().build()?;

    // Save flamegraph
    let mut file = File::create("profiling_results/auto_comparison_flamegraph.svg")?;
    report.flamegraph(&mut file)?;
    println!("✓ Flamegraph saved to: profiling_results/auto_comparison_flamegraph.svg");

    // Save protobuf
    let profile = report.pprof()?;
    let mut pb_file = File::create("profiling_results/auto_comparison.pb")?;
    let mut content = Vec::new();
    profile.encode(&mut content)?;
    pb_file.write_all(&content)?;
    println!("✓ Profile data saved to: profiling_results/auto_comparison.pb");

    // Generate text reports
    common::generate_text_reports(&report, "auto_comparison")?;

    println!("\n=== Analysis Summary ===");
    println!("The profiling shows the performance difference between:");
    println!("1. auto() - Compile-time address generation");
    println!("2. String interning - Runtime hash lookup and allocation");
    println!("3. Mixed usage - Realistic application patterns");
    println!("\nLook for the ratio of time spent in:");
    println!("- auto() calls (should be minimal)");
    println!("- intern_string() calls (significant overhead)");
    println!("- Context operations (should favor auto addressing)");

    println!("\nFor detailed analysis:");
    println!("  go tool pprof -http=:8080 profiling_results/auto_comparison.pb");

    Ok(())
}
