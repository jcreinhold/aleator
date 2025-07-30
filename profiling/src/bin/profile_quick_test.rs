//! Quick test binary for verifying profiling setup
//!
//! This binary runs a simple MCMC model to test that profiling
//! infrastructure is working correctly.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use aleator::context::MCMCContext;
use aleator::inference::MCMCConfig;
use aleator::inference::mcmc::{MCMCSampler, MetropolisHastings};
use aleator_core::distributions::{bernoulli, beta};
use pprof::protos::Message;
use std::fs::File;
use std::io::Write;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Quick Samply Test");
    println!("=================");

    // Create results directory
    std::fs::create_dir_all("profiling_results")?;

    let sampler = MetropolisHastings::new(0.1).expect("Valid step size");
    let config = MCMCConfig::new().chains(1).warmup(1000).samples(2000);

    // Start profiling
    let guard = pprof::ProfilerGuardBuilder::default()
        .frequency(1000)
        .blocklist(&["libc", "libsystem", "pthread"])
        .build()?;

    let result = sampler
        .sample(
            |ctx: &mut MCMCContext| {
                let bias = ctx.sample("bias", &beta(1.0f64, 1.0f64))?;

                for i in 0usize..5 {
                    let observation = 1.0f64;
                    ctx.observe(("flip", i), &bernoulli(bias), observation)?;
                }

                Ok(bias)
            },
            config,
        )
        .expect("Sampling should succeed");

    // Generate minimal report
    let report = guard.report().build()?;

    // Save flamegraph
    let mut file = File::create("profiling_results/quick_test_flamegraph.svg")?;
    report.flamegraph(&mut file)?;
    println!("✓ Flamegraph saved to: profiling_results/quick_test_flamegraph.svg");

    // Save protobuf
    let profile = report.pprof()?;
    let mut pb_file = File::create("profiling_results/quick_test.pb")?;
    let mut content = Vec::new();
    profile.encode(&mut content)?;
    pb_file.write_all(&content)?;
    println!("✓ Profile data saved to: profiling_results/quick_test.pb");

    println!("\nResults:");
    println!(
        "  Mean: {:.4}",
        result.samples.iter().sum::<f64>() / result.samples.len() as f64
    );
    println!("  Acceptance: {:.1}%", result.diagnostics.acceptance_rate * 100.0);

    Ok(())
}
