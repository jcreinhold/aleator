//! Profile Metropolis-Hastings with hierarchical model
//!
//! Why this profiling target:
//! Hierarchical models represent the most complex use case for MCMC, with
//! many parameters and nested structure. This profiler focuses on a single
//! hierarchical model to identify bottlenecks in real-world usage.
//!
//! Expected flamegraph insights:
//! - Proposal evaluation overhead
//! - `HashMap` operations for large parameter sets
//! - Address generation costs
//! - Log probability accumulation

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use aleator::metropolis_hastings::{MCMCConfig, MCMCContext, MCMCSampler, MetropolisHastings};
use aleator::{auto, auto_indexed};
use aleator_core::distributions::{gamma, normal};
use pprof::protos::Message;
use std::fs::File;
use std::io::Write;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Metropolis-Hastings Hierarchical Model Profile");
    println!("=============================================");
    println!("Profiling complex MCMC workload...\n");

    let sampler = MetropolisHastings::new(0.1).expect("Valid step size");

    // Single configuration for clean profiling
    let config = MCMCConfig::new().chains(1).warmup(1000).samples(10000);

    println!("Running hierarchical model with:");
    println!("- 5 groups");
    println!("- 10 observations per group");
    println!("- 11,000 total MCMC iterations\n");

    // Create results directory
    std::fs::create_dir_all("profiling_results")?;

    // Start profiling
    let guard = pprof::ProfilerGuardBuilder::default()
        .frequency(1000)
        .blocklist(&["libc", "libsystem", "pthread"])
        .build()?;

    // Run the hierarchical model
    let _result = sampler
        .sample(
            |ctx: &mut MCMCContext| {
                // Hyperpriors
                let global_mean = ctx.sample(auto(), &normal(0.0f64, 5.0f64))?;
                let global_std = ctx.sample(auto(), &gamma(2.0f64, 2.0f64))?;

                // Group-level parameters
                for group in 0usize..50 {
                    let group_mean = ctx.sample(auto_indexed(group), &normal(global_mean, global_std))?;

                    // Observations per group
                    for obs_idx in 0usize..100 {
                        let value = 0.1f64.mul_add(obs_idx as f64, group_mean);
                        ctx.observe(auto_indexed(group * 100 + obs_idx), &normal(group_mean, 1.0f64), value)?;
                    }
                }

                Ok(global_mean)
            },
            config,
        )
        .expect("Sampling should succeed");

    // Generate reports
    println!("\nGenerating profiling reports...");
    let report = guard.report().build()?;

    // Flamegraph
    let mut file = File::create("profiling_results/mh_hierarchical_flamegraph.svg")?;
    report.flamegraph(&mut file)?;
    println!("✓ Flamegraph saved to: profiling_results/mh_hierarchical_flamegraph.svg");

    // Protobuf
    let profile = report.pprof()?;
    let mut pb_file = File::create("profiling_results/mh_hierarchical.pb")?;
    let mut content = Vec::new();
    profile.encode(&mut content)?;
    pb_file.write_all(&content)?;
    println!("✓ Profile data saved to: profiling_results/mh_hierarchical.pb");

    // Text report
    let mut text_report = File::create("profiling_results/mh_hierarchical_stacks.txt")?;
    writeln!(&mut text_report, "Metropolis-Hastings Hierarchical Model Stack Traces")?;
    writeln!(&mut text_report, "===================================================")?;
    writeln!(&mut text_report, "5 groups, 10 observations per group")?;
    writeln!(&mut text_report, "1000+10000 iterations")?;
    writeln!(&mut text_report, "\n{report:#?}")?;
    println!("✓ Stack traces saved to: profiling_results/mh_hierarchical_stacks.txt");

    println!("\nKey bottlenecks to examine:");
    println!("- MetropolisHastings::sample_chain");
    println!("- Context sample/observe overhead");
    println!("- Trace HashMap operations");

    Ok(())
}
