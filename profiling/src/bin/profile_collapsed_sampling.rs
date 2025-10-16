//! Profile collapsed sampling performance
//!
//! This profiler compares exact sampling vs proposal-based sampling
//! for discrete parameters to identify bottlenecks.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use aleator::metropolis_hastings::{MCMCConfig, MCMCContext, MCMCSampler, MetropolisHastings};
use aleator::{auto, auto_indexed};
use aleator_core::distributions::{bernoulli, beta, gamma, normal};
use aleator_profiling::common;
use pprof::protos::Message;
use std::fs::File;
use std::io::Write;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Collapsed Sampling Profiling");
    println!("============================");
    println!("Profiling exact vs proposal sampling...\n");

    // Warmup
    println!("Warming up...");
    for _ in 0..1000 {
        let model = |ctx: &mut MCMCContext| -> Result<f64, aleator::ContextError> {
            let p = ctx.sample(auto(), &beta(2.0, 2.0))?;
            for i in 0..10 {
                let obs_value = if i < 7 { 1.0 } else { 0.0 };
                ctx.observe(auto_indexed(i), &bernoulli(p), obs_value)?;
            }
            Ok(p)
        };

        let mcmc = MetropolisHastings::new(0.1).unwrap();
        let config = MCMCConfig::new()
            .with_chains(1)
            .with_warmup(50)
            .with_samples(100)
            .with_seed(Some(42));
        let _ = mcmc.sample(model, config);
    }

    println!("Starting profiling...");

    // Start profiling
    let guard = common::create_profiler()?;
    println!("Using sampling frequency: {}Hz", common::get_sampling_frequency());

    // Mixed continuous-discrete model with collapsed sampling
    for iter in 0..50 {
        let model = |ctx: &mut MCMCContext| -> Result<f64, aleator::ContextError> {
            // Continuous parameters
            let mu = ctx.sample(auto(), &normal(0.0, 1.0))?;
            let sigma = ctx.sample(auto(), &gamma(1.0, 1.0))?;

            // Discrete parameter that should use exact sampling
            let success_prob = ctx.sample(auto(), &beta(2.0, 2.0))?;

            // Mixed observations
            for i in 0..20 {
                // Continuous observations
                ctx.observe(auto_indexed(i), &normal(mu, sigma), 0.0)?;

                // Discrete observations (should trigger exact sampling)
                let obs_value = if i < 14 { 1.0 } else { 0.0 };
                ctx.observe(auto_indexed(i), &bernoulli(success_prob), obs_value)?;
            }

            Ok(success_prob)
        };

        let mcmc = MetropolisHastings::new(0.1).unwrap();
        let config = MCMCConfig::new()
            .with_chains(2)
            .with_warmup(200)
            .with_samples(1000)
            .with_seed(Some(42 + iter));

        let result = mcmc.sample(model, config).unwrap();
        std::hint::black_box(result.samples().len());
    }

    // Generate report
    println!("\nGenerating profiling report...");
    let report = guard.report().build()?;

    // Save flamegraph
    let mut file = File::create("profiling_results/collapsed_sampling_flamegraph.svg")?;
    report.flamegraph(&mut file)?;
    println!("✓ Flamegraph saved to: profiling_results/collapsed_sampling_flamegraph.svg");

    // Save protobuf for pprof analysis
    println!("\nSaving protobuf profile...");
    let profile = report.pprof()?;
    let mut pb_file = File::create("profiling_results/collapsed_sampling.pb")?;
    let mut content = Vec::new();
    profile.encode(&mut content)?;
    pb_file.write_all(&content)?;
    println!("✓ Profile data saved to: profiling_results/collapsed_sampling.pb");

    // Generate text-based reports
    common::generate_text_reports(&report, "collapsed_sampling")?;

    println!("\nFor interactive analysis:");
    println!("  go tool pprof -http=:8080 profiling_results/collapsed_sampling.pb");

    Ok(())
}
