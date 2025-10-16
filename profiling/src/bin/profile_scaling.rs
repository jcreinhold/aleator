//! Profile algorithmic scaling with 100-parameter model
//!
//! Why this profiling target:
//! Large models (100+ parameters) stress the trace storage system and reveal
//! O(n) scaling issues. This profiler focuses on a fixed 100-parameter model
//! to identify bottlenecks that emerge at scale.
//!
//! Expected flamegraph insights:
//! - `HashMap` resize operations
//! - Linear search costs in trace traversal
//! - Memory allocation patterns
//! - Cache miss impact with large working sets

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use aleator::auto_indexed;
use aleator::metropolis_hastings::{MCMCConfig, MCMCContext, MCMCSampler, MetropolisHastings};
use aleator_core::distributions::{bernoulli, beta};
use aleator_profiling::common;
use pprof::protos::Message;
use std::fs::File;
use std::io::Write;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Large Model Scaling Profile");
    println!("==========================");
    println!("Profiling 100-parameter model...\n");

    let mcmc = MetropolisHastings::new(0.1).expect("Valid step size");

    // Fixed configuration for profiling
    let n_params = 100u32;
    let obs_per_param = 10u32;

    let config = MCMCConfig::new().with_chains(1).with_warmup(500).with_samples(2000);

    println!("Model structure:");
    println!("- {n_params} parameters");
    println!("- {obs_per_param} observations per parameter");
    let total_vars = n_params + n_params * obs_per_param;
    let total_iters = config.warmup + config.samples;
    println!("- {total_vars} total variables in trace");
    println!("- {total_iters} MCMC iterations\n");

    // Create results directory
    std::fs::create_dir_all("profiling_results")?;

    // Start profiling with optimal settings
    let guard = common::create_profiler()?;
    println!("Using sampling frequency: {}Hz", common::get_sampling_frequency());

    // Run the large model
    let _result = mcmc
        .sample(
            |ctx: &mut MCMCContext| {
                let mut sum = 0.0f64;

                // Many parameters to stress trace storage
                for p in 0..n_params as usize {
                    let param = ctx.sample(auto_indexed(p), &beta(1.0f64, 1.0f64))?;
                    sum += param;

                    // Many observations to stress HashMap
                    for o in 0..obs_per_param as usize {
                        ctx.observe(
                            auto_indexed(p * (obs_per_param as usize) + o),
                            &bernoulli(param),
                            1.0f64,
                        )?;
                    }
                }

                Ok(sum / f64::from(n_params))
            },
            config,
        )
        .expect("Sampling should succeed");

    // Generate reports
    println!("\nGenerating profiling reports...");
    let report = guard.report().build()?;

    // Flamegraph
    let mut file = File::create("profiling_results/scaling_flamegraph.svg")?;
    report.flamegraph(&mut file)?;
    println!("✓ Flamegraph saved to: profiling_results/scaling_flamegraph.svg");

    // Protobuf
    let profile = report.pprof()?;
    let mut pb_file = File::create("profiling_results/scaling.pb")?;
    let mut content = Vec::new();
    profile.encode(&mut content)?;
    pb_file.write_all(&content)?;
    println!("✓ Profile data saved to: profiling_results/scaling.pb");

    // Generate text-based reports
    common::generate_text_reports(&report, "scaling")?;

    println!("\nKey scalability bottlenecks to examine:");
    println!("- HashMap operations with {total_vars}+ entries");
    println!("- Trace traversal overhead");
    println!("- Memory allocation patterns");

    Ok(())
}
