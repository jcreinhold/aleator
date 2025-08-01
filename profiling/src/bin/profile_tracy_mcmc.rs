//! Tracy-instrumented MCMC profiling for nanosecond-precision performance analysis.
//!
//! This binary profiles the ultra-optimized delta-based MCMC implementation
//! using tracy frame-based profiling. Traditional sampling profilers fail to
//! capture operations in the 6-20ns range, but tracy provides accurate measurement
//! with minimal overhead (~2.25ns per zone).
//!
//! # Usage
//! ```bash
//! cargo run --bin profile_tracy_mcmc --features tracy --release
//! ```
//!
//! Then connect the Tracy profiler GUI to capture and analyze the trace.

#![allow(clippy::arithmetic_side_effects)]

#[cfg(feature = "tracy")]
use aleator::metropolis_hastings::context::MCMCContext;
#[cfg(feature = "tracy")]
use aleator_core::distributions::{bernoulli, beta};

/// Model: Beta-Bernoulli conjugate for delta optimization profiling.
///
/// This model is chosen because:
/// 1. It exercises both continuous (Beta) and discrete (Bernoulli) distributions
/// 2. Multiple observations stress-test trace operations
/// 3. Simple enough to isolate MCMC overhead from model complexity
#[cfg(feature = "tracy")]
fn beta_bernoulli_model(ctx: &mut MCMCContext) -> Result<f64, aleator::ContextError> {
    // Add model-level zone
    let _model_zone = tracy_client::span!("model_execution");

    // Sample theta from Beta(2, 2) prior
    let theta = {
        let _theta_zone = tracy_client::span!("model_sample_theta");
        ctx.sample("theta", &beta(2.0, 2.0))?
    };

    // Observe 10 Bernoulli trials
    {
        let _obs_zone = tracy_client::span!("model_observations");
        for i in 0..10 {
            let _iter_zone = tracy_client::span!("model_observe_iter");
            ctx.observe(("x", i), &bernoulli(theta), 1.0)?;
        }
    }

    Ok(theta)
}

#[cfg(not(feature = "tracy"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    eprintln!("ERROR: Tracy feature not enabled!");
    eprintln!("Run with: cargo run --bin profile_tracy_mcmc --features tracy --release");
    #[allow(clippy::exit)]
    std::process::exit(1);
}

#[cfg(feature = "tracy")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use aleator::metropolis_hastings::{MCMCConfig, MCMCSampler, MetropolisHastings};
    use std::time::Instant;

    // Initialize tracy profiling
    aleator::profiling::init();

    println!("Tracy-instrumented MCMC Profiling");
    println!("==================================");
    println!("Tracy profiling enabled - connect Tracy GUI to capture trace");
    println!();

    // Wait briefly for tracy connection
    std::thread::sleep(std::time::Duration::from_secs(2));

    if !aleator::profiling::is_connected() {
        println!("WARNING: Tracy profiler not connected!");
        println!("1. Start Tracy profiler GUI");
        println!("2. Click 'Connect' and select this process");
        println!("3. Press Enter to continue...");

        let mut input = String::new();
        std::io::stdin().read_line(&mut input)?;
    }

    // Configure MCMC for profiling
    let config = MCMCConfig::new()
        .chains(1) // Single chain for cleaner profiling
        .warmup(100) // Brief warmup
        .samples(1000) // Enough iterations for analysis
        .seed(Some(42));

    // Store values we need before moving config
    let chains = config.chains;
    let warmup = config.warmup;
    let samples = config.samples;

    let sampler = MetropolisHastings::new(0.1)?;

    println!("Starting MCMC profiling run...");
    println!("Configuration:");
    println!("  Chains: {chains}");
    println!("  Warmup: {warmup}");
    println!("  Samples: {samples}");
    println!();

    // Mark profiling start
    aleator::profiling::frame_mark_named("profiling_start");

    let start = Instant::now();
    let result = sampler.sample(beta_bernoulli_model, config)?;
    let duration = start.elapsed();

    // Mark profiling end
    aleator::profiling::frame_mark_named("profiling_end");

    // Report results
    let total_iterations = (warmup + samples) * chains;
    let iter_per_sec = total_iterations as f64 / duration.as_secs_f64();
    let us_per_iter = duration.as_micros() as f64 / total_iterations as f64;

    println!("Profiling complete!");
    println!();
    println!("Performance Summary:");
    println!("  Total time: {:.2}ms", duration.as_millis());
    println!("  Iterations: {total_iterations}");
    println!("  Speed: {iter_per_sec:.0} iter/sec");
    println!("  Time per iteration: {us_per_iter:.2}μs");
    println!();

    // Extract diagnostics
    println!("MCMC Diagnostics:");
    println!("  Acceptance rate: {:.1}%", result.diagnostics.acceptance_rate * 100.0);
    println!("  R̂: {:.4}", result.diagnostics.r_hat);
    println!();

    // Plot acceptance rate evolution in tracy
    #[cfg(feature = "tracy")]
    tracy_client::plot!("acceptance_rate", result.diagnostics.acceptance_rate);

    println!("Tracy zones captured:");
    println!("  - mcmc_iter: Per-iteration timing");
    println!("  - mcmc_eval: Parameter evaluation (~15ns)");
    println!("  - delta_create: Delta creation (~6ns)");
    println!("  - delta_apply: Proposal application (~8ns)");
    println!("  - program_replay: Model re-evaluation");
    println!("  - trace_* operations: Trace modifications");
    println!("  - *_sample/*_log_prob: Distribution operations");
    println!();
    println!("Check Tracy GUI for detailed analysis!");

    Ok(())
}
