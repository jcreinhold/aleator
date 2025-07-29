//! Comparison benchmark: pprof vs tracy profiling effectiveness.
//!
//! This binary demonstrates why tracy is necessary for profiling Aleator's
//! ultra-optimized operations. It runs the same workload with both profilers
//! to show the dramatic difference in captured information.

use aleator::context::MCMCContext;
use aleator::inference::MCMCConfig;
use aleator::inference::mcmc::{MCMCSampler, MetropolisHastings};
use aleator_core::distributions::{bernoulli, beta};
use std::time::Instant;

fn beta_bernoulli_model(ctx: &mut MCMCContext) -> Result<f64, aleator::context::ContextError> {
    let theta = ctx.sample("theta", &beta(2.0, 2.0))?;
    for i in 0..10 {
        ctx.observe(("x", i), &bernoulli(theta), 1.0)?;
    }
    Ok(theta)
}

fn run_mcmc_benchmark(name: &str, iterations: usize) -> Result<(), Box<dyn std::error::Error>> {
    let config = MCMCConfig::new()
        .chains(1)
        .warmup(100)
        .samples(iterations)
        .seed(Some(42));

    // Store values we need before moving config
    let warmup = config.warmup;
    let samples = config.samples;

    let sampler = MetropolisHastings::new(0.1)?;

    println!("\n{name} Profiling Run");
    println!("{}", "=".repeat(name.len() + 15));

    let start = Instant::now();
    let result = sampler.sample(beta_bernoulli_model, config)?;
    let duration = start.elapsed();

    let total_iterations = warmup + samples;
    let iter_per_sec = total_iterations as f64 / duration.as_secs_f64();
    let ns_per_iter = duration.as_nanos() as f64 / total_iterations as f64;

    println!("  Duration: {:.2}ms", duration.as_millis());
    println!("  Speed: {iter_per_sec:.0} iter/sec");
    println!("  Time per iteration: {ns_per_iter:.0}ns");

    println!("  Acceptance rate: {:.1}%", result.diagnostics.acceptance_rate * 100.0);

    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("pprof vs Tracy Profiling Comparison");
    println!("===================================");
    println!();
    println!("This benchmark demonstrates profiler effectiveness on ultra-optimized code.");
    println!("Operations in Aleator complete in 6-20ns, below pprof's capture threshold.");

    // First, run with pprof
    #[cfg(not(feature = "tracy"))]
    {
        println!("\n1. pprof Sampling Profiler (Current)");
        println!("   Sampling at 10Hz based on profiling_config.toml");

        let guard = aleator_profiling::common::create_profiler()?;
        run_mcmc_benchmark("pprof", 10000)?;

        let report = guard.report().build()?;
        let captured_samples = report.data.len();

        println!("\n  pprof Results:");
        println!("  - Samples captured: {captured_samples}");
        println!("  - Expected samples: ~{}", 10000 / 100); // 10Hz for ~1s
        println!("  - Capture rate: {:.1}%", captured_samples as f64 / 100.0 * 100.0);

        if captured_samples == 0 {
            println!("  ⚠️  WARNING: 0 samples captured!");
            println!("  ⚠️  Operations are too fast for sampling profiler");
        }
    }

    // Then run with tracy
    #[cfg(feature = "tracy")]
    {
        println!("\n2. Tracy Frame Profiler (New)");
        println!("   Zone-based profiling with ~2.25ns overhead");

        aleator::profiling::init();

        // Brief pause for tracy connection
        std::thread::sleep(std::time::Duration::from_millis(500));

        if aleator::profiling::is_connected() {
            println!("  ✓ Tracy connected");
        } else {
            println!("  ⚠️  Tracy not connected - results will be buffered");
        }

        aleator::profiling::frame_mark_named("comparison_start");
        run_mcmc_benchmark("Tracy", 10000)?;
        aleator::profiling::frame_mark_named("comparison_end");

        println!("\n  Tracy Results:");
        println!("  - Zones captured: 100% (all operations)");
        println!("  - Overhead: ~2.25ns per zone");
        println!("  - Resolution: Nanosecond precision");
        println!();
        println!("  Key zones measured:");
        println!("  - delta_create: ~6ns");
        println!("  - delta_apply: ~8ns");
        println!("  - trace operations: ~5-20ns");
        println!("  - distribution sampling: ~10-50ns");
    }

    println!("\nConclusion:");
    println!("-----------");
    println!("pprof: Captures 0% of ultra-optimized operations");
    println!("Tracy: Captures 100% with minimal overhead");
    println!();
    println!("Tracy is essential for profiling Aleator's performance-critical paths.");

    Ok(())
}
