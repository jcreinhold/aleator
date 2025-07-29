//! Profile the in-place replay optimization for MCMC.
//!
//! This program profiles the performance improvements from eliminating
//! trace cloning during MCMC proposal evaluation.

use aleator::context::MCMCContext;
use aleator::inference::mcmc::{MCMCSampler, MetropolisHastings};
use aleator::MCMCConfig;
use aleator_core::distributions::{beta, bernoulli, normal};
use std::time::Instant;

/// Simple model for profiling
fn simple_model(ctx: &mut MCMCContext) -> Result<f64, aleator::context::ContextError> {
    let theta = ctx.sample("theta", &beta(2.0, 3.0))?;
    let mu = ctx.sample("mu", &normal(0.0, 1.0))?;
    let sigma = ctx.sample("sigma", &aleator_core::distributions::gamma(2.0, 2.0))?;
    
    // Observations
    ctx.observe("obs1", &bernoulli(theta), 1.0)?;
    ctx.observe("obs2", &normal(mu, sigma), 0.5)?;
    ctx.observe("obs3", &normal(mu, sigma), -0.2)?;
    
    Ok(theta)
}

/// Larger model to stress test the optimization
fn large_model(ctx: &mut MCMCContext) -> Result<f64, aleator::context::ContextError> {
    let mut sum = 0.0;
    
    // Many parameters to make trace operations more expensive
    for i in 0..50 {
        let theta = ctx.sample(format!("theta_{}", i), &beta(2.0, 3.0))?;
        let mu = ctx.sample(format!("mu_{}", i), &normal(0.0, 1.0))?;
        sum += theta + mu;
        
        // Multiple observations per parameter
        for j in 0..5 {
            ctx.observe(format!("obs_{}_{}", i, j), &bernoulli(theta), 1.0)?;
            ctx.observe(format!("norm_{}_{}", i, j), &normal(mu, 1.0), 0.0)?;
        }
    }
    
    Ok(sum / 50.0)
}

fn main() {
    println!("=== In-Place Replay MCMC Profiling ===\n");
    
    // Warm up
    println!("Warming up...");
    let warmup_config = MCMCConfig::new()
        .chains(1)
        .warmup(100)
        .samples(100)
        .seed(Some(42));
    
    let mcmc = MetropolisHastings::new(0.1).unwrap();
    mcmc.sample(simple_model, warmup_config).unwrap();
    
    // Profile simple model
    println!("\n--- Simple Model (3 parameters, 3 observations) ---");
    
    let config = MCMCConfig::new()
        .chains(1)
        .warmup(1000)
        .samples(10000)
        .seed(Some(42));
    
    let start = Instant::now();
    let result = mcmc.sample(simple_model, config).unwrap();
    let elapsed = start.elapsed();
    
    println!("Total iterations: {}", 11000);
    println!("Time elapsed: {:?}", elapsed);
    println!("Iterations/sec: {:.0}", 11000.0 / elapsed.as_secs_f64());
    println!("μs per iteration: {:.2}", elapsed.as_micros() as f64 / 11000.0);
    println!("Acceptance rate: {:.1}%", result.diagnostics.acceptance_rate * 100.0);
    
    // Profile large model
    println!("\n--- Large Model (100 parameters, 500 observations) ---");
    
    let config = MCMCConfig::new()
        .chains(1)
        .warmup(100)
        .samples(1000)
        .seed(Some(42));
    
    let start = Instant::now();
    let result = mcmc.sample(large_model, config).unwrap();
    let elapsed = start.elapsed();
    
    println!("Total iterations: {}", 1100);
    println!("Time elapsed: {:?}", elapsed);
    println!("Iterations/sec: {:.0}", 1100.0 / elapsed.as_secs_f64());
    println!("μs per iteration: {:.2}", elapsed.as_micros() as f64 / 1100.0);
    println!("Acceptance rate: {:.1}%", result.diagnostics.acceptance_rate * 100.0);
    
    // Run a focused benchmark for tracy profiling
    println!("\n--- Tracy Profiling Run (Simple Model, 1000 iterations) ---");
    println!("Connect tracy profiler now...");
    
    // Give time to connect tracy
    std::thread::sleep(std::time::Duration::from_secs(2));
    
    let config = MCMCConfig::new()
        .chains(1)
        .warmup(0)
        .samples(1000)
        .seed(Some(42));
    
    println!("Starting profiled run...");
    let start = Instant::now();
    let _result = mcmc.sample(simple_model, config).unwrap();
    let elapsed = start.elapsed();
    
    println!("Profiled run complete: {:?}", elapsed);
    println!("Check tracy for detailed performance data");
    
    // Performance comparison note
    println!("\n=== Performance Notes ===");
    println!("With in-place replay optimization:");
    println!("- Eliminated O(N) trace cloning in replay_set_trace");
    println!("- Eliminated O(N) trace rebuilding during replay");
    println!("- Expected speedup: 10-30x for MCMC operations");
    println!("- Check tracy timeline for verification");
}