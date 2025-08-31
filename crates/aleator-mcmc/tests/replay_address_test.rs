//! Test demonstrating the address stability issue in MCMC replay.
//!
//! Run with: RUST_LOG=debug cargo test -p aleator-mcmc debug_replay_issue -- --nocapture

use aleator_distributions::{bernoulli, beta};
use aleator_mcmc::prelude::*;
use aleator_model::Context;
use tracing::info;
use tracing_subscriber::EnvFilter;

/// Initialize tracing subscriber if RUST_LOG is set
fn setup_tracing() {
    tracing_subscriber::fmt()
        .compact()
        .without_time()
        .with_target(false)
        .with_env_filter(EnvFilter::from_default_env())
        .try_init()
        .ok(); // Ignore errors if subscriber is already set
}

#[test]
fn test_replay_address_mismatch() {
    setup_tracing();

    info!("=== Starting MCMC Replay Address Test ===");

    // Define a simple model with a loop
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        info!(">>> Model execution starting");

        // Sample a parameter
        let p = ctx.sample(&beta(2.0, 2.0))?;
        info!("Sampled p = {}", p);

        // Loop with multiple observations - this is where addresses should be stable
        for i in 0..3 {
            info!("Observation {}", i);
            ctx.observe(&bernoulli(p), 1.0)?;
        }

        info!("<<< Model execution complete");
        Ok(p)
    };

    info!("\n=== INITIAL EXECUTION ===");
    let mut ctx1 = MCMCContext::with_seed(42);
    let result1 = model(&mut ctx1).expect("Initial model run should succeed");
    let trace1 = ctx1.trace();
    info!("Initial result: {}, trace has {} sites", result1, trace1.len());

    info!("\n=== FIRST REPLAY ATTEMPT ===");
    info!("Creating new context for replay...");
    let mut ctx2 = MCMCContext::with_seed(43);

    // Try to replay with the trace from first execution
    let (updated_trace, result2) = ctx2
        .replay_with_trace(trace1.clone(), |ctx| model(ctx))
        .expect("Replay should succeed");

    info!("Replay result: {}, trace has {} sites", result2, updated_trace.len());

    // The problem: addresses won't match because here() continues counting
    info!("\n=== SECOND REPLAY ATTEMPT ===");
    info!("Creating another new context for second replay...");
    let mut ctx3 = MCMCContext::with_seed(44);

    let (updated_trace2, result3) = ctx3
        .replay_with_trace(trace1.clone(), |ctx| model(ctx))
        .expect("Second replay should succeed");

    info!(
        "Second replay result: {}, trace has {} sites",
        result3,
        updated_trace2.len()
    );

    // With correct implementation, replays should reuse stored values
    // But with thread-local counting, they'll sample fresh values
    info!("\n=== ANALYSIS ===");
    info!("If addresses were stable:");
    info!("  - All replays should return the same value");
    info!("  - REPLAY HIT messages should appear");
    info!("If addresses are changing (the bug):");
    info!("  - Each replay samples fresh values");
    info!("  - REPLAY MISS messages appear");
    info!("  - here() count keeps incrementing");
}

#[test]
fn test_simple_replay_demonstration() {
    setup_tracing();

    info!("=== Simple Replay Demonstration ===");

    // Even simpler model - just one sample
    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        info!("Model executing...");
        ctx.sample(&beta(2.0, 2.0))
    };

    // First execution
    info!("\n--- Execution 1 ---");
    let mut ctx1 = MCMCContext::with_seed(100);
    let val1 = model(&mut ctx1).expect("First execution should succeed");
    let trace1 = ctx1.trace();
    info!("Value 1: {}", val1);

    // Second execution - should replay with same address
    info!("\n--- Execution 2 (Replay) ---");
    let mut ctx2 = MCMCContext::with_seed(101);
    let (_, val2) = ctx2
        .replay_with_trace(trace1.clone(), |ctx| model(ctx))
        .expect("First replay should succeed");
    info!("Value 2: {} (should equal Value 1 if replay worked)", val2);

    // Third execution - another replay
    info!("\n--- Execution 3 (Another Replay) ---");
    let mut ctx3 = MCMCContext::with_seed(102);
    let (_, val3) = ctx3
        .replay_with_trace(trace1.clone(), |ctx| model(ctx))
        .expect("Second replay should succeed");
    info!("Value 3: {} (should equal Value 1 if replay worked)", val3);

    // Check if values match (they should with correct replay)
    if (val1 - val2).abs() < 1e-10 && (val1 - val3).abs() < 1e-10 {
        info!("✓ SUCCESS: All values match - replay is working!");
    } else {
        info!("✗ FAILURE: Values don't match - replay is broken!");
        info!("  val1={}, val2={}, val3={}", val1, val2, val3);
    }
}
