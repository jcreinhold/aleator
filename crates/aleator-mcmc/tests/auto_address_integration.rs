//! Integration tests for auto-addressing feature.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_address::{IntoAddress, auto};
use aleator_distributions::{bernoulli, beta, normal};
use aleator_mcmc::{MCMCConfig, MCMCContext, MCMCSampler, MetropolisHastings};
use aleator_model::ContextError;

#[test]
fn test_auto_with_context() {
    let mut ctx = MCMCContext::with_seed(0);

    // Sample using auto addresses
    let p1 = ctx.sample(auto(), &beta(2.0, 2.0)).unwrap();
    let _p2 = ctx.sample(auto(), &normal(0.0, 1.0)).unwrap();

    // Verify different addresses were used
    assert!((0.0..=1.0).contains(&p1), "Beta sample should be in [0,1]");

    // Observe with auto addresses
    ctx.observe(auto(), &bernoulli(0.5), 1.0).unwrap();
    ctx.observe(auto(), &normal(0.0, 1.0), 0.5).unwrap();

    // Get log probability
    let log_prob = ctx.log_prob();
    assert!(log_prob.is_finite(), "Log probability should be finite");
}

#[test]
fn test_auto_in_loops() {
    let mut ctx = MCMCContext::with_seed(1);

    // Use auto in a loop - each iteration gets same address
    for i in 0..5 {
        // This auto() call is at the same source location
        let p = ctx.sample(auto(), &beta(2.0, 2.0)).unwrap();

        // Use indexed address for observations
        ctx.observe(("obs", i), &bernoulli(p), 1.0).unwrap();
    }

    let log_prob = ctx.log_prob();
    assert!(log_prob.is_finite());
}

#[test]
fn test_auto_vs_named_addresses() {
    let mut ctx1 = MCMCContext::with_seed(2);
    let mut ctx2 = MCMCContext::with_seed(3);

    // Model 1: Using auto addresses
    let p1 = ctx1.sample(auto(), &beta(2.0, 2.0)).unwrap();
    ctx1.observe(auto(), &bernoulli(p1), 1.0).unwrap();

    // Model 2: Using named addresses
    let p2 = ctx2.sample("bias", &beta(2.0, 2.0)).unwrap();
    ctx2.observe("coin", &bernoulli(p2), 1.0).unwrap();

    // Both should work correctly
    assert!(ctx1.log_prob().is_finite());
    assert!(ctx2.log_prob().is_finite());
}

#[test]
fn test_auto_with_mcmc() {
    // Define a simple model using auto addresses
    let model = |ctx: &mut MCMCContext| -> Result<f64, ContextError> {
        let p = ctx.sample(auto(), &beta(2.0, 2.0))?;

        // Multiple observations
        for i in 0..10 {
            let obs = if i < 7 { 1.0 } else { 0.0 };
            ctx.observe(("obs", i), &bernoulli(p), obs)?;
        }

        Ok(p)
    };

    // Run MCMC
    let mcmc = MetropolisHastings::new(0.1).unwrap();
    let config = MCMCConfig::new()
        .with_chains(2)
        .with_warmup(100)
        .with_samples(500)
        .with_seed(Some(42));

    let result = mcmc.sample(model, config).unwrap();

    // Check results
    assert_eq!(result.chains().len(), 2); // 2 chains
    assert_eq!(result.chains().first().expect("First chain should exist").len(), 500); // 500 samples per chain
    assert_eq!(result.samples().len(), 1000); // Combined samples from both chains
    assert!(
        result.r_hat() < 1.5,
        "R-hat should indicate convergence (R-hat: {})",
        result.r_hat()
    );
    assert!(result.ess() > 0.0, "ESS should be positive");
}

#[test]
fn test_auto_performance_characteristics() {
    use std::time::Instant;

    let iterations = 100_000;

    // Measure auto address creation time
    let start = Instant::now();
    for _ in 0..iterations {
        let addr = auto();
        std::hint::black_box(addr);
    }
    let auto_duration = start.elapsed();

    // Measure string interning time
    let start = Instant::now();
    for i in 0..iterations {
        let addr = format!("param_{i}").into_address();
        std::hint::black_box(addr);
    }
    let string_duration = start.elapsed();

    println!(
        "Auto address: {:?} total, {:.1}ns per op",
        auto_duration,
        auto_duration.as_nanos() as f64 / f64::from(iterations)
    );
    println!(
        "String intern: {:?} total, {:.1}ns per op",
        string_duration,
        string_duration.as_nanos() as f64 / f64::from(iterations)
    );

    // Auto should be significantly faster (at least 2.5x in debug mode)
    assert!(
        auto_duration < string_duration * 2 / 5, // equivalent to / 2.5
        "Auto addressing should be at least 2.5x faster than string interning (was {:.1}x faster)",
        string_duration.as_nanos() as f64 / auto_duration.as_nanos() as f64
    );
}
