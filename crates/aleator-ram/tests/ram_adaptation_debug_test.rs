//! Targeted tests to debug RAM adaptation issues.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::float_cmp)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_distributions::normal;
use aleator_ram::prelude::*;
use tracing_subscriber::EnvFilter;

/// Initialize tracing subscriber if `RUST_LOG` is set
fn setup_tracing() {
    tracing_subscriber::fmt()
        .compact()
        .without_time()
        .with_target(false)
        .with_env_filter(EnvFilter::from_default_env())
        .try_init()
        .ok(); // Ignore errors if subscriber is already set
}

/// Test RAM on the simplest possible model: single normal parameter.
/// This isolates the core adaptation logic from complexity.
#[test]
fn test_ram_univariate_normal() {
    setup_tracing();

    // Posterior for x ~ N(0,1), observe x with N(x, 0.01) = 1.0
    // Should give posterior near N(1.0, small_variance)
    let model = |ctx: &mut RAMContext| {
        let x = ctx.sample(&normal(0.0, 1.0))?;
        ctx.observe(&normal(x, 0.1), 1.0)?;
        Ok(())
    };

    let config = RAMConfig::new()
        .with_chains(2) // Need at least 2 chains for R-hat
        .with_warmup(500)
        .with_samples(500)
        .with_seed(Some(42));

    let result = ram(model, config).unwrap();

    println!("Univariate normal test:");
    println!("  Acceptance rate: {:.3}", result.acceptance_rate());
    println!("  R-hat: {:.4}", result.r_hat());
    println!("  ESS: {:.0}", result.ess());

    // Debug: print some samples to see if they're changing
    let samples = result.parameter_at(0).unwrap();
    println!("  First 10 samples: {:?}", &samples[..10.min(samples.len())]);

    // Acceptance rate should be reasonable (not 0.005!)
    assert!(
        result.acceptance_rate() > 0.1,
        "Acceptance rate {:.3} is too low for simple model",
        result.acceptance_rate()
    );

    // Should converge for this simple model
    assert!(
        result.r_hat() < 1.1,
        "R-hat {:.4} indicates poor convergence",
        result.r_hat()
    );
}

/// Test RAM adaptation directly without transforms.
/// This tests if the core adaptation mechanism works.
#[test]
fn test_ram_adaptation_without_transforms() {
    // Only use normal distributions (no transforms needed)
    let model = |ctx: &mut RAMContext| {
        let x = ctx.sample(&normal(0.0, 1.0))?;
        let y = ctx.sample(&normal(x, 1.0))?;
        ctx.observe(&normal(y, 0.5), 2.0)?;
        Ok(())
    };

    let config = RAMConfig::new()
        .with_chains(2) // Need at least 2 chains for R-hat
        .with_warmup(1000)
        .with_samples(1000)
        .with_seed(Some(123));

    let result = ram(model, config).unwrap();

    println!("\nAdaptation without transforms test:");
    println!("  Acceptance rate: {:.3}", result.acceptance_rate());
    println!("  R-hat: {:.4}", result.r_hat());

    // RAM targets 0.234 acceptance rate (not 0.44 which is for Random Walk)
    assert!(
        (result.acceptance_rate() - 0.234).abs() < 0.1,
        "Acceptance rate {:.3} far from optimal 0.234",
        result.acceptance_rate()
    );
}

/// Test if step size affects acceptance rate correctly.
#[test]
fn test_ram_step_size_effect() {
    let model = |ctx: &mut RAMContext| {
        let x = ctx.sample(&normal(0.0, 1.0))?;
        ctx.observe(&normal(x, 0.1), 0.0)?;
        Ok(())
    };

    // Small step size should give high acceptance
    let config_small = RAMConfig::new()
        .with_chains(2) // Need at least 2 chains for R-hat
        .with_warmup(200)
        .with_samples(200)
        .with_step_size(0.01)
        .with_seed(Some(1));

    let result_small = ram(model, config_small).unwrap();

    // Large step size should give low acceptance
    let config_large = RAMConfig::new()
        .with_chains(2) // Need at least 2 chains for R-hat
        .with_warmup(200)
        .with_samples(200)
        .with_step_size(10.0)
        .with_seed(Some(2));

    let result_large = ram(model, config_large).unwrap();

    println!("\nStep size effect test:");
    println!("  Small step (0.01) acceptance: {:.3}", result_small.acceptance_rate());
    println!("  Large step (10.0) acceptance: {:.3}", result_large.acceptance_rate());

    assert!(
        result_small.acceptance_rate() > result_large.acceptance_rate(),
        "Small step size should give higher acceptance"
    );
}
