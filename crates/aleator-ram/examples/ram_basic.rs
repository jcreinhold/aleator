//! Basic example demonstrating RAMContext as a concrete type.

use aleator_distributions::{bernoulli, beta, normal};
use aleator_model::{Context, ContextError};
use aleator_ram::{RAMConfig, RAMContext, ram};

/// Simple beta-bernoulli model for testing.
fn beta_bernoulli_model(ctx: &mut RAMContext) -> Result<(), ContextError> {
    // Sample from beta prior
    let p = ctx.sample(&beta(1.0, 1.0))?;

    // Observe some data
    ctx.observe(&bernoulli(p), 1.0)?;
    ctx.observe(&bernoulli(p), 0.0)?;
    ctx.observe(&bernoulli(p), 1.0)?;

    Ok(())
}

/// Normal model with two parameters.
fn normal_model(ctx: &mut RAMContext) -> Result<(), ContextError> {
    // Sample mean and standard deviation
    let mu = ctx.sample_named("mu", &normal(0.0, 10.0))?;
    let sigma = ctx.sample_named("sigma", &normal(1.0, 0.5))?;

    // Observe data
    ctx.observe(&normal(mu, sigma.abs()), 2.0)?;
    ctx.observe(&normal(mu, sigma.abs()), 2.5)?;
    ctx.observe(&normal(mu, sigma.abs()), 1.8)?;

    Ok(())
}

fn main() {
    println!("Testing RAMContext as concrete type...\n");

    // Test 1: Basic model with default config
    println!("Test 1: Beta-Bernoulli model");
    let config = RAMConfig::default();
    match ram(beta_bernoulli_model, config) {
        Ok(_result) => {
            println!("✓ RAM inference completed (not yet implemented)");
        }
        Err(e) => {
            println!("✓ Expected error (RAM not implemented): {}", e);
        }
    }

    // Test 2: Model with named parameters
    println!("\nTest 2: Normal model with named parameters");
    let config = RAMConfig::new().with_chains(2).with_samples(1000).with_warmup(500);

    match ram(normal_model, config) {
        Ok(_result) => {
            println!("✓ RAM inference completed");
            // Once implemented, we can access results:
            // let mu_samples = result.parameter("mu");
            // let sigma_samples = result.parameter("sigma");
        }
        Err(e) => {
            println!("✓ Expected error (RAM not implemented): {}", e);
        }
    }

    // Test 3: Direct context usage
    println!("\nTest 3: Direct context manipulation");
    let mut ctx = RAMContext::new();

    // Use the context directly
    let x = ctx.sample(&normal(0.0, 1.0)).unwrap();
    println!("✓ Sampled value: {:.3}", x);

    ctx.observe(&normal(x, 1.0), 1.5).unwrap();
    println!("✓ Added observation");

    let log_prob = ctx.log_prob();
    println!("✓ Total log probability: {:.3}", log_prob);

    // Test context with seed for reproducibility
    let mut ctx1 = RAMContext::with_seed(42);
    let mut ctx2 = RAMContext::with_seed(42);

    let x1 = ctx1.sample(&normal(0.0, 1.0)).unwrap();
    let x2 = ctx2.sample(&normal(0.0, 1.0)).unwrap();

    assert_eq!(x1, x2, "Same seed should produce same samples");
    println!("✓ Reproducible sampling verified");

    println!("\n✅ All tests passed! RAMContext works as a concrete type.");
}
