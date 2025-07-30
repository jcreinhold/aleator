//! Demonstrates using the prelude module for convenient imports.

#![allow(clippy::expect_used)]

use aleator::prelude::*;

fn main() {
    // Create an RNG
    let mut rng = new_rng();

    // Use distribution factory functions directly
    let dist = normal(0.0, 1.0);
    let sample = dist.sample(&mut rng);
    println!("Normal sample: {sample}");

    // Use other distributions
    let beta_dist = beta(2.0, 5.0);
    let beta_sample = beta_dist.sample(&mut rng);
    println!("Beta sample: {beta_sample}");

    // Create a context for probabilistic programming
    let mut ctx = Context::new();

    // Sample with an address
    let bias = ctx.sample("bias", &uniform(0.0, 1.0)).expect("Sampling should succeed");
    println!("Sampled bias: {bias}");

    // Use indexed addresses
    for i in 0..3 {
        let w = ctx
            .sample(("weights", i), &normal(0.0, 1.0))
            .expect("Sampling should succeed");
        println!("Weight[{i}]: {w}");
    }

    // Run simple inference
    let _ = infer(
        |ctx: &mut Context| ctx.sample("x", &normal(0.0, 1.0)),
        InferenceConfig::new(1000),
    )
    .expect("Inference should succeed");

    println!("Inference completed successfully");
}
