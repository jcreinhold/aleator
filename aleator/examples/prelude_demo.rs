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

    // TODO: Update context and inference examples to use new API
    println!("Context and inference examples disabled - need to update to new vertical architecture");
}
