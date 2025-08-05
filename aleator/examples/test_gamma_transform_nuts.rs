//! Test that Gamma distribution works with NUTS through transforms

#![allow(clippy::indexing_slicing, clippy::unwrap_used)]

use aleator::autodiff::invisible_nuts_adapter::InvisibleAutodiffAdapter;
use aleator::{
    Context, auto,
    autodiff::invisible::context::GradientContext,
    metropolis_hastings::linalg::ParameterVector,
    nuts::{NutsConfig, NutsSampler},
};
use aleator_core::distributions::{Gamma, Normal};

fn main() {
    // Define a simple model with Gamma distribution
    let model = |ctx: &mut GradientContext| {
        // Sample from Gamma(2, 1)
        let gamma_dist = Gamma::new(2.0, 1.0);
        let x = ctx.sample(auto(), &gamma_dist)?;

        // Observe some data (e.g., 2.5) from Normal(x, 0.1)
        let normal_dist = Normal::new(x, 0.1);
        ctx.observe(auto(), &normal_dist, 2.5)?;

        Ok(())
    };

    // Create NUTS sampler
    let config = NutsConfig {
        initial_step_size: 0.1,
        max_tree_depth: 5,
        target_accept_prob: 0.8,
        ..Default::default()
    };

    println!("Testing Gamma distribution with NUTS...");

    // Run NUTS with the invisible autodiff adapter
    let adapter = InvisibleAutodiffAdapter::new(model, 1); // 1 parameter for Gamma
    let mut sampler = NutsSampler::new(1, config).unwrap();

    // Start from unconstrained space (0.0 maps to exp(0) = 1.0 in constrained space)
    let initial_position = ParameterVector::from_slice(&[0.0]);

    let results = sampler.run(initial_position, 1000, 1000, &adapter).unwrap();

    println!("Sampling completed!");
    println!("Number of samples: {}", results.samples.len());
    println!("Diagnostics: {}", results.diagnostics.report());

    // Print first few samples
    // NOTE: NUTS internally works in unconstrained space, but the InvisibleAutodiffAdapter
    // automatically applies the transform, so these samples are already in constrained space
    println!("\nFirst 5 samples (already in constrained space):");
    for (i, sample) in results.samples.iter().take(5).enumerate() {
        let value = sample.as_slice()[0];
        println!("  Sample {i}: {value:.4}");
    }

    // Compute statistics
    let samples: Vec<f64> = results.samples.iter().map(|s| s.as_slice()[0]).collect();
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;

    println!("\nMean of samples: {mean:.4}");
    println!("Expected mean (close to observed value 2.5): 2.5");

    // Note: If you want to see the unconstrained values that NUTS is actually working with,
    // you would need to apply the inverse transform (log for Gamma):
    // unconstrained = log(x)
    let unconstrained_samples: Vec<f64> = samples.iter().map(|&x| x.ln()).collect();
    let unconstrained_mean = unconstrained_samples.iter().sum::<f64>() / unconstrained_samples.len() as f64;
    println!("\nFor reference, mean in unconstrained space: {unconstrained_mean:.4}");
}
