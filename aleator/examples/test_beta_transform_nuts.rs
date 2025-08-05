//! Test that Beta distribution works with NUTS through transforms

#![allow(clippy::indexing_slicing, clippy::unwrap_used)]

use aleator::autodiff::invisible_nuts_adapter::InvisibleAutodiffAdapter;
use aleator::{
    Context, auto,
    autodiff::invisible::context::GradientContext,
    metropolis_hastings::linalg::ParameterVector,
    nuts::{NutsConfig, NutsSampler},
};
use aleator_core::distributions::{Beta, Normal};

fn main() {
    // Define a simple model with Beta distribution
    let model = |ctx: &mut GradientContext| {
        // Sample from Beta(2, 5)
        let beta_dist = Beta::new(2.0, 5.0);
        let p = ctx.sample(auto(), &beta_dist)?; // p in (0, 1)

        // Observe some data (e.g., 0.3) from Normal(p, 0.05)
        let normal_dist = Normal::new(p, 0.05);
        ctx.observe(auto(), &normal_dist, 0.3)?;

        Ok(())
    };

    // Create NUTS sampler
    let config = NutsConfig {
        initial_step_size: 0.1,
        max_tree_depth: 5,
        target_accept_prob: 0.8,
        ..Default::default()
    };

    println!("Testing Beta distribution with NUTS...");

    // Run NUTS with the invisible autodiff adapter
    let adapter = InvisibleAutodiffAdapter::new(model, 1); // 1 parameter for Beta
    let mut sampler = NutsSampler::new(1, config).unwrap();

    // Start from unconstrained space (0.0 maps to sigmoid(0) = 0.5 in constrained space)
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
    println!("Expected mean (close to observed value 0.3): 0.3");

    // Note: If you want to see the unconstrained values that NUTS is actually working with,
    // you would need to apply the inverse transform (logit for Beta):
    // unconstrained = log(p / (1 - p))
    let unconstrained_samples: Vec<f64> = samples.iter().map(|&p| (p / (1.0 - p)).ln()).collect();
    let unconstrained_mean = unconstrained_samples.iter().sum::<f64>() / unconstrained_samples.len() as f64;
    println!("\nFor reference, mean in unconstrained space: {unconstrained_mean:.4}");

    // Compute variance
    let variance = samples.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / samples.len() as f64;
    println!("Standard deviation of samples: {:.4}", variance.sqrt());
}
