//! Showcase the dramatic improvement of adaptive MCMC over random scan.
//!
//! This example demonstrates how adaptive MCMC transforms a challenging
//! inference problem into a routine analysis.

#![allow(clippy::unwrap_used, clippy::print_stdout)]

use aleator_distributions::{gamma, normal};
use aleator_ram::prelude::*;
use std::time::Instant;

fn main() {
    println!("🚀 Adaptive MCMC Performance Showcase\n");
    println!("Problem: Hierarchical model with 10 correlated parameters");
    println!("Challenge: Strong correlations make Random Scan crawl\n");

    // Hierarchical model with correlated parameters
    let model = |ctx: &mut RAMContext| {
        // Hyperparameters
        let mu_global = ctx.sample(&normal(0.0, 2.0))?;
        let tau_global = ctx.sample(&gamma(2.0, 2.0))?;

        // Group-level parameters (correlated through hyperparameters)
        let mut group_means = Vec::new();
        for _ in 0..8 {
            let mu_i = ctx.sample(&normal(mu_global, 1.0 / tau_global.sqrt()))?;
            group_means.push(mu_i);
        }

        // Observations
        for (i, &mu) in group_means.iter().enumerate() {
            for j in 0..5 {
                ctx.observe(
                    &normal(mu, 1.0),
                    0.02f64.mul_add(f64::from(j), 0.1f64.mul_add(i as f64, 1.0)),
                )?;
            }
        }

        Ok(())
    };

    let config = RAMConfig::new()
        .with_chains(4)
        .with_warmup(2000)
        .with_samples(5000)
        .with_seed(Some(42));

    // Run with Adaptive
    println!("🎯 Running RAM...");
    let start = Instant::now();
    let result_adaptive = ram(model, config).unwrap();
    let time_adaptive = start.elapsed();

    // Display results
    println!("\n📊 Results:\n");

    println!("\nAdaptive MH (RAM):");
    println!("  Time: {:.2}s", time_adaptive.as_secs_f64());
    println!("  ESS: {:.1}", result_adaptive.ess());
    println!("  ESS/sec: {:.1}", result_adaptive.ess() / time_adaptive.as_secs_f64());
    println!("  Acceptance: {:.1}%", result_adaptive.acceptance_rate() * 100.0);
}
