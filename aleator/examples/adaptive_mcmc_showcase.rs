//! Showcase the dramatic improvement of adaptive MCMC over random scan.
//!
//! This example demonstrates how adaptive MCMC transforms a challenging
//! inference problem into a routine analysis.

#![allow(clippy::unwrap_used, clippy::print_stdout)]

use aleator::metropolis_hastings::{MCMCConfig, MCMCContext, MCMCSampler, MetropolisHastings};
use aleator_core::distributions::{gamma, normal};
use std::time::Instant;

fn main() {
    println!("🚀 Adaptive MCMC Performance Showcase\n");
    println!("Problem: Hierarchical model with 10 correlated parameters");
    println!("Challenge: Strong correlations make Random Scan crawl\n");

    // Hierarchical model with correlated parameters
    let model = |ctx: &mut MCMCContext| {
        // Hyperparameters
        let mu_global = ctx.sample("mu_global", &normal(0.0, 2.0))?;
        let tau_global = ctx.sample("tau_global", &gamma(2.0, 2.0))?;

        // Group-level parameters (correlated through hyperparameters)
        let mut group_means = Vec::new();
        for i in 0..8 {
            let mu_i = ctx.sample(format!("mu_group_{i}"), &normal(mu_global, 1.0 / tau_global.sqrt()))?;
            group_means.push(mu_i);
        }

        // Observations
        for (i, &mu) in group_means.iter().enumerate() {
            for j in 0..5 {
                ctx.observe(
                    format!("obs_{i}_{j}"),
                    &normal(mu, 1.0),
                    0.02f64.mul_add(f64::from(j), 0.1f64.mul_add(i as f64, 1.0)),
                )?;
            }
        }

        Ok(mu_global)
    };

    let config = MCMCConfig::new().chains(4).warmup(2000).samples(5000).seed(Some(42));

    // Run with Random Scan
    println!("⏳ Running Random Scan Metropolis-Hastings...");
    let start = Instant::now();
    let sampler_rs = MetropolisHastings::new(0.1).unwrap().with_adaptive(false);
    let result_rs = sampler_rs.sample(model, config.clone()).unwrap();
    let time_rs = start.elapsed();

    // Run with Adaptive
    println!("🎯 Running Adaptive Metropolis-Hastings...");
    let start = Instant::now();
    let sampler_adaptive = MetropolisHastings::new(0.1).unwrap().with_adaptive(true);
    let result_adaptive = sampler_adaptive.sample(model, config).unwrap();
    let time_adaptive = start.elapsed();

    // Display results
    println!("\n📊 Results:\n");

    println!("Random Scan MH:");
    println!("  Time: {:.2}s", time_rs.as_secs_f64());
    println!("  ESS: {:.1}", result_rs.diagnostics.ess);
    println!("  ESS/sec: {:.1}", result_rs.diagnostics.ess / time_rs.as_secs_f64());
    println!("  Acceptance: {:.1}%", result_rs.diagnostics.acceptance_rate * 100.0);

    println!("\nAdaptive MH (RAM):");
    println!("  Time: {:.2}s", time_adaptive.as_secs_f64());
    println!("  ESS: {:.1}", result_adaptive.diagnostics.ess);
    println!(
        "  ESS/sec: {:.1}",
        result_adaptive.diagnostics.ess / time_adaptive.as_secs_f64()
    );
    println!(
        "  Acceptance: {:.1}%",
        result_adaptive.diagnostics.acceptance_rate * 100.0
    );

    let speedup = time_rs.as_secs_f64() / time_adaptive.as_secs_f64();
    let ess_improvement = result_adaptive.diagnostics.ess / result_rs.diagnostics.ess;
    let efficiency_gain = (result_adaptive.diagnostics.ess / time_adaptive.as_secs_f64())
        / (result_rs.diagnostics.ess / time_rs.as_secs_f64());

    println!("\n🎉 Performance Gains:");
    println!("  Speed: {speedup:.1}x faster");
    println!("  ESS: {ess_improvement:.1}x better");
    println!("  Overall efficiency: {efficiency_gain:.1}x improvement");

    println!("\n💡 What this means:");
    if efficiency_gain > 100.0 {
        println!("  What took an hour now takes less than a minute!");
    } else if efficiency_gain > 10.0 {
        println!(
            "  What took an hour now takes just {} minutes!",
            (60.0 / efficiency_gain) as i32
        );
    }

    println!("\n✨ The power of adaptive MCMC: turning intractable into routine!");
}
