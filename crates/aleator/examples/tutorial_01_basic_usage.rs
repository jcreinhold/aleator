//! Tutorial 01: Basic Usage of Aleator
//!
//! This tutorial introduces the fundamental concepts of Aleator:
//! - Creating and sampling from probability distributions
//! - Building probabilistic programs with contexts
//! - Running inference with MCMC
//! - Understanding log probabilities and observations
//!
//! By the end of this tutorial, you'll understand how to build
//! and run basic probabilistic models.

#![allow(clippy::expect_used, clippy::unreachable, clippy::unwrap_used)]

use aleator::metropolis_hastings::{MCMCConfig, MCMCContext, MCMCSampler, MetropolisHastings};
use aleator::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== Aleator Tutorial 01: Basic Usage ===\n");

    // =========================================================================
    // Part 1: Working with Distributions
    // =========================================================================
    println!("Part 1: Distributions and Sampling");
    println!("----------------------------------");

    // Create a random number generator
    let mut rng = new_rng();

    // Aleator provides factory functions for common distributions
    let normal_dist = normal(0.0, 1.0); // mean=0, std=1
    let uniform_dist = uniform(0.0, 1.0); // min=0, max=1
    let beta_dist = beta(2.0, 5.0); // α=2, β=5

    // Sample from distributions
    println!("Sampling from distributions:");
    for _ in 0..3 {
        println!("  Normal(0,1): {:.3}", normal_dist.sample(&mut rng));
        println!("  Uniform(0,1): {:.3}", uniform_dist.sample(&mut rng));
        println!("  Beta(2,5): {:.3}", beta_dist.sample(&mut rng));
        println!();
    }

    // Compute log probabilities
    println!("Log probabilities:");
    println!("  log P(X=0.5 | Normal(0,1)) = {:.3}", normal_dist.log_prob(0.5));
    println!("  log P(X=0.5 | Uniform(0,1)) = {:.3}", uniform_dist.log_prob(0.5));
    println!("  log P(X=0.5 | Beta(2,5)) = {:.3}", beta_dist.log_prob(0.5));
    println!();

    // =========================================================================
    // Part 2: Building Probabilistic Programs
    // =========================================================================
    println!("\nPart 2: Probabilistic Programs");
    println!("------------------------------");

    // A probabilistic program is a function that uses a context to:
    // 1. Sample from prior distributions
    // 2. Observe data given the sampled parameters

    // Example: Coin flipping with unknown bias
    fn coin_flip_model(ctx: &mut MCMCContext) -> Result<f64, ContextError> {
        // Sample the bias from a prior
        let bias = ctx.sample("bias", &beta(1.0, 1.0))?; // Uniform prior

        // Observe some coin flips (1.0 = heads, 0.0 = tails)
        ctx.observe("flip_1", &bernoulli(bias), 1.0)?; // heads
        ctx.observe("flip_2", &bernoulli(bias), 1.0)?; // heads
        ctx.observe("flip_3", &bernoulli(bias), 0.0)?; // tails
        ctx.observe("flip_4", &bernoulli(bias), 1.0)?; // heads

        Ok(bias)
    }

    // Create a context and run the model once
    let mut ctx = MCMCContext::new();
    let sampled_bias = coin_flip_model(&mut ctx)?;
    println!("Single run:");
    println!("  Sampled bias: {sampled_bias:.3}");
    println!("  Log probability: {:.3}", ctx.log_prob());
    println!();

    // =========================================================================
    // Part 3: Running MCMC Inference
    // =========================================================================
    println!("\nPart 3: MCMC Inference");
    println!("----------------------");

    // Create an MCMC sampler
    let mcmc = MetropolisHastings::new(0.3)?; // step size = 0.3

    // Configure the MCMC run
    let config = MCMCConfig::new()
        .with_chains(1) // number of parallel chains
        .with_warmup(500) // burn-in samples
        .with_samples(1000) // samples to keep
        .with_seed(Some(42)); // for reproducibility

    // Run inference
    println!("Running MCMC...");
    let result = mcmc.sample(coin_flip_model, config.clone())?;

    // Analyze results
    println!("Inference results:");
    println!("  Samples collected: {}", result.samples().len());
    println!("  Acceptance rate: {:.1}%", result.acceptance_rate() * 100.0);
    println!("  R-hat: {:.3}", result.r_hat());
    println!("  ESS: {:.0}", result.ess());

    // Compute posterior statistics
    let posterior_mean = result.samples().iter().sum::<f64>() / result.samples().len() as f64;
    let posterior_std = {
        let variance = result
            .samples()
            .iter()
            .map(|x| (x - posterior_mean).powi(2))
            .sum::<f64>()
            / result.samples().len() as f64;
        variance.sqrt()
    };

    println!("\nPosterior statistics:");
    println!("  Mean: {posterior_mean:.3}");
    println!("  Std: {posterior_std:.3}");
    println!("  True posterior (Beta(4,2)): mean = {:.3}", 4.0 / 6.0);
    println!();

    // =========================================================================
    // Part 4: More Complex Models
    // =========================================================================
    println!("\nPart 4: Hierarchical Models");
    println!("---------------------------");

    // Example: Multiple coins with shared prior
    fn hierarchical_coin_model(ctx: &mut MCMCContext) -> Result<f64, ContextError> {
        // Hyperprior for population bias
        let population_mean = ctx.sample("pop_mean", &beta(2.0, 2.0))?;

        // Concentration parameter (higher = less variance between coins)
        let concentration = 10.0;

        // Model 3 different coins
        let mut _total_log_prob = 0.0;
        for coin_id in 0..3 {
            // Each coin has its own bias, drawn from population
            let alpha = population_mean * concentration;
            let beta_param = (1.0 - population_mean) * concentration;
            let coin_bias = ctx.sample(("coin_bias", coin_id), &beta(alpha, beta_param))?;

            // Observe flips for this coin
            let flips = match coin_id {
                0 => vec![1.0, 1.0, 0.0, 1.0, 1.0], // 4/5 heads
                1 => vec![0.0, 0.0, 1.0, 0.0, 0.0], // 1/5 heads
                2 => vec![1.0, 0.0, 1.0, 0.0, 1.0], // 3/5 heads
                _ => unreachable!(),
            };

            for (flip_idx, outcome) in flips.iter().enumerate() {
                ctx.observe(
                    (format!("coin_{coin_id}_flip"), flip_idx),
                    &bernoulli(coin_bias),
                    *outcome,
                )?;
            }

            _total_log_prob += ctx.log_prob();
        }

        Ok(population_mean)
    }

    // Run inference on hierarchical model
    println!("Running hierarchical MCMC...");
    let hierarchical_result = mcmc.sample(hierarchical_coin_model, config)?;

    let hier_mean = hierarchical_result.samples().iter().sum::<f64>() / hierarchical_result.samples().len() as f64;

    println!("Hierarchical model results:");
    println!("  Population mean estimate: {hier_mean:.3}");
    println!("  Individual coin data: 4/5, 1/5, 3/5 heads");
    println!("  Overall: 8/15 = {:.3} heads", 8.0 / 15.0);
    println!();

    // =========================================================================
    // Part 5: Best Practices
    // =========================================================================
    println!("\nPart 5: Best Practices");
    println!("---------------------");

    println!("1. Always check convergence diagnostics:");
    println!("   - R-hat < 1.1 indicates good convergence");
    println!("   - ESS > 400 provides adequate effective samples");
    println!("   - Acceptance rate 20-80% is typically good");
    println!();

    println!("2. Use appropriate priors:");
    println!("   - Beta(1,1) = Uniform(0,1) for uninformative prior");
    println!("   - Beta(2,2) slightly favors 0.5 (weakly informative)");
    println!("   - Match prior to domain knowledge when available");
    println!();

    println!("3. Start simple:");
    println!("   - Test with synthetic data first");
    println!("   - Verify posterior matches analytical solution when possible");
    println!("   - Add complexity incrementally");

    Ok(())
}

// Expected output:
// - Samples from various distributions
// - Single model run showing sampled parameters and log probability
// - MCMC results with ~66% posterior mean for coin bias (Beta(4,2))
// - Hierarchical model estimating population mean from multiple coins
// - Best practices summary
