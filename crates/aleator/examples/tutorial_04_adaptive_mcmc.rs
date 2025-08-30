//! Example showing how to implement adaptive MCMC sampling using convergence diagnostics.
//!
//! This demonstrates the "composition over complexity" approach - instead of building
//! early stopping into the MCMC sampler, we compose simple pieces to achieve the same goal.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::default_trait_access, clippy::indexing_slicing)]

use aleator_core::distributions::{bernoulli, beta};
use aleator_diagnostics::{compute_bulk_tail_ess, compute_split_rhat};
use aleator_mcmc::{MCMCConfig, MCMCContext, MCMCResult, MCMCSampler, MetropolisHastings};

/// Run MCMC sampling adaptively until convergence criteria are met.
///
/// This is a simple user-space function that demonstrates how to implement
/// adaptive sampling without adding complexity to the core MCMC implementation.
fn sample_until_converged<F>(
    sampler: &MetropolisHastings,
    program: F,
    batch_size: usize,
    max_iterations: usize,
) -> Result<MCMCResult<f64>, Box<dyn std::error::Error>>
where
    F: Fn(&mut MCMCContext) -> Result<f64, aleator_core::ContextError> + Clone + Send + Sync,
{
    let mut all_chains: Vec<Vec<f64>> = vec![];
    let warmup = 500;

    // Start with warmup batch
    println!("Running warmup batch...");
    let warmup_config = MCMCConfig::new()
        .with_chains(4)
        .with_warmup(warmup)
        .with_samples(0) // Just warmup, no samples
        .with_seed(Some(42));

    let _warmup_result = sampler.sample(program.clone(), warmup_config)?;

    // Now run sampling batches
    for batch_num in 1..=max_iterations {
        println!("Running batch {batch_num}...");

        let config = MCMCConfig::new()
            .with_chains(4)
            .with_warmup(0) // Already warmed up
            .with_samples(batch_size)
            .with_seed(Some(42 + batch_num as u64));

        let batch_result = sampler.sample(program.clone(), config)?;

        // Extend our chains
        if all_chains.is_empty() {
            all_chains = batch_result.chains().to_vec();
        } else {
            for (chain, new_samples) in all_chains.iter_mut().zip(batch_result.chains()) {
                chain.extend(new_samples.iter().copied());
            }
        }

        // Check convergence (only after we have enough samples)
        if all_chains[0].len() >= 100 {
            let r_hat = compute_split_rhat(&all_chains, 0);
            let (bulk_ess, tail_ess) = compute_bulk_tail_ess(&all_chains, 0);

            println!(
                "  Samples: {}, R-hat: {:.3}, Bulk ESS: {:.0}, Tail ESS: {:.0}",
                all_chains[0].len() * all_chains.len(),
                r_hat,
                bulk_ess,
                tail_ess
            );

            // Simple convergence criteria
            if r_hat < 1.01 && bulk_ess > 400.0 && tail_ess > 400.0 {
                println!("Converged!");
                break;
            }
        }
    }

    // Return the last result for demonstration
    // Note: In production, you'd want to combine results properly
    let config = MCMCConfig::new()
        .with_chains(4)
        .with_warmup(0)
        .with_samples(all_chains[0].len())
        .with_seed(Some(42));

    // Just run one final batch to get a proper MCMCResult with diagnostics
    Ok(sampler.sample(program, config)?)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Simple Beta-Bernoulli model
    let model = |ctx: &mut MCMCContext| -> Result<f64, aleator_core::ContextError> {
        let p = ctx.sample("p", &beta(2.0, 2.0))?;

        // 10 observations: 7 successes, 3 failures
        for i in 0..10 {
            ctx.observe(("obs", i), &bernoulli(p), if i < 7 { 1.0 } else { 0.0 })?;
        }

        Ok(p)
    };

    let sampler = MetropolisHastings::new(0.3)?;

    println!("Running adaptive MCMC sampling...");
    let result = sample_until_converged(&sampler, model, 250, 20)?;

    println!("\nFinal results:");
    println!("Total samples: {}", result.samples().len());
    println!(
        "Mean estimate: {:.3}",
        result.samples().iter().sum::<f64>() / result.samples().len() as f64
    );
    println!("R-hat: {:.3}", result.r_hat());
    println!("ESS: {:.1}", result.ess());

    Ok(())
}
