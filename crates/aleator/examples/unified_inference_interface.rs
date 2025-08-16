//! Example demonstrating the unified interface pattern for NUTS, MH, and SMC.
//!
//! This example shows how all three inference algorithms follow consistent
//! patterns, making it easy to switch between them based on your needs.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use aleator::autodiff::GradientContext;
use aleator::autodiff::api::values::Value;
use aleator::metropolis_hastings::{MCMCConfig, MCMCContext, MCMCSampler, MetropolisHastings};
use aleator::nuts::{Nuts, NutsAlgorithmConfig};
use aleator::prelude::*;
use aleator::smc::{SMC, SMCConfig, SMCContext};
use aleator_core::{Context, ContextError, Program};

// ============================================================================
// Define Models for Each Algorithm Type
// ============================================================================

/// Simple coin flip model for MH
fn coin_flip_mh(ctx: &mut MCMCContext) -> Result<f64, ContextError> {
    let bias = ctx.sample("bias", &beta(1.0, 1.0))?;

    // Observed coin flips
    ctx.observe("flip_1", &bernoulli(bias), 1.0)?;
    ctx.observe("flip_2", &bernoulli(bias), 1.0)?;
    ctx.observe("flip_3", &bernoulli(bias), 0.0)?;
    ctx.observe("flip_4", &bernoulli(bias), 1.0)?;

    Ok(bias)
}

/// Normal model for NUTS (using autodiff)
#[derive(Clone)]
struct NormalModel {
    observations: Vec<f64>,
}

impl Program<GradientContext> for NormalModel {
    type Output = Value;

    fn run(&self, ctx: &mut GradientContext) -> Result<Value, ContextError> {
        // Prior on mean
        let mu = ctx.sample("mu", &aleator::autodiff::api::distributions::normal(0.0, 10.0))?;

        // Prior on standard deviation (log-normal for positivity)
        let log_sigma = ctx.sample("log_sigma", &aleator::autodiff::api::distributions::normal(0.0, 1.0))?;
        let sigma = log_sigma.exp(None);

        // Likelihood for observations
        for (i, &obs) in self.observations.iter().enumerate() {
            #[allow(clippy::redundant_clone)] // Value types require clone for reuse
            ctx.observe(
                format!("obs_{i}"),
                &aleator::autodiff::api::distributions::normal(mu.clone(), sigma.clone()),
                obs,
            )?;
        }

        Ok(mu)
    }
}

/// State-space model for SMC
#[allow(clippy::trivially_copy_pass_by_ref)] // Required for SMC.run
fn state_space_model(
    ctx: &mut SMCContext,
    observation: &f64,
    prev_state: Option<&f64>,
    time: usize,
) -> Result<f64, ContextError> {
    // State transition
    let state = if let Some(&prev) = prev_state {
        // Evolution: x_t ~ Normal(x_{t-1}, 0.1)
        ctx.sample(format!("state_{time}"), &normal(prev, 0.1))?
    } else {
        // Initial state: x_0 ~ Normal(0, 1)
        ctx.sample("state_0", &normal(0.0, 1.0))?
    };

    // Observation model: y_t ~ Normal(x_t, 0.5)
    ctx.observe(format!("obs_{time}"), &normal(state, 0.5), *observation)?;

    Ok(state)
}

// ============================================================================
// Main Example
// ============================================================================

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("========================================");
    println!("Unified Inference Interface Demonstration");
    println!("========================================\n");

    // -------------------------------------------------------------------------
    // 1. Metropolis-Hastings
    // -------------------------------------------------------------------------
    println!("1. METROPOLIS-HASTINGS");
    println!("----------------------");
    println!("Pattern: MetropolisHastings::new(step_size) + sample(program, config)");
    println!();

    // Create sampler
    let mh = MetropolisHastings::new(0.3)?;

    // Configure
    let mh_config = MCMCConfig::new().chains(2).warmup(500).samples(1000).seed(Some(42));

    // Sample
    println!("Running MH inference...");
    let mh_result = mh.sample(coin_flip_mh, mh_config)?;

    println!("  Chains: {}", mh_result.chains.len());
    println!("  Total samples: {}", mh_result.samples.len());
    println!(
        "  Acceptance rate: {:.1}%",
        mh_result.diagnostics.acceptance_rate * 100.0
    );

    let posterior_mean = mh_result.samples.iter().sum::<f64>() / mh_result.samples.len() as f64;
    println!("  Posterior mean: {posterior_mean:.3}");
    println!("  True posterior (Beta(4,2)): {:.3}", 4.0 / 6.0);
    println!();

    // -------------------------------------------------------------------------
    // 2. No-U-Turn Sampler (NUTS)
    // -------------------------------------------------------------------------
    println!("2. NO-U-TURN SAMPLER (NUTS)");
    println!("----------------------------");
    println!("Pattern: Nuts::new(step_size) + sample(program, config)");
    println!();

    // Create sampler
    let nuts = Nuts::new(0.1)?;

    // Configure (matching MH pattern)
    let nuts_config = NutsAlgorithmConfig::new()
        .chains(2)
        .warmup(500)
        .samples(1000)
        .seed(Some(42))
        .max_tree_depth(8);

    // Create model with observations
    let observations = vec![1.2, 0.8, 1.5, 2.1, 1.9, 1.3, 2.3, 1.7];
    let nuts_model = NormalModel { observations };

    // Sample
    println!("Running NUTS inference...");
    let nuts_result = nuts.sample(&nuts_model, &nuts_config)?;

    println!("  Chains: {}", nuts_result.chains.len());
    println!("  Total samples: {}", nuts_result.samples.len());
    println!("  Mean tree depth: {:.1}", nuts_result.diagnostics.mean_tree_depth);
    println!("  Divergences: {}", nuts_result.diagnostics.n_divergent);

    let nuts_mean = nuts_result.samples.iter().sum::<f64>() / nuts_result.samples.len() as f64;
    println!("  Posterior mean (mu): {nuts_mean:.3}");
    println!("  Data mean: {:.3}", 1.5875); // Mean of observations
    println!();

    // -------------------------------------------------------------------------
    // 3. Sequential Monte Carlo (SMC)
    // -------------------------------------------------------------------------
    println!("3. SEQUENTIAL MONTE CARLO (SMC)");
    println!("--------------------------------");
    println!("Pattern: SMC::new() + run(program, observations, config)");
    println!();

    // Create sampler
    let smc = SMC::new();

    // Configure
    let smc_config = SMCConfig::new(1000) // particles
        .seed(42)
        .resampling_threshold(0.5);

    // Generate synthetic observations
    let smc_observations = vec![0.1, 0.3, 0.5, 0.2, -0.1, -0.3, 0.0, 0.4];

    // Run inference
    println!("Running SMC inference...");
    let smc_result = smc.run(state_space_model, &smc_observations, &smc_config)?;

    println!("  Particles: {}", smc_result.particles.len());
    println!("  Log marginal likelihood: {:.3}", smc_result.log_marginal_likelihood);
    println!("  Final ESS: {:.1}", smc_result.final_ess());

    // Get final state estimates
    let final_states: Vec<f64> = smc_result.particles.iter().map(|p| p.value).collect();
    let state_mean = final_states.iter().sum::<f64>() / final_states.len() as f64;
    println!("  Final state estimate: {state_mean:.3}");
    println!();

    // -------------------------------------------------------------------------
    // Summary
    // -------------------------------------------------------------------------
    println!("========================================");
    println!("SUMMARY: Unified Interface Patterns");
    println!("========================================");
    println!();
    println!("All three algorithms follow consistent patterns:");
    println!();
    println!("1. CREATION:");
    println!("   - MH:   MetropolisHastings::new(step_size)");
    println!("   - NUTS: Nuts::new(step_size)");
    println!("   - SMC:  SMC::new()");
    println!();
    println!("2. CONFIGURATION:");
    println!("   - MH:   MCMCConfig with chains/warmup/samples");
    println!("   - NUTS: NutsConfig with chains/warmup/samples");
    println!("   - SMC:  SMCConfig with particles/resampling");
    println!();
    println!("3. EXECUTION:");
    println!("   - MH:   sample(program, config) -> MCMCResult");
    println!("   - NUTS: sample(program, config) -> NutsResult");
    println!("   - SMC:  run(program, observations, config) -> SMCResult");
    println!();
    println!("4. RESULTS:");
    println!("   - All return: samples, diagnostics, elapsed time");
    println!("   - Chain-based (MH/NUTS): individual chains + combined");
    println!("   - Particle-based (SMC): particles + weights");
    println!();
    println!("This consistency makes it easy to:");
    println!("• Switch between algorithms based on problem characteristics");
    println!("• Compare results across different inference methods");
    println!("• Learn one interface and apply it to all algorithms");

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_all_algorithms_compile() {
        // This test ensures all three algorithms can be instantiated
        // with their unified interfaces

        // MH
        let _mh = MetropolisHastings::new(0.3).unwrap();

        // NUTS
        let _nuts = Nuts::new(0.1).unwrap();

        // SMC
        let _smc = SMC::new();
    }

    #[test]
    fn test_config_patterns() {
        // Test that all configs follow similar patterns

        let _mh_config = MCMCConfig::new().chains(4).warmup(1000).samples(2000);

        let _nuts_config = NutsAlgorithmConfig::new().chains(4).warmup(1000).samples(2000);

        let _smc_config = SMCConfig::new(1000).seed(42);
    }
}
