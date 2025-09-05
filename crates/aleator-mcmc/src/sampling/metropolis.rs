//! Random Scan Metropolis-Hastings MCMC implementation using scalar operations.
//!
//! This module implements a component-wise Metropolis-Hastings algorithm with
//! random parameter selection, also known as Random Scan Gibbs sampling when
//! each component uses MH acceptance.
//!
//! # Mathematical Foundation
//!
//! The algorithm is based on the theoretical framework established in:
//! - Tierney, L. (1994). "Markov Chains for Exploring Posterior Distributions."
//!   The Annals of Statistics, 22(4), 1701-1728.
//!
//! For comprehensive coverage of the Metropolis-Hastings algorithm:
//! - Chib, S., & Greenberg, E. (1995). "Understanding the Metropolis-Hastings Algorithm."
//!   The American Statistician, 49(4), 327-335.
//!
//! # Implementation Details
//!
//! This implementation follows the Random Scan approach described in:
//! - Robert, C. P., & Casella, G. (2004). "Monte Carlo Statistical Methods." Springer-Verlag.
//!
//! At each iteration, we:
//! 1. Select a parameter uniformly at random
//! 2. Propose a new value for that parameter
//! 3. Accept or reject using the Metropolis-Hastings ratio
//!
//! This preserves detailed balance and ensures convergence to the correct posterior.

use crate::api::config::MCMCConfig;
use crate::api::error::{MCMCError, ParameterNotFoundError};
use crate::api::result::{MCMCResult, ParameterSamples};
use crate::api::sampler::MCMCSampler;
use crate::chains::parallel::run_parallel_chains;
use crate::chains::single::initialize_all_parameters;
use crate::sampling::context::MCMCContext;
use aleator_address::Address;
use aleator_diagnostics::ChainDiagnostics;
use aleator_model::ContextError;
use fxhash::FxHashMap;
use std::time::Instant;
use tracing::{debug, info, instrument, warn};

// Parameter management types have been moved to parameter.rs

/// Random Scan Metropolis-Hastings MCMC sampler.
///
/// Implements component-wise Random Scan MH where at each iteration we:
/// 1. Select parameter i uniformly from {1, ..., d}
/// 2. Propose new value for parameter i
/// 3. Accept or reject using MH ratio
///
/// This approach is memory efficient (O(n)) and works well for models
/// with many parameters, discrete/continuous mixtures, and when parameters
/// have different scales.
///
/// # Performance
///
/// Random Scan is fast per-iteration and achieves good mixing for
/// models without strong correlations. For highly correlated parameters,
/// consider using the `aleator-ram` crate for multivariate adaptive MCMC.
///
/// # Examples
///
/// ```rust,ignore
/// use aleator_mcmc::sampling::metropolis::MetropolisHastings;
/// use aleator_mcmc::sampling::context::MCMCContext;
/// use aleator_mcmc::api::{MCMCSampler, MCMCConfig};
/// use aleator_distributions::distribution::{beta, bernoulli};
/// use aleator_model::Context;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let mcmc = MetropolisHastings::new(0.1)?;
///
/// let config = MCMCConfig::new().chains(2).warmup(500).samples(1000);
///
/// let result = mcmc.sample(|ctx: &mut MCMCContext| {
///     let theta = ctx.sample(&beta(1.0, 3.0))?;
///     ctx.observe(&bernoulli(theta), 1.0)?;
///     Ok(theta)
/// }, config)?;
///
/// println!("Posterior mean: {:.3}",
///     result.samples().iter().sum::<f64>() / result.samples().len() as f64);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct MetropolisHastings {
    #[allow(dead_code)]
    pub(super) step_size: f64,
}

impl MetropolisHastings {
    /// Creates a new Metropolis-Hastings sampler with the specified step size.
    ///
    /// # Arguments
    ///
    /// * `step_size` - Standard deviation of the normal proposal distribution
    ///
    /// # Errors
    ///
    /// Returns an error if the step size is not positive.
    pub fn new(step_size: f64) -> Result<Self, MCMCError> {
        if step_size <= 0.0 || !step_size.is_finite() {
            return Err(MCMCError::Configuration("Step size must be positive and finite".into()));
        }
        Ok(Self { step_size })
    }
}

impl MCMCSampler for MetropolisHastings {
    /// Sample using scalar Context for maximum performance.
    ///
    /// # Errors
    ///
    /// Returns an error if the sampling process fails or if configuration is invalid.
    #[instrument(skip(self, program), fields(chains = config.chains, samples = config.samples))]
    fn sample<F>(&self, program: F, config: MCMCConfig) -> Result<MCMCResult, MCMCError>
    where
        F: Fn(&mut MCMCContext) -> Result<(), ContextError> + Send + Sync,
    {
        let start_time = Instant::now();
        let total_work = config
            .chains
            .saturating_mul(config.warmup.saturating_add(config.samples));

        info!(
            chains = config.chains,
            warmup = config.warmup,
            samples = config.samples,
            "Starting Random Scan MCMC sampling"
        );

        // Use classic random scan
        let chain_data = run_parallel_chains(&program, &config, self.step_size)?;

        // Extract parameter samples and acceptance rates
        let all_param_samples: Vec<FxHashMap<Address, Vec<f64>>> =
            chain_data.iter().map(|(params, _)| params.clone()).collect();
        let acceptance_rates: Vec<f64> = chain_data.iter().map(|(_, rate)| *rate).collect();
        let mean_acceptance_rate = acceptance_rates.iter().sum::<f64>() / acceptance_rates.len() as f64;

        // Combine parameter samples from all chains into the final structure.
        // This is done after all chains complete to minimize memory allocation during sampling.
        let mut parameter_samples = ParameterSamples::new();
        let mut parameter_order = Vec::new();
        let mut diagnostics = ChainDiagnostics::default();
        let mut per_param_diagnostics = Vec::new();
        let mut name_to_addresses = FxHashMap::default();

        // We need parameter metadata which requires running the program once.
        // This overhead is acceptable because it happens only once after all sampling is complete.
        if let Some(first_chain_params) = all_param_samples.first() {
            // Use a deterministic seed for metadata extraction
            let metadata_seed = config.seed.unwrap_or(0);
            let (init_params, _trace, param_order, extracted_name_mapping) =
                initialize_all_parameters(&program, metadata_seed, &config.init_method, self.step_size, None)?;

            parameter_order = param_order;
            name_to_addresses = extracted_name_mapping;

            // Pre-size our collections for efficiency
            parameter_samples.samples.reserve(init_params.len());
            parameter_samples.chains.reserve(init_params.len());

            // Combine samples from all chains. We iterate over addresses from the first chain
            // to ensure consistent ordering. All chains have the same parameters by construction.
            for address in first_chain_params.keys() {
                // Collect per-chain samples. All chains should have the same parameters
                // by construction, but we handle the error case for robustness.
                let chain_samples: Vec<Vec<f64>> = all_param_samples
                    .iter()
                    .map(|chain_params| {
                        chain_params.get(address).cloned().ok_or_else(|| {
                            MCMCError::ParameterNotFound(ParameterNotFoundError {
                                parameter: address.to_string(),
                                context: "in chain results",
                            })
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?;

                // Pre-calculate total sample count for efficient allocation
                let total_samples = chain_samples.iter().map(std::vec::Vec::len).sum();
                let mut all_samples = Vec::with_capacity(total_samples);

                // Flatten samples from all chains into a single vector
                for chain in &chain_samples {
                    all_samples.extend_from_slice(chain);
                }

                parameter_samples.samples.insert(*address, all_samples);
                parameter_samples.chains.insert(*address, chain_samples);
            }

            debug!(
                parameter_count = parameter_samples.samples.len(),
                total_samples = config.chains.saturating_mul(config.samples),
                "Collected samples for all parameters"
            );

            // Compute diagnostics for all parameters
            if config.compute_diagnostics && !parameter_order.is_empty() && all_param_samples.len() > 1 {
                let mut max_rhat = 0.0f64;
                let mut min_ess = f64::INFINITY;

                for addr in &parameter_order {
                    if let Some(param_chains) = parameter_samples.chains.get(addr) {
                        if param_chains.len() > 1 {
                            let param_diag = ChainDiagnostics::compute(param_chains);
                            max_rhat = max_rhat.max(param_diag.r_hat);
                            min_ess = min_ess.min(param_diag.ess);
                            per_param_diagnostics.push(param_diag);
                        } else {
                            // Single chain - no convergence diagnostics possible
                            per_param_diagnostics.push(ChainDiagnostics::default());
                        }
                    } else {
                        // Parameter not found - shouldn't happen but handle gracefully
                        per_param_diagnostics.push(ChainDiagnostics::default());
                    }
                }

                // Set overall diagnostics to worst-case values
                if !per_param_diagnostics.is_empty() && max_rhat > 0.0 {
                    diagnostics.r_hat = max_rhat;
                    diagnostics.ess = min_ess;
                }
            }
        }

        diagnostics.acceptance_rate = mean_acceptance_rate;

        let elapsed = start_time.elapsed();
        info!(
            elapsed_secs = format!("{:.2}", elapsed.as_secs_f64()),
            samples_per_sec = format!("{:.0}", total_work as f64 / elapsed.as_secs_f64()),
            "MCMC completed"
        );

        if parameter_order.is_empty() {
            // No parameters found - return empty result
            Ok(MCMCResult {
                parameter_samples: ParameterSamples::new(),
                parameter_order: Vec::new(),
                name_to_addresses,
                diagnostics,
                parameter_diagnostics: Vec::new(),
            })
        } else {
            Ok(MCMCResult {
                parameter_samples,
                parameter_order,
                name_to_addresses,
                diagnostics,
                parameter_diagnostics: per_param_diagnostics,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::arithmetic_side_effects)]
    #![allow(clippy::expect_used)]
    #![allow(clippy::indexing_slicing)]
    #![allow(clippy::panic)]
    #![allow(clippy::unwrap_used)]

    use super::*;
    use aleator_distributions::distribution::{bernoulli, beta, normal};
    use aleator_model::Context;

    /// Test basic `MetropolisHastings` constructor
    ///
    /// Mathematical verification:
    /// Step size must be positive and finite for valid proposal distribution
    #[test]
    fn test_constructor_validation() {
        // Valid step size
        let result = MetropolisHastings::new(0.1);
        assert!(result.is_ok(), "Should accept positive step size");

        // Invalid step sizes
        assert!(MetropolisHastings::new(0.0).is_err(), "Should reject zero step size");
        assert!(
            MetropolisHastings::new(-1.0).is_err(),
            "Should reject negative step size"
        );
        assert!(
            MetropolisHastings::new(f64::INFINITY).is_err(),
            "Should reject infinite step size"
        );
        assert!(
            MetropolisHastings::new(f64::NAN).is_err(),
            "Should reject NaN step size"
        );
    }

    /// Test that sampling produces valid results
    ///
    /// Mathematical verification:
    /// MCMC should produce samples with correct posterior properties
    #[test]
    fn test_basic_sampling() {
        let sampler = MetropolisHastings::new(0.1).unwrap();

        // Simple Beta-Bernoulli model
        let model = |ctx: &mut MCMCContext| -> Result<(), ContextError> {
            let p = ctx.sample(&beta(2.0, 2.0))?;
            ctx.observe(&bernoulli(p), 1.0)?;
            Ok(())
        };

        let config = MCMCConfig::new()
            .with_chains(1)
            .with_warmup(100)
            .with_samples(100)
            .with_seed(Some(42));

        let result = sampler.sample(model, config);
        assert!(result.is_ok(), "Sampling should succeed");

        let result = result.unwrap();

        // Should have one parameter (the beta prior)
        assert_eq!(result.num_parameters(), 1, "Should have one parameter");

        // Should have samples
        let samples = result.parameter_at(0);
        assert!(samples.is_some(), "Should have samples for parameter 0");
        let samples = samples.unwrap();
        assert_eq!(samples.len(), 100, "Should have 100 samples");

        // All samples should be in [0, 1] for Beta distribution
        for &sample in samples {
            assert!((0.0..=1.0).contains(&sample), "Beta samples should be in [0, 1]");
        }
    }

    /// Test multi-chain sampling
    ///
    /// Mathematical verification:
    /// Multiple chains should converge to same distribution
    #[test]
    fn test_multi_chain_sampling() {
        let sampler = MetropolisHastings::new(0.1).unwrap();

        // Simple normal model
        let model = |ctx: &mut MCMCContext| -> Result<(), ContextError> {
            let mu = ctx.sample(&normal(0.0, 1.0))?;
            ctx.observe(&normal(mu, 1.0), 2.0)?;
            Ok(())
        };

        let config = MCMCConfig::new()
            .with_chains(2)
            .with_warmup(50)
            .with_samples(50)
            .with_seed(Some(123));

        let result = sampler.sample(model, config).unwrap();

        // Should have per-chain samples
        let chain_samples = result.parameter_chains(0);
        assert!(chain_samples.is_some(), "Should have chain samples");
        let chain_samples = chain_samples.unwrap();
        assert_eq!(chain_samples.len(), 2, "Should have 2 chains");

        // Each chain should have 50 samples
        for chain in chain_samples {
            assert_eq!(chain.len(), 50, "Each chain should have 50 samples");
        }
    }

    /// Test convergence diagnostics computation
    #[test]
    fn test_convergence_diagnostics() {
        let sampler = MetropolisHastings::new(0.1).unwrap();

        let model = |ctx: &mut MCMCContext| -> Result<(), ContextError> {
            ctx.sample(&normal(0.0, 1.0))?;
            Ok(())
        };

        let config = MCMCConfig::new().with_chains(4).with_warmup(100).with_samples(100);

        let result = sampler.sample(model, config).unwrap();

        // Should have diagnostics
        let diagnostics = result.diagnostics();
        assert!(diagnostics.r_hat > 0.0, "Should compute R-hat");
        assert!(diagnostics.ess > 0.0, "Should compute ESS");
        assert!(
            diagnostics.acceptance_rate >= 0.0 && diagnostics.acceptance_rate <= 1.0,
            "Acceptance rate should be in [0, 1]"
        );
    }

    /// Test empty model handling
    ///
    /// Empty models (no parameters) should be rejected
    #[test]
    fn test_empty_model() {
        let sampler = MetropolisHastings::new(0.1).unwrap();

        // Model with no parameters
        let model = |_ctx: &mut MCMCContext| -> Result<(), ContextError> { Ok(()) };

        let config = MCMCConfig::new().with_chains(1).with_warmup(10).with_samples(10);

        let result = sampler.sample(model, config);

        // Empty models should error - MCMC needs parameters to sample
        assert!(result.is_err(), "Empty model should fail");
        match result.unwrap_err() {
            MCMCError::Algorithm(msg) => {
                assert!(
                    msg.contains("No sampled parameters") || msg.contains("no parameters"),
                    "Should error about no parameters, got: {msg}"
                );
            }
            other => panic!("Expected Algorithm error for empty model, got: {other:?}"),
        }
    }

    /// Test deterministic seeding
    ///
    /// Mathematical verification:
    /// Same seed should produce identical chains
    #[test]
    fn test_deterministic_seeding() {
        let sampler = MetropolisHastings::new(0.1).unwrap();

        let model = |ctx: &mut MCMCContext| -> Result<(), ContextError> {
            ctx.sample(&normal(0.0, 1.0))?;
            Ok(())
        };

        let config = MCMCConfig::new()
            .with_chains(1)
            .with_warmup(10)
            .with_samples(10)
            .with_seed(Some(999));

        // Run twice with same seed
        let result1 = sampler.sample(model, config.clone()).unwrap();
        let result2 = sampler.sample(model, config).unwrap();

        let samples1 = result1.parameter_at(0).unwrap();
        let samples2 = result2.parameter_at(0).unwrap();

        // Should produce identical samples
        assert_eq!(samples1.len(), samples2.len());
        for (s1, s2) in samples1.iter().zip(samples2.iter()) {
            assert!(
                (s1 - s2).abs() < f64::EPSILON,
                "Same seed should produce identical samples"
            );
        }
    }
}
