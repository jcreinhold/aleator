//! Primary inference entry point.
//!
//! This module provides the thin, user-facing interface for RAM sampling.
//! All complexity is hidden behind a single function call.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]

use aleator_address::Address;
use aleator_diagnostics::{ChainDiagnostics, compute_basic_ess, compute_basic_rhat};
use aleator_distributions::sampling::new_rng_seeded;
use aleator_math::{ParameterVector, ParameterVectorView};
use aleator_model::ContextError;
use fxhash::FxHashMap;
use std::time::Instant;
use tracing::{debug, info, trace};

use super::result::{MCMCResult as RAMResult, ParameterSamples};
use super::{RAMConfig, RAMError};
use crate::adaptation::ram::RobustAdaptiveMetropolis;
use crate::distributions::transforms::{transform_from_unconstrained, transform_to_unconstrained};
use crate::sampling::RAMContext;

/// Run RAM inference on a probabilistic model.
///
/// Robust Adaptive Metropolis adaptively learns the optimal proposal
/// covariance during sampling, making it ideal for multivariate problems
/// with unknown correlation structure.
///
/// # Example
/// ```rust,ignore
/// use aleator_ram::{ram, RAMConfig, RAMContext};
///
/// let model = |ctx: &mut RAMContext| -> Result<(), ContextError> {
///     let p = ctx.sample(&beta(1.0, 1.0))?;
///     ctx.observe(&bernoulli(p), 1.0)?;
///     Ok(())
/// };
///
/// // Use default configuration
/// let result = ram(model, RAMConfig::default())?;
///
/// // Or customize configuration
/// let config = RAMConfig::new()
///     .with_samples(50_000)
///     .with_warmup(2000);
/// let result = ram(model, config)?;
///
/// // Access results by parameter position
/// let posterior = result.parameter_at(0);
/// ```
///
/// # Errors
///
/// Returns `RAMError` if:
/// - The configuration is invalid
/// - The model execution fails during sampling
/// - The sampler encounters numerical instability
#[allow(clippy::needless_pass_by_value)] // For consistency with other inference APIs
pub fn ram<F>(model: F, config: RAMConfig) -> Result<RAMResult, RAMError>
where
    F: Fn(&mut RAMContext) -> Result<(), ContextError> + Send + Sync,
{
    // Validate configuration
    config.validate()?;

    info!(
        chains = config.chains,
        samples = config.samples,
        warmup = config.warmup,
        step_size = config.step_size,
        "Starting RAM inference"
    );

    let start_time = Instant::now();

    // Run chains (sequentially for now, parallel later)
    let mut all_chains = Vec::with_capacity(config.chains);
    let mut all_parameter_orders = Vec::new();
    let mut all_name_mappings = Vec::new();

    for chain_id in 0..config.chains {
        let chain_seed = config.seed.map_or(chain_id as u64, |s| s + chain_id as u64);

        debug!(chain_id, seed = chain_seed, "Starting chain");

        let (chain_samples, parameter_order, name_mapping, acceptance_rate) =
            run_single_chain(&model, &config, chain_seed, chain_id)?;

        all_chains.push((chain_samples, acceptance_rate));
        all_parameter_orders.push(parameter_order);
        all_name_mappings.push(name_mapping);
    }

    // Merge results and compute diagnostics
    let result = merge_chain_results(
        &all_chains,
        &all_parameter_orders,
        &all_name_mappings,
        start_time.elapsed().as_secs_f64(),
    )?;

    info!(
        elapsed_secs = start_time.elapsed().as_secs_f64(),
        r_hat = result.r_hat(),
        ess = result.ess(),
        acceptance_rate = result.acceptance_rate(),
        "RAM inference completed"
    );

    Ok(result)
}

/// Run a single RAM chain.
#[allow(clippy::cognitive_complexity)]
fn run_single_chain<F>(
    model: &F,
    config: &RAMConfig,
    seed: u64,
    chain_id: usize,
) -> Result<(Vec<Vec<f64>>, Vec<Address>, FxHashMap<&'static str, Vec<Address>>, f64), RAMError>
where
    F: Fn(&mut RAMContext) -> Result<(), ContextError>,
{
    let mut rng = new_rng_seeded(seed);
    let mut ctx = RAMContext::with_seed(seed);

    // Initial model run to determine dimension
    model(&mut ctx).map_err(|e| RAMError::Model(e.to_string()))?;

    let dimension = ctx.parameter_order().len();
    if dimension == 0 {
        return Err(RAMError::Configuration("Model has no parameters to sample".into()));
    }

    debug!(chain_id, dimension, "Initialized chain with {} parameters", dimension);

    // Initialize RAM sampler with adaptation config derived from API config
    let adaptation_config = crate::adaptation::config::RAMConfig {
        target_acceptance: 0.234, // Optimal for multivariate
        gamma: 2.0 / 3.0,         // Standard RAM choice
        max_adaptation: 0.3,      // Conservative stability
        initial_scale_factor: 2.38,
        warmup: config.warmup,
        samples: config.samples,
        seed: config.seed,
    };
    let mut ram_sampler =
        RobustAdaptiveMetropolis::new(dimension, config.step_size.unwrap_or(1.0), Some(&adaptation_config))?;

    // Get initial parameters in both constrained and unconstrained spaces
    let mut current_params_constrained = ParameterVector::zeros(dimension);
    let mut current_params_unconstrained = ParameterVector::zeros(dimension);
    for (i, &addr) in ctx.parameter_order().iter().enumerate() {
        if let Some(site) = ctx.trace().get(addr) {
            if let Some(elem) = current_params_constrained.get_mut(i) {
                *elem = site.value;
            }
            // Transform to unconstrained space for RAM proposals
            if let Some(elem) = current_params_unconstrained.get_mut(i) {
                *elem = transform_to_unconstrained(site.value, &site.distribution);
            }
        }
    }
    let mut current_log_prob = ctx.log_prob();

    // Storage for samples (only store post-warmup samples)
    let mut samples = Vec::with_capacity(config.samples);
    let mut accepted = 0usize;
    let mut total_iterations = 0usize;

    // Combined warmup + sampling loop
    let total_iter = config.warmup + config.samples;

    for iter in 0..total_iter {
        total_iterations += 1;

        trace!(chain_id, iter, "Starting iteration {}", iter);

        // Log current state periodically
        if iter % 100 == 0 {
            debug!(
                chain_id,
                iter,
                "Current params (constrained): {:?}",
                &current_params_constrained.as_slice()[..dimension.min(3)]
            );
            debug!(
                chain_id,
                iter,
                "Current params (unconstrained): {:?}",
                &current_params_unconstrained.as_slice()[..dimension.min(3)]
            );
            debug!(chain_id, iter, current_log_prob, "Current log prob");
        }

        // Propose new parameters in unconstrained space
        let current_unconstrained_view = ParameterVectorView::new(&current_params_unconstrained);
        let proposed_unconstrained = ram_sampler.propose(&current_unconstrained_view, &mut rng)?;

        trace!(
            chain_id,
            iter,
            "Proposed (unconstrained): {:?}",
            &proposed_unconstrained.as_slice()[..dimension.min(3)]
        );

        // Transform proposed parameters back to constrained space and compute Jacobian
        let mut proposed_constrained = ParameterVector::zeros(dimension);
        let mut log_jacobian_adjustment = 0.0;
        let mut proposed_trace = ctx.trace().clone();

        // Update trace with proposed parameter values (in constrained space)
        for (i, &addr) in ctx.parameter_order().iter().enumerate() {
            if i < dimension
                && let Some(proposed_unconstrained_value) = proposed_unconstrained.get(i)
            {
                // Get the distribution for this parameter from the current trace
                if let Some(site) = proposed_trace.get(addr) {
                    let dist = &site.distribution;

                    // Transform back to constrained space
                    let proposed_constrained_value = transform_from_unconstrained(*proposed_unconstrained_value, dist);

                    // Store in constrained parameter vector
                    if let Some(elem) = proposed_constrained.get_mut(i) {
                        *elem = proposed_constrained_value;
                    }

                    // Compute log probability in constrained space
                    let new_log_prob = dist.log_prob(proposed_constrained_value);

                    // Update trace with constrained value
                    proposed_trace
                        .update_value(addr, proposed_constrained_value, new_log_prob)
                        .map_err(|e| RAMError::Model(e.to_string()))?;

                    // Compute Jacobian adjustment: log|J(proposed)| - log|J(current)|
                    if let Some(current_constrained_value) = current_params_constrained.get(i) {
                        use crate::distributions::transforms::log_jacobian_adjustment as compute_log_jacobian;
                        let log_j_current = compute_log_jacobian(*current_constrained_value, 0.0, dist);
                        let log_j_proposed = compute_log_jacobian(proposed_constrained_value, 0.0, dist);
                        log_jacobian_adjustment += log_j_proposed - log_j_current;
                    }
                }
            }
        }

        // Replay model with proposed trace to compute observation likelihoods
        let (final_trace, ()) = ctx
            .replay_with_trace(proposed_trace, |ctx| {
                model(ctx)?;
                Ok(())
            })
            .map_err(|e| RAMError::Model(e.to_string()))?;

        let proposed_log_prob = final_trace.total_log_prob();

        // Metropolis-Hastings acceptance with Jacobian adjustment
        let log_alpha = proposed_log_prob - current_log_prob + log_jacobian_adjustment;
        let accept = log_alpha >= 0.0 || rng.f64() < log_alpha.exp();

        trace!(
            chain_id,
            iter,
            "MH: proposed_log_prob={:.4}, current_log_prob={:.4}, log_jacobian={:.4}, log_alpha={:.4}, accept={}",
            proposed_log_prob,
            current_log_prob,
            log_jacobian_adjustment,
            log_alpha,
            accept
        );

        // Adapt during warmup in unconstrained space
        if iter < config.warmup {
            let proposed_unconstrained_view = ParameterVectorView::new(&proposed_unconstrained);
            ram_sampler.adapt(&current_unconstrained_view, &proposed_unconstrained_view, accept);
        }

        if accept {
            trace!(chain_id, iter, "Accepting proposal");

            // Store old values for verification
            let old_constrained = current_params_constrained.clone();
            let old_unconstrained = current_params_unconstrained.clone();

            current_params_constrained = proposed_constrained;
            current_params_unconstrained = proposed_unconstrained;
            current_log_prob = proposed_log_prob;
            accepted += 1;
            // CRITICAL: Update the context's trace to the accepted trace!
            ctx.set_trace(final_trace);

            // Verify the update worked
            trace!(
                chain_id,
                iter,
                "Updated: constrained {:?} -> {:?}",
                &old_constrained.as_slice()[..dimension.min(3)],
                &current_params_constrained.as_slice()[..dimension.min(3)]
            );
            trace!(
                chain_id,
                iter,
                "Updated: unconstrained {:?} -> {:?}",
                &old_unconstrained.as_slice()[..dimension.min(3)],
                &current_params_unconstrained.as_slice()[..dimension.min(3)]
            );
        } else {
            trace!(chain_id, iter, "Rejecting proposal");
        }

        // Store post-warmup samples (in constrained space)
        if iter >= config.warmup {
            let sample = current_params_constrained.as_slice().to_vec();
            trace!(
                chain_id,
                iter,
                "Storing sample {}: {:?}",
                samples.len(),
                &sample[..dimension.min(3)]
            );
            samples.push(sample);
        }

        // Progress logging
        if (iter + 1) % 1000 == 0 {
            let current_acceptance = accepted as f64 / total_iterations as f64;
            trace!(
                chain_id,
                iteration = iter + 1,
                acceptance_rate = current_acceptance,
                "Chain progress"
            );
        }
    }

    let acceptance_rate = accepted as f64 / total_iterations as f64;

    // Debug: Check if samples are actually different
    if samples.len() > 1 {
        let first_sample = &samples[0];
        let last_sample = &samples[samples.len() - 1];
        let samples_differ = first_sample != last_sample;
        debug!(
            chain_id,
            "First sample: {:?}, Last sample: {:?}, Differ: {}",
            &first_sample[..dimension.min(3)],
            &last_sample[..dimension.min(3)],
            samples_differ
        );

        // Count unique samples
        let mut unique_samples = std::collections::HashSet::new();
        for sample in &samples {
            // Convert to string for HashSet comparison
            let sample_str = format!("{sample:?}");
            unique_samples.insert(sample_str);
        }
        debug!(chain_id, "Unique samples: {}/{}", unique_samples.len(), samples.len());
    }

    debug!(chain_id, acceptance_rate, samples = samples.len(), "Chain completed");

    // Extract parameter order and name mappings from the last context
    let parameter_order = ctx.parameter_order().to_vec();
    let name_mapping = ctx.name_to_addresses().clone();

    Ok((samples, parameter_order, name_mapping, acceptance_rate))
}

/// Merge results from multiple chains.
fn merge_chain_results(
    all_chains: &[(Vec<Vec<f64>>, f64)],
    all_parameter_orders: &[Vec<Address>],
    all_name_mappings: &[FxHashMap<&'static str, Vec<Address>>],
    elapsed_secs: f64,
) -> Result<RAMResult, RAMError> {
    if all_chains.is_empty() {
        return Err(RAMError::Configuration("No chains to merge".into()));
    }

    // Use first chain's structure (they should all be identical)
    let parameter_order = all_parameter_orders[0].clone();
    let name_mapping = all_name_mappings[0].clone();
    let n_params = parameter_order.len();

    // Organize samples by parameter
    let mut parameter_samples = ParameterSamples::new();

    for (param_idx, &addr) in parameter_order.iter().enumerate() {
        // Collect samples for this parameter from all chains
        let mut combined_samples = Vec::new();
        let mut chain_samples = Vec::new();

        for (chain, _acceptance) in all_chains {
            let mut this_chain = Vec::new();
            for sample in chain {
                if param_idx < sample.len() {
                    let value = sample[param_idx];
                    combined_samples.push(value);
                    this_chain.push(value);
                }
            }
            chain_samples.push(this_chain);
        }

        parameter_samples.samples.insert(addr, combined_samples);
        parameter_samples.chains.insert(addr, chain_samples);
    }

    // Compute diagnostics for each parameter
    let mut parameter_diagnostics = Vec::with_capacity(n_params);
    let mut worst_r_hat = 0.0f64;
    let mut min_ess = f64::INFINITY;

    // Compute average acceptance rate across chains
    let total_acceptance = if all_chains.is_empty() {
        0.0
    } else {
        all_chains.iter().map(|(_, acc)| acc).sum::<f64>() / all_chains.len() as f64
    };

    for &addr in &parameter_order {
        if let Some(chains) = parameter_samples.chains.get(&addr) {
            // Compute R-hat
            let r_hat = compute_basic_rhat(chains, 0);
            worst_r_hat = worst_r_hat.max(r_hat);

            // Compute ESS
            let ess = compute_basic_ess(chains, 0);
            min_ess = min_ess.min(ess);

            let diag = ChainDiagnostics {
                r_hat,
                ess,
                ess_per_second: ess / elapsed_secs,
                max_rhat: r_hat,
                min_bulk_ess: ess,
                min_tail_ess: ess * 0.9, // Approximation
                num_chains: all_chains.len(),
                samples_per_chain: if !all_chains.is_empty() && !all_chains[0].0.is_empty() {
                    all_chains[0].0.len()
                } else {
                    0
                },
                acceptance_rate: total_acceptance,
                divergences: 0,
                param_diagnostics: Vec::new(), // Empty for now
            };

            parameter_diagnostics.push(diag);
        }
    }

    // Overall diagnostics (worst case across parameters)
    let overall_diagnostics = ChainDiagnostics {
        r_hat: worst_r_hat,
        ess: min_ess,
        ess_per_second: min_ess / elapsed_secs,
        max_rhat: worst_r_hat,
        min_bulk_ess: min_ess,
        min_tail_ess: min_ess * 0.9,
        num_chains: all_chains.len(),
        samples_per_chain: if !all_chains.is_empty() && !all_chains[0].0.is_empty() {
            all_chains[0].0.len()
        } else {
            0
        },
        acceptance_rate: total_acceptance,
        divergences: 0,
        param_diagnostics: Vec::new(), // Could populate with per-parameter diagnostics
    };

    // Convert name mapping to use String keys
    let name_to_addresses: FxHashMap<String, Vec<Address>> =
        name_mapping.into_iter().map(|(k, v)| (k.to_string(), v)).collect();

    Ok(RAMResult {
        parameter_samples,
        parameter_order,
        name_to_addresses,
        diagnostics: overall_diagnostics,
        parameter_diagnostics,
    })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::arithmetic_side_effects)]
    #![allow(clippy::expect_used)]
    #![allow(clippy::float_cmp)]
    #![allow(clippy::indexing_slicing)]
    #![allow(clippy::panic)]
    #![allow(clippy::unwrap_used)]

    use super::*;
    use crate::sampling::RAMContext;
    use aleator_distributions::{bernoulli, beta, normal};
    use aleator_model::Context;

    // Type alias for convenience in tests
    type TestModel = Box<dyn Fn(&mut RAMContext) -> Result<(), ContextError> + Send + Sync>;

    /// Helper function to create a simple beta-bernoulli model.
    ///
    /// # Mathematical Model
    /// Prior: p ~ Beta(α, β)
    /// Likelihood: x ~ Bernoulli(p)
    /// Posterior: p | x ~ Beta(α + Σx, β + n - Σx)
    fn beta_bernoulli_model(alpha: f64, beta_param: f64, observations: Vec<f64>) -> TestModel {
        Box::new(move |ctx: &mut RAMContext| -> Result<(), ContextError> {
            // Sample from prior
            let p = ctx.sample(&beta(alpha, beta_param))?;

            // Observe data
            for &obs in &observations {
                ctx.observe(&bernoulli(p), obs)?;
            }

            Ok(())
        })
    }

    /// Test basic RAM inference with default configuration.
    #[test]
    fn test_ram_default_config() {
        // Create a simple model
        let model = beta_bernoulli_model(1.0, 1.0, vec![1.0, 0.0, 1.0]);

        // Run with default configuration
        let result = ram(model, RAMConfig::default());

        // Should now work!
        assert!(result.is_ok(), "RAM should be implemented");
        let result = result.unwrap();
        assert!(result.num_parameters() > 0);
    }

    /// Test RAM with custom configuration.
    #[test]
    fn test_ram_custom_config() {
        let model = beta_bernoulli_model(2.0, 2.0, vec![1.0]);

        // Custom configuration with small samples for fast test
        let config = RAMConfig::new()
            .with_chains(2)
            .with_samples(10)
            .with_warmup(5)
            .with_step_size(0.5)
            .with_seed(Some(42));

        let result = ram(model, config);

        assert!(result.is_ok());
        let result = result.unwrap();
        assert_eq!(result.num_parameters(), 1);
    }

    /// Test configuration validation.
    #[test]
    fn test_ram_config_validation() {
        let model: TestModel = Box::new(|_ctx: &mut RAMContext| Ok(()));

        // Invalid config with 0 chains
        let config = RAMConfig {
            chains: 0,
            ..Default::default()
        };

        let result = ram(model, config);
        assert!(result.is_err());
        if let Err(RAMError::Configuration(msg)) = result {
            assert!(msg.contains("chains"));
        }
    }

    /// Test reproducibility with seed.
    #[test]
    fn test_ram_reproducibility() {
        // Create the same model twice
        let model1: TestModel = Box::new(|ctx: &mut RAMContext| -> Result<(), ContextError> {
            ctx.sample(&normal(0.0, 1.0))?;
            Ok(())
        });
        let model2: TestModel = Box::new(|ctx: &mut RAMContext| -> Result<(), ContextError> {
            ctx.sample(&normal(0.0, 1.0))?;
            Ok(())
        });

        let config = RAMConfig::new()
            .with_chains(1)
            .with_samples(10)
            .with_warmup(5)
            .with_seed(Some(12345));

        let result1 = ram(model1, config.clone());
        let result2 = ram(model2, config);

        assert!(result1.is_ok());
        assert!(result2.is_ok());

        // With same seed, should get same results
        let result1_unwrapped = result1.unwrap();
        let result2_unwrapped = result2.unwrap();
        let samples1 = result1_unwrapped.parameter_at(0).unwrap();
        let samples2 = result2_unwrapped.parameter_at(0).unwrap();

        // First few samples should be identical with same seed
        for i in 0..5.min(samples1.len()).min(samples2.len()) {
            assert_eq!(samples1[i], samples2[i], "Samples should be reproducible with seed");
        }
    }
}
