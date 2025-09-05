//! Primary inference entry point.
//!
//! This module provides the thin, user-facing interface for SMC sampling.
//! All complexity is hidden behind a single function call.

use crate::sampling::{SMC, SMCContext};
use crate::{SMCConfig, SMCError, SMCResult};
use aleator_model::ContextError;

/// Run SMC inference on a sequence of observations.
///
/// This is the single entry point for all SMC sampling. Pass a model,
/// observations, and configuration to get particle-filtered results.
///
/// # Example
/// ```rust,ignore
/// use aleator_smc::{smc, SMCConfig};
///
/// let model = |ctx: &mut SMCContext, obs: &f64, prev: Option<&f64>, t: usize|
///     -> Result<f64, ContextError> {
///     let state = if t == 0 {
///         ctx.sample(&normal(0.0, 1.0))?
///     } else {
///         ctx.sample(&normal(prev.unwrap(), 0.1))?
///     };
///     ctx.observe(&normal(state, 0.5), *obs)?;
///     Ok(state)
/// };
///
/// let observations = vec![1.0, 1.5, 0.8, 1.2];
///
/// // Use default configuration
/// let result = smc(model, &observations, SMCConfig::default())?;
///
/// // Or customize configuration
/// let config = SMCConfig::new(1000)
///     .resampling_threshold(0.5);
/// let result = smc(model, &observations, config)?;
///
/// println!("Log marginal likelihood: {:.3}", result.log_marginal_likelihood);
/// ```
///
/// # Errors
///
/// Returns `SMCError` if:
/// - The model execution fails during sampling
/// - Particle weights become degenerate (all zero)
/// - Memory allocation fails
pub fn smc<F, T, O>(model: F, observations: &[O], config: &SMCConfig) -> Result<SMCResult<T>, SMCError>
where
    F: Fn(&mut SMCContext, &O, Option<&T>, usize) -> Result<T, ContextError> + Send + Sync,
    T: Clone + Send + Sync,
    O: Sync,
{
    let sampler = SMC::new();
    sampler.run(model, observations, config)
}

/// Run SMC inference with default configuration.
///
/// Convenience function that uses sensible defaults (1000 particles,
/// resampling threshold of 0.5).
///
/// # Example
/// ```rust,ignore
/// use aleator_smc::smc_default;
///
/// let model = |ctx: &mut SMCContext, obs: &f64, prev: Option<&f64>, t: usize|
///     -> Result<f64, ContextError> {
///     // Model implementation
///     Ok(0.0)
/// };
///
/// let observations = vec![1.0, 1.5, 0.8];
/// let result = smc_default(model, &observations)?;
/// ```
///
/// # Errors
/// Returns `SMCError` if:
/// - The model execution fails during sampling
/// - Particle weights become degenerate (all zero)
/// - Memory allocation fails
pub fn smc_default<F, T, O>(model: F, observations: &[O]) -> Result<SMCResult<T>, SMCError>
where
    F: Fn(&mut SMCContext, &O, Option<&T>, usize) -> Result<T, ContextError> + Send + Sync,
    T: Clone + Send + Sync,
    O: Sync,
{
    smc(model, observations, &SMCConfig::default())
}
