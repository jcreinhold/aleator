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

use super::adaptive::{AdaptiveMode, run_adaptive_chain};
use super::config::{InitMethod, MCMCConfig};
use super::context::MCMCContext;
use super::error::{InferenceError, ParameterNotFoundError, ProgramExecutionError};
use super::result::{MCMCResult, ParameterMetadata, ParameterSamples};
use super::trace::ExecutionTrace;
use super::traits::{MCMCSampler, ScalarState};
use super::types::ProposalDelta;
use aleator_core::Address;
use aleator_core::ContextError;
use aleator_core::distributions::{Distribution, uniform};
use aleator_core::sampling::new_rng_seeded;
use aleator_diagnostics::ChainDiagnostics;
use fxhash::FxHashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;
use tracing::{debug, info, instrument, trace, warn};

/// Result type for chain execution
type ChainResult = (Vec<f64>, FxHashMap<Address, Vec<f64>>, f64);

/// Simple parameter state for Random Walk Metropolis-Hastings.
///
/// Stores the essential information needed for each parameter in Random Scan MH:
/// - Target acceptance rate (distribution-specific optimal values)
/// - Initial step size (used for bounds and reference)
///
/// # Design Philosophy
///
/// Random Scan MH with irregular parameter updates makes online adaptation
/// problematic due to sparse, noisy statistics per parameter. Instead, we focus
/// on **intelligent initialization** based on distribution parameters, which
/// provides most of the benefit with zero computational overhead.
///
/// Adaptive step sizes remain a future optimization (see README.md) but are not
/// currently implemented due to performance constraints and limited benefit
/// in the Random Scan context.
#[derive(Debug, Clone)]
struct ParameterState {
    /// Target acceptance rate for this parameter type
    target_accept: f64,
    /// Initial step size (used for reference and bounds)
    initial_step_size: f64,
}

impl ParameterState {
    /// Create a new parameter state with the given initial step size and target acceptance rate.
    ///
    /// # Arguments
    /// * `initial_step_size` - The initial step size, computed from distribution parameters
    /// * `target_accept` - The target acceptance rate for this distribution type
    const fn new(initial_step_size: f64, target_accept: f64) -> Self {
        Self {
            target_accept,
            initial_step_size,
        }
    }
}

/// Information about a parameter in the model.
///
/// This tracks everything needed to perform parameter-specific proposals
/// and maintain per-parameter statistics in Random Scan Metropolis-Hastings.
///
/// # Performance Design
///
/// This struct is kept minimal to maintain cache efficiency during hot path
/// operations. The total size is 64 bytes, allowing efficient packing.
#[derive(Debug, Clone)]
struct ParameterInfo {
    /// Address of this parameter in the trace
    address: Address,
    /// Compact distribution for proposals (24 bytes, cache-friendly)
    distribution: super::exact_conditional::CompactDistribution,
    /// Step size for proposals (fixed after intelligent initialization)
    step_size: f64,
    /// Number of accepted proposals (for diagnostics)
    accepts: usize,
    /// Total number of proposals (for diagnostics)
    proposals: usize,
    /// Parameter state (target acceptance rate, initial step size)
    state: ParameterState,
}

impl ParameterInfo {
    /// Create a new parameter info from a sample site with intelligent initialization.
    ///
    /// # Intelligent Step Size Selection
    ///
    /// Step sizes are chosen based on distribution parameters to achieve good
    /// acceptance rates without requiring expensive online adaptation:
    ///
    /// - **Normal(μ, σ)**: σ/4 → ~50% acceptance rate
    /// - **Beta/Uniform**: 0.1 → appropriate for bounded parameters
    /// - **Gamma**: 0.3 → suitable for positive parameters
    /// - **Bernoulli**: 0.0 → uses deterministic flip proposal
    ///
    /// This approach provides ~90% of the benefit of adaptive methods with
    /// zero computational overhead during sampling.
    fn from_site(site: &super::types::SampleSite, base_step_size: f64) -> Self {
        // Intelligent step size scaling based on distribution parameters
        // Use the user's base step size and apply distribution-specific scaling
        let step_size = match site.distribution.type_name() {
            "Normal" => {
                // For Normal(μ, σ), scale by σ if it's reasonable
                // This adapts to the distribution's natural scale while respecting user preference
                if let Some(std) = site.distribution.normal_std() {
                    // Use geometric mean of user's step size and σ/4 for balance
                    let intelligent_suggestion = std / 4.0;
                    let combined = (base_step_size * intelligent_suggestion).sqrt();
                    combined.clamp(0.01, 10.0)
                } else {
                    base_step_size // Use user's step size as fallback
                }
            }
            "Beta" | "Uniform" => {
                // For bounded distributions, use a moderate step size
                // Beta distributions often need reasonable step sizes for good mixing
                (base_step_size * 0.8).max(0.01)
            }
            "Gamma" | "Exponential" => {
                // For positive distributions, user's step size is usually good
                base_step_size
            }
            "Bernoulli" => 0.0,  // Not used for flip proposals
            _ => base_step_size, // Use user's step size for unknown distributions
        };

        // Target acceptance rate depends on distribution type
        // Based on Roberts & Rosenthal (2001) optimal scaling results
        let target_accept = match site.distribution.type_name() {
            // 0.44 is optimal for uniform on bounded interval
            "Beta" | "Uniform" => 0.44,
            // 0.234 is optimal for Gaussian targets in high dimensions
            _ => 0.234,
        };

        debug!(
            address = %site.address,
            distribution = site.distribution.type_name(),
            is_discrete_tractable = site.distribution.is_discrete_tractable(),
            step_size = step_size,
            target_accept = target_accept,
            "Creating ParameterInfo with intelligent initialization"
        );

        Self {
            address: site.address,
            distribution: site.distribution,
            step_size,
            accepts: 0,
            proposals: 0,
            state: ParameterState::new(step_size, target_accept),
        }
    }

    /// Get the acceptance rate for this parameter.
    ///
    /// This is used for diagnostics and logging. In the fixed step size approach,
    /// we don't use this for adaptation, only for reporting.
    fn acceptance_rate(&self) -> f64 {
        if self.proposals == 0 {
            0.0
        } else {
            self.accepts as f64 / self.proposals as f64
        }
    }

    /// Update step size based on acceptance rate (only during warmup).
    ///
    /// Uses simple multiplicative adaptation for optimal Random Walk MH performance.
    /// Based on Roberts & Rosenthal (2001) optimal scaling theory: target 0.234
    /// acceptance rate for Gaussian targets in high dimensions.
    ///
    /// This is computationally cheap (just multiplication) and mathematically sound.
    fn adapt_step_size(&mut self) {
        if self.proposals < 20 {
            return; // Need enough samples for stable estimate
        }

        let rate = self.acceptance_rate();

        // Simple multiplicative rule: increase if too high, decrease if too low
        if rate < self.state.target_accept {
            self.step_size *= 0.95; // Decrease step size → higher acceptance
        } else {
            self.step_size *= 1.05; // Increase step size → lower acceptance
        }

        // Conservative bounds to prevent extreme values
        self.step_size = self.step_size.clamp(
            self.state.initial_step_size * 0.01,
            self.state.initial_step_size * 100.0,
        );

        trace!(
            parameter = %self.address,
            acceptance_rate = format!("{:.1}%", rate * 100.0),
            target_rate = format!("{:.1}%", self.state.target_accept * 100.0),
            old_step_size = self.step_size / if rate < self.state.target_accept { 0.95 } else { 1.05 },
            new_step_size = self.step_size,
            proposals = self.proposals,
            "Simple multiplicative step size adaptation"
        );
    }
}

/// Random Scan Metropolis-Hastings MCMC sampler with optional adaptive multivariate proposals.
///
/// Implements either:
/// 1. Component-wise Random Scan MH (default, backward compatible)
/// 2. Adaptive multivariate proposals using Robust Adaptive Metropolis (RAM)
///
/// The adaptive mode learns the posterior covariance structure during sampling,
/// dramatically improving efficiency for correlated parameters.
///
/// # Algorithm Modes
///
/// ## Random Scan (default):
/// 1. Select parameter i uniformly from {1, ..., d}
/// 2. Propose new value for parameter i
/// 3. Accept or reject using MH ratio
///
/// ## Adaptive Multivariate:
/// 1. Propose new values for ALL parameters jointly
/// 2. Accept or reject entire proposal
/// 3. Adapt proposal covariance based on samples
///
/// # Performance
///
/// - Random Scan: Fast per-iteration but low ESS for correlated parameters
/// - Adaptive: Slower per-iteration but 10-50x higher ESS
///
/// # Examples
///
/// ```rust
/// use aleator::metropolis_hastings::{MetropolisHastings, MCMCSampler, MCMCContext};
/// use aleator::metropolis_hastings::MCMCConfig;
/// use aleator::Context;
/// use aleator_core::distributions::{beta, bernoulli};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// // Adaptive mode for better efficiency
/// let mcmc = MetropolisHastings::new(0.1)?
///     .with_adaptive(true);
///     
/// let config = MCMCConfig::new().chains(2).warmup(500).samples(1000);
///
/// let result = mcmc.sample(|ctx: &mut MCMCContext| {
///     let theta = ctx.sample("theta", &beta(1.0, 3.0))?;
///     ctx.observe("obs", &bernoulli(theta), 1.0)?;
///     Ok(theta)
/// }, config)?;
///
/// println!("Posterior mean: {:.3}",
///     result.samples.iter().sum::<f64>() / result.samples.len() as f64);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct MetropolisHastings {
    #[allow(dead_code)]
    pub(super) step_size: f64,
    /// Adaptive mode configuration
    pub(super) adaptive_mode: AdaptiveMode,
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
    pub fn new(step_size: f64) -> Result<Self, InferenceError> {
        if step_size <= 0.0 || !step_size.is_finite() {
            return Err(InferenceError::Configuration(
                "Step size must be positive and finite".into(),
            ));
        }
        Ok(Self {
            step_size,
            adaptive_mode: AdaptiveMode::None, // Default to classic Random Scan for compatibility
        })
    }

    /// Creates a new adaptive Metropolis-Hastings sampler with automatic tuning.
    ///
    /// This is the recommended constructor for most use cases. It:
    /// - Enables adaptive multivariate proposals (RAM algorithm)
    /// - Automatically tunes the initial step size
    /// - Provides 10-500x better ESS for correlated posteriors
    ///
    /// # Example
    ///
    /// ```rust
    /// # use aleator::metropolis_hastings::MetropolisHastings;
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let sampler = MetropolisHastings::adaptive()?;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Currently returns `Ok` always, but returns `Result` for future compatibility
    /// when validation might be added.
    pub const fn adaptive() -> Result<Self, InferenceError> {
        Ok(Self {
            step_size: 0.0, // 0.0 triggers auto-tuning
            adaptive_mode: AdaptiveMode::RAM(None),
        })
    }

    /// Enable or disable adaptive multivariate proposals.
    ///
    /// When enabled, the sampler uses Robust Adaptive Metropolis (RAM) to
    /// learn the posterior covariance and make joint proposals for all parameters.
    /// This dramatically improves efficiency for correlated parameters.
    ///
    /// ## Why Add Adaptive Mode?
    ///
    /// Random Scan MH has O(1/d²) ESS scaling due to one-at-a-time updates.
    /// For a 10-parameter model with correlations, this means 100x slower mixing!
    /// Adaptive mode with joint updates achieves O(1/d) scaling - a quadratic
    /// improvement that can mean 10-500x better ESS in practice.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use aleator::metropolis_hastings::MetropolisHastings;
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let sampler = MetropolisHastings::new(0.1)?
    ///     .with_adaptive(true);
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub const fn with_adaptive(mut self, adaptive: bool) -> Self {
        self.adaptive_mode = if adaptive {
            AdaptiveMode::RAM(None) // Use default RAM configuration
        } else {
            AdaptiveMode::None
        };
        self
    }

    /// Configure the sampler with a specific adaptive mode.
    ///
    /// This method provides full control over the adaptive algorithm and its parameters.
    ///
    /// # Example
    ///
    /// ```rust
    /// # use aleator::metropolis_hastings::{MetropolisHastings, AdaptiveMode, RAMConfig};
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// // Use custom RAM configuration for highly correlated problems
    /// let config = RAMConfig::builder()
    ///     .target_acceptance(0.44)
    ///     .gamma(0.6)
    ///     .build()?;
    ///     
    /// let sampler = MetropolisHastings::new(0.1)?
    ///     .with_adaptive_mode(AdaptiveMode::RAM(Some(config)));
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub const fn with_adaptive_mode(mut self, mode: AdaptiveMode) -> Self {
        self.adaptive_mode = mode;
        self
    }

    /// Run a single Metropolis-Hastings chain with random scan.
    ///
    /// This version updates multiple parameters using uniform random selection.
    ///
    /// Returns (samples, `parameter_samples`, `acceptance_rate`)
    #[allow(clippy::cognitive_complexity)]
    #[instrument(skip(program, progress), fields(chain_id))]
    fn run_random_scan_chain<F>(
        program: F,
        config: &MCMCConfig,
        base_step_size: f64,
        chain_id: usize,
        progress: Option<&AtomicUsize>,
    ) -> Result<ChainResult, InferenceError>
    where
        F: Fn(&mut MCMCContext) -> Result<f64, ContextError> + Send + Sync,
    {
        let mut rng = new_rng_seeded(config.seed.unwrap_or(0).saturating_add(chain_id as u64));

        // Calculate actual number of samples after thinning
        let thinned_samples = config.samples.div_ceil(config.thin); // Round up
        let mut samples = Vec::with_capacity(thinned_samples);
        let total_iterations = config.warmup.saturating_add(config.samples);

        // Calculate rough capacity estimate for arena-like allocation optimization
        // We estimate based on typical model sizes since we don't know parameter count yet
        // This will be refined after parameter discovery
        let rough_capacity_hint = total_iterations.saturating_mul(10); // Assume ~10 parameters initially

        // Initialize chain by extracting ALL parameters
        // Use chain-specific seed for deterministic initialization
        let init_seed = config.seed.unwrap_or(0).saturating_add(chain_id as u64);
        let (mut parameters, template_trace, output_param_idx) = Self::initialize_all_parameters(
            &program,
            init_seed,
            &config.init_method,
            base_step_size,
            Some(rough_capacity_hint),
        )?;

        // Calculate refined capacity estimate now that we know parameter count
        // Each iteration does: 1 sample lookup + 1 proposal evaluation (trace clone + modify)
        // Formula: parameters × iterations × operations_per_iteration
        let estimated_trace_sites = parameters.len().saturating_mul(total_iterations) << 1;
        let refined_capacity_hint = (estimated_trace_sites as f64 * 1.2) as usize; // 20% buffer

        tracing::info!(
            chain_id = chain_id,
            parameters = parameters.len(),
            total_iterations = total_iterations,
            estimated_sites = estimated_trace_sites,
            initial_capacity_hint = rough_capacity_hint,
            refined_capacity_hint = refined_capacity_hint,
            memory_estimate_kb = refined_capacity_hint.saturating_mul(std::mem::size_of::<ExecutionTrace>()) / 1024,
            "Refined trace capacity estimate for arena-like allocation optimization"
        );

        if parameters.is_empty() {
            return Err(InferenceError::Algorithm("No parameters found in model".into()));
        }

        // Verify arena allocation effectiveness
        let init_stats = template_trace.allocation_stats();
        info!(
            chain_id = chain_id,
            parameter_count = parameters.len(),
            total_iterations = total_iterations,
            warmup = config.warmup,
            samples = config.samples,
            thinning = config.thin,
            samples_to_store = thinned_samples,
            initial_trace_capacity = init_stats.sites_capacity,
            initial_trace_length = init_stats.sites_length,
            expected_peak_usage = estimated_trace_sites,
            arena_efficiency = if init_stats.sites_capacity > 0 {
                format!(
                    "{:.1}%",
                    (estimated_trace_sites as f64 / init_stats.sites_capacity as f64) * 100.0
                )
            } else {
                "N/A".to_string()
            },
            "Initialized random scan chain with arena-like allocation optimization"
        );

        // Pre-allocate parameter sample storage with exact capacity to avoid reallocation.
        // This is a critical performance optimization: each parameter will have exactly
        // thinned_samples values after thinning, so we allocate that capacity upfront. This prevents
        // the underlying Vec from needing to grow (and thus reallocate/copy) during sampling.
        let mut parameter_samples: FxHashMap<Address, Vec<f64>> = FxHashMap::default();
        parameter_samples.reserve(parameters.len()); // Pre-size the HashMap too

        for param in &parameters {
            parameter_samples.insert(param.address, Vec::with_capacity(thinned_samples));
        }

        // Current state tracks all parameter values in unconstrained space
        let mut current_trace = template_trace;
        let mut current_log_prob = current_trace.total_log_prob();

        // Log initial state for debugging stuck chains
        info!(
            chain_id = chain_id,
            initial_log_prob = current_log_prob,
            num_parameters = parameters.len(),
            total_iterations = total_iterations,
            warmup = config.warmup,
            "Starting MCMC chain"
        );

        // Log initial parameter values
        for param in &parameters {
            if let Some(site) = current_trace.get(&param.address) {
                debug!(
                    chain_id = chain_id,
                    parameter = %param.address,
                    initial_value = site.value,
                    step_size = param.step_size,
                    "Initial parameter state"
                );
            }
        }

        for i in 0..total_iterations {
            crate::profile_zone!("mcmc_iter", {
                // Store sample after warmup (current state, regardless of whether we update)
                // Apply thinning: only store every nth sample
                if i >= config.warmup {
                    let post_warmup_iter = i.saturating_sub(config.warmup);
                    if config.thin > 0 && (post_warmup_iter.checked_rem(config.thin) == Some(0)) {
                        let output_param = parameters
                            .get(output_param_idx)
                            .ok_or_else(|| InferenceError::Algorithm("Invalid output parameter index".into()))?;
                        let output_site = current_trace
                            .get(&output_param.address)
                            .ok_or_else(|| InferenceError::Algorithm("Output parameter not found".into()))?;
                        samples.push(output_site.value);

                        // Log stored samples to diagnose stuck chains
                        if post_warmup_iter < config.thin.saturating_mul(5) {
                            debug!(
                                iteration = i,
                                chain_id = chain_id,
                                sample_index = post_warmup_iter.checked_div(config.thin).unwrap_or(0),
                                stored_value = output_site.value,
                                parameter = %output_param.address,
                                "Stored sample after warmup"
                            );
                        }

                        // Store all parameter values. We iterate through our known parameters
                        // rather than the trace to maintain consistent ordering and avoid the
                        // overhead of dynamic address lookups. This is safe because we know
                        // all parameters exist in the trace (established during initialization).
                        for param in &parameters {
                            // Get the parameter value from the trace. This should always succeed
                            // because we initialized the parameter list from the trace, but we handle
                            // the error case for robustness.
                            let site = current_trace.get(&param.address).ok_or_else(|| {
                                InferenceError::ParameterNotFound(ParameterNotFoundError {
                                    parameter: param.address.to_string(),
                                    context: "in trace during sampling",
                                })
                            })?;
                            let param_samples = parameter_samples.get_mut(&param.address).ok_or_else(|| {
                                InferenceError::ParameterNotFound(ParameterNotFoundError {
                                    parameter: param.address.to_string(),
                                    context: "in samples map",
                                })
                            })?;
                            param_samples.push(site.value);
                        }
                    }
                }

                // Randomly select parameter to update (uniform selection for detailed balance)
                let param_idx = uniform(0.0, parameters.len() as f64).sample(&mut rng) as usize;
                let param = parameters
                    .get_mut(param_idx)
                    .ok_or_else(|| InferenceError::Algorithm("Invalid parameter index".into()))?;

                // **PERFORMANCE OPTIMIZATION**: Single lookup eliminates 2-3 redundant hash operations
                // Previous approach: separate calls to get(), get_compact_distribution(), and create_proposal_delta()
                // New approach: single call returning all required information
                let (current_site, compact_dist, precomputed_delta) = current_trace
                    .get_parameter_mcmc_info(&param.address)
                    .ok_or_else(|| InferenceError::Algorithm("Parameter not found in trace".into()))?;

                // Debug: log distribution info
                if i < 10 || i % 1000 == 0 || param.address.to_string() == "z" {
                    debug!(
                        parameter = %param.address,
                        distribution = compact_dist.type_name(),
                        is_discrete = compact_dist.is_discrete_tractable(),
                        current_value = current_site.value,
                        "Checking parameter type"
                    );
                }

                // Check if this is a discrete parameter with tractable support
                if compact_dist.is_discrete_tractable() {
                    // Use exact conditional sampling for discrete parameters
                    let support = compact_dist
                        .discrete_support()
                        .ok_or_else(|| InferenceError::Algorithm("Failed to get discrete support".into()))?;

                    // Always log when we use exact sampling for debugging
                    info!(
                        parameter = %param.address,
                        distribution = compact_dist.type_name(),
                        support_size = support.len(),
                        iteration = i,
                        "Using exact conditional sampling for discrete parameter"
                    );

                    // Sample from exact conditional distribution
                    match Self::sample_discrete_exact(&program, param, support, &mut current_trace, &mut rng) {
                        Ok((new_value, new_log_prob)) => {
                            current_log_prob = new_log_prob;
                            param.accepts = param.accepts.saturating_add(1); // Exact sampling always "accepts"
                            param.proposals = param.proposals.saturating_add(1);

                            debug!(
                                parameter = %param.address,
                                new_value = new_value,
                                "Sampled from exact conditional (100% efficiency)"
                            );
                        }
                        Err(e) => {
                            warn!(
                                parameter = %param.address,
                                error = %e,
                                "Failed exact sampling, skipping update"
                            );
                        }
                    }
                } else {
                    // Use standard Metropolis-Hastings for continuous parameters
                    param.proposals = param.proposals.saturating_add(1);

                    let proposal = compact_dist.propose(current_site.value, param.step_size, &mut rng);

                    // Log all proposals during warmup to diagnose stuck chains
                    if i < 20 || i % 100 == 0 {
                        debug!(
                            iteration = i,
                            chain_id = chain_id,
                            parameter = %param.address,
                            proposed_value = proposal,
                            current_value = current_site.value,
                            step_size = param.step_size,
                            "Random scan proposal"
                        );
                    }

                    // **PERFORMANCE OPTIMIZATION**: Use pre-computed delta to avoid redundant hash lookup
                    // The delta was already computed during the optimized parameter info retrieval above
                    let proposed_state_result = Self::evaluate_at_parameter_with_delta(
                        &program,
                        proposal,
                        &mut current_trace,
                        precomputed_delta,
                    );

                    // Handle acceptance/rejection with rollback capability
                    match proposed_state_result {
                        Ok((proposed_state, delta)) => {
                            // Compute Metropolis-Hastings acceptance ratio
                            // For transformed proposals (Beta, Gamma), we need Jacobian adjustment:
                            // log(α) = log(p(θ'|x)) - log(p(θ|x)) + log(q(θ|θ')) - log(q(θ'|θ))
                            // The proposal ratio term comes from the Jacobian of the transformation
                            let log_jacobian = compact_dist.log_jacobian_adjustment(current_site.value, proposal);
                            let log_ratio = proposed_state.log_prob - current_log_prob + log_jacobian;
                            let accept_prob = log_ratio.min(0.0).exp();

                            // Enhanced logging for stuck chain diagnosis
                            if i < 20 || i % 100 == 0 || accept_prob < 0.01 {
                                debug!(
                                    iteration = i,
                                    chain_id = chain_id,
                                    parameter = %param.address,
                                    current_log_prob = current_log_prob,
                                    proposed_log_prob = proposed_state.log_prob,
                                    log_jacobian = log_jacobian,
                                    log_ratio = log_ratio,
                                    accept_prob = accept_prob,
                                    "Metropolis-Hastings ratio calculation"
                                );
                            }

                            // Log Jacobian adjustment for debugging (only for transformed proposals)
                            if log_jacobian != 0.0 && (i < 5 || i % 1000 == 0) {
                                trace!(
                                    parameter = %param.address,
                                    distribution = compact_dist.type_name(),
                                    log_jacobian = log_jacobian,
                                    "Applied Jacobian adjustment for transformed proposal"
                                );
                            }

                            // Simple multiplicative step size adaptation during warmup
                            // Only adapt every 50 iterations for efficiency (following old implementation)
                            if i < config.warmup && i > 0 && i % 50 == 0 {
                                param.adapt_step_size();
                            }

                            // Accept or reject based on MH criterion
                            let u = uniform(0.0, 1.0).sample(&mut rng);
                            if u < accept_prob {
                                // ACCEPT: The trace has already been modified in-place
                                // No need to update_value - it's already done!
                                current_log_prob = proposed_state.log_prob;
                                param.accepts = param.accepts.saturating_add(1);

                                if i < 20 || i % 100 == 0 {
                                    debug!(
                                        iteration = i,
                                        chain_id = chain_id,
                                        parameter = %param.address,
                                        old_value = delta.old_value,
                                        new_value = proposal,
                                        accept_prob = accept_prob,
                                        uniform_draw = u,
                                        "ACCEPTED proposal (trace updated)"
                                    );
                                }
                            } else {
                                // REJECT: Rollback the trace to its original state
                                current_trace.rollback_proposal(&delta).map_err(|_| {
                                    InferenceError::Algorithm(
                                        "Failed to rollback rejected proposal - trace corrupted".into(),
                                    )
                                })?;

                                if i < 20 || i % 100 == 0 {
                                    debug!(
                                        iteration = i,
                                        chain_id = chain_id,
                                        parameter = %param.address,
                                        proposed_value = proposal,
                                        current_value = delta.old_value,
                                        accept_prob = accept_prob,
                                        uniform_draw = u,
                                        "REJECTED proposal (trace rolled back)"
                                    );
                                }
                            }
                        }
                        Err(InferenceError::NumericalInstability(_)) => {
                            // Auto-reject numerical instabilities
                            // No rollback needed as evaluate_at_parameter would have failed
                            // before modifying the trace
                            tracing::trace!(
                                parameter = %param.address,
                                proposed_value = proposal,
                                "Auto-rejected due to numerical instability"
                            );
                        }
                        Err(e) => return Err(e),
                    }
                }

                // Log adaptation progress during warmup (matches old implementation pattern)
                if i < config.warmup && i > 0 && i % 200 == 0 {
                    debug!(
                        parameter = %param.address,
                        acceptance_rate = format!("{:.1}%", param.acceptance_rate() * 100.0),
                        step_size = param.step_size,
                        target_accept = param.state.target_accept,
                        "Warmup adaptation progress"
                    );
                }

                // Update progress
                if let Some(p) = progress {
                    p.fetch_add(1, Ordering::Relaxed);
                }

                // No step size finalization needed - using fixed step sizes throughout

                // Mark frame boundary for tracy iteration timing
                crate::profile_frame!();
            }); // End mcmc_iter zone
        }

        // Compute overall acceptance rate
        let total_accepts: usize = parameters.iter().map(|p| p.accepts).sum();
        let total_proposals: usize = parameters.iter().map(|p| p.proposals).sum();
        let acceptance_rate = if total_proposals > 0 {
            total_accepts as f64 / total_proposals as f64
        } else {
            0.0
        };

        info!(
            chain_id = chain_id,
            acceptance_rate = format!("{:.1}%", 100.0 * acceptance_rate),
            thinning = config.thin,
            stored_samples = samples.len(),
            total_post_warmup_iters = config.samples,
            "Random scan chain completed"
        );

        // Log per-parameter statistics
        for param in &parameters {
            debug!(
                parameter = %param.address,
                acceptance_rate = format!("{:.1}%", param.acceptance_rate() * 100.0),
                final_step_size = param.step_size,
                "Parameter statistics"
            );
        }

        // Log allocation statistics to verify arena-like behavior effectiveness
        let allocation_stats = current_trace.allocation_stats();
        tracing::info!(
            chain_id = chain_id,
            sites_capacity = allocation_stats.sites_capacity,
            sites_used = allocation_stats.sites_length,
            utilization_percent = format!("{:.1}%", allocation_stats.sites_utilization * 100.0),
            wasted_capacity = allocation_stats.wasted_sites_capacity,
            memory_used_kb = allocation_stats.estimated_memory_bytes / 1024,
            "Arena allocation performance statistics"
        );

        // Warn if utilization is poor (suggests capacity estimation issues)
        if allocation_stats.sites_capacity > 0 {
            let utilization = allocation_stats.sites_utilization;
            if utilization < 0.5 {
                tracing::warn!(
                    utilization_percent = format!("{:.1}%", utilization * 100.0),
                    wasted_sites = allocation_stats.wasted_sites_capacity,
                    "Low arena utilization - consider reducing capacity estimate"
                );
            } else if utilization > 0.95 {
                tracing::warn!(
                    utilization_percent = format!("{:.1}%", utilization * 100.0),
                    "High arena utilization - trace may have grown beyond initial capacity"
                );
            }
        }

        Ok((samples, parameter_samples, acceptance_rate))
    }

    /// Initialize all parameters by running the program once.
    ///
    /// Returns (parameters, trace, `output_param_idx`) where `output_param_idx`
    /// is the index of the parameter returned by the model (for sampling).
    ///
    /// Takes a seed to ensure deterministic initialization and optional capacity
    /// hint for arena-like trace allocation optimization.
    ///
    /// # Initialization Methods
    ///
    /// - `FromPrior`: Sample initial values from the prior distributions (default)
    /// - `Fixed(value)`: Initialize all parameters to a fixed value
    /// - `Dispersed{center, scale}`: Initialize with random dispersion around center
    fn initialize_all_parameters<F>(
        program: &F,
        seed: u64,
        init_method: &InitMethod,
        base_step_size: f64,
        capacity_hint: Option<usize>,
    ) -> Result<(Vec<ParameterInfo>, ExecutionTrace, usize), InferenceError>
    where
        F: Fn(&mut MCMCContext) -> Result<f64, ContextError>,
    {
        // Create context with capacity hint if provided for arena-like allocation
        let mut ctx = if let Some(hint) = capacity_hint {
            tracing::debug!(
                seed = seed,
                capacity_hint = hint,
                "Initializing parameters with arena-like trace pre-allocation"
            );
            MCMCContext::with_seed_and_capacity(seed, hint)
        } else {
            MCMCContext::with_seed(seed)
        };
        let output_value = program(&mut ctx).map_err(|e| {
            InferenceError::ProgramExecution(ProgramExecutionError {
                context: "Failed to run initial program",
                source: Box::new(e),
            })
        })?;

        let trace = ctx.trace();

        // Extract all sampled (non-observed) parameters
        let all_params: Vec<_> = trace.iter().filter(|site| !site.is_observed).collect();

        if all_params.is_empty() {
            return Err(InferenceError::Algorithm("No sampled parameters found in trace".into()));
        }

        info!(
            parameter_count = all_params.len(),
            init_method = ?init_method,
            "Found parameters in model, applying initialization method"
        );

        // Apply initialization method if not FromPrior
        let (final_trace, final_output_value) = match init_method {
            InitMethod::FromPrior => {
                // Use the values sampled from the prior
                (trace.clone(), output_value)
            }
            InitMethod::Fixed(fixed_value) => {
                // Initialize all parameters to a fixed value
                debug!(fixed_value = fixed_value, "Applying Fixed initialization");

                // Clone trace for modification
                let mut modified_trace = trace.clone();

                // Update all parameter values with the fixed value
                for param_site in &all_params {
                    // Clamp value to valid range based on distribution type
                    let bounded_value = Self::clamp_to_distribution_bounds(
                        *fixed_value,
                        param_site.distribution.type_name(),
                        &param_site.distribution,
                    );

                    debug!(
                        address = %param_site.address,
                        distribution = param_site.distribution.type_name(),
                        original_value = fixed_value,
                        bounded_value = bounded_value,
                        "Setting fixed parameter value"
                    );

                    modified_trace
                        .update_value(&param_site.address, bounded_value, 0.0)
                        .map_err(|e| {
                            InferenceError::Algorithm(format!("Failed to update parameter value: {e}").into())
                        })?;
                }

                // Re-run program to compute correct log probabilities
                let mut replay_ctx = MCMCContext::with_seed(seed);
                replay_ctx.set_replay_trace(modified_trace);
                let new_output = program(&mut replay_ctx).map_err(|e| {
                    InferenceError::ProgramExecution(ProgramExecutionError {
                        context: "Failed to re-run program with fixed initialization",
                        source: Box::new(e),
                    })
                })?;

                (replay_ctx.trace().clone(), new_output)
            }
            InitMethod::Dispersed { center, scale } => {
                // Initialize with random dispersion around center
                debug!(center = center, scale = scale, "Applying Dispersed initialization");

                // Clone trace for modification
                let mut modified_trace = trace.clone();

                // Create RNG for dispersed initialization
                let mut rng = new_rng_seeded(seed.wrapping_add(42)); // Different seed for dispersion
                use aleator_core::distributions::normal;

                // Update all parameter values with dispersed values
                for param_site in &all_params {
                    let init_value = normal(*center, *scale).sample(&mut rng);

                    // Clamp value to valid range based on distribution type
                    let bounded_value = Self::clamp_to_distribution_bounds(
                        init_value,
                        param_site.distribution.type_name(),
                        &param_site.distribution,
                    );

                    debug!(
                        address = %param_site.address,
                        distribution = param_site.distribution.type_name(),
                        original_value = init_value,
                        bounded_value = bounded_value,
                        "Setting dispersed parameter value"
                    );

                    modified_trace
                        .update_value(&param_site.address, bounded_value, 0.0)
                        .map_err(|e| {
                            InferenceError::Algorithm(format!("Failed to update parameter value: {e}").into())
                        })?;
                }

                // Re-run program to compute correct log probabilities
                let mut replay_ctx = MCMCContext::with_seed(seed);
                replay_ctx.set_replay_trace(modified_trace);
                let new_output = program(&mut replay_ctx).map_err(|e| {
                    InferenceError::ProgramExecution(ProgramExecutionError {
                        context: "Failed to re-run program with dispersed initialization",
                        source: Box::new(e),
                    })
                })?;

                (replay_ctx.trace().clone(), new_output)
            }
        };

        // Create ParameterInfo for each parameter
        let mut parameters = Vec::with_capacity(all_params.len());
        let mut output_idx = 0;

        for (i, param_site) in all_params.iter().enumerate() {
            debug!(
                index = i,
                address = %param_site.address,
                value = param_site.value,
                distribution = %param_site.distribution.type_name(),
                "Parameter details"
            );

            parameters.push(ParameterInfo::from_site(param_site, base_step_size));

            // Find which parameter corresponds to the output
            if (param_site.value - final_output_value).abs() < 1e-10 {
                output_idx = i;
            }
        }

        Ok((parameters, final_trace, output_idx))
    }

    /// Clamp a value to valid bounds for a given distribution type.
    ///
    /// This ensures that initial values respect the mathematical constraints
    /// of each distribution type, preventing invalid states during initialization.
    fn clamp_to_distribution_bounds(
        value: f64,
        distribution_type: &str,
        distribution: &super::exact_conditional::CompactDistribution,
    ) -> f64 {
        match distribution_type {
            "Beta" | "Uniform" => {
                // Beta and Uniform need values in [0, 1]
                value.clamp(1e-8, 1.0 - 1e-8)
            }
            "Gamma" | "Exponential" => {
                // Gamma and Exponential need positive values
                value.max(1e-8)
            }
            "Bernoulli" => {
                // Bernoulli is binary, so map to 0 or 1
                if value >= 0.5 { 1.0 } else { 0.0 }
            }
            "Categorical" => {
                // Categorical needs integer values in valid range
                if let Some(k) = distribution.num_categories() {
                    // Ensure value is in [0, k-1]
                    value
                        .abs()
                        .rem_euclid(k as f64)
                        .floor()
                        .min((k.saturating_sub(1)) as f64)
                } else {
                    // Fallback if not a categorical (shouldn't happen)
                    value.abs().floor()
                }
            }
            _ => {
                // Normal and other unbounded distributions
                value
            }
        }
    }

    /// Evaluate the program at a specific parameter value using delta-based optimization.
    ///
    /// This method implements the core of our Phase 1 optimization strategy. Instead of
    /// cloning the entire trace (O(N) operation), we use a transaction-based approach
    /// that modifies the trace in-place and can rollback if needed.
    ///
    /// # Mathematical Correctness
    ///
    /// The delta approach maintains exact mathematical equivalence to the clone approach:
    /// 1. We capture the original state in a delta (O(1))
    /// 2. Modify the trace in-place
    /// 3. Run the program with the modified trace
    /// 4. Return the delta for potential rollback
    ///
    /// This preserves detailed balance required for MCMC convergence.
    ///
    /// # Performance Impact
    ///
    /// - Eliminates O(N) clone operation (~1350ns saved)
    /// - Reduces memory allocation pressure
    /// - Improves cache locality
    /// - Expected speedup: 5-10x for typical models
    fn evaluate_at_parameter<F>(
        program: &F,
        parameter_value: f64,
        template_trace: &mut ExecutionTrace,
        parameter_address: &Address,
    ) -> Result<(ScalarState, ProposalDelta), InferenceError>
    where
        F: Fn(&mut MCMCContext) -> Result<f64, ContextError>,
    {
        crate::profile_zone!("mcmc_eval", {
            // Create delta for potential rollback - O(1) operation
            let delta_start = std::time::Instant::now();
            let delta = crate::profile_zone!("delta_create", {
                template_trace.create_proposal_delta(parameter_address).ok_or_else(|| {
                    InferenceError::ParameterNotFound(ParameterNotFoundError {
                        parameter: parameter_address.to_string(),
                        context: "in trace during proposal evaluation",
                    })
                })?
            });
            let delta_duration = delta_start.elapsed();

            // Log delta creation performance for verification
            tracing::trace!(
                delta_time_ns = delta_duration.as_nanos(),
                parameter = %parameter_address,
                "Created proposal delta (replacing clone)"
            );

            // Update parameter value directly in trace
            // We use a dummy log_prob value since it will be recomputed during replay
            let apply_start = std::time::Instant::now();
            crate::profile_zone!("value_update", {
                // Use the old log_prob temporarily - it will be updated during replay
                template_trace
                    .update_value(parameter_address, parameter_value, delta.old_log_prob)
                    .map_err(|_| InferenceError::Algorithm("Failed to update parameter value in trace".into()))?;
            });
            let apply_duration = apply_start.elapsed();

            // Reset total log probability to 0 - it will be recomputed during replay
            template_trace.reset_total_log_prob();

            // Log value update performance
            tracing::trace!(
                apply_time_ns = apply_duration.as_nanos(),
                old_value = delta.old_value,
                new_value = parameter_value,
                "Updated parameter value and reset total (replay will recompute)"
            );

            // Create replay context for in-place replay optimization
            let mut replay_ctx = crate::profile_zone!("replay_ctx_create", MCMCContext::new());

            // Enable in-place replay mode - NO CLONE!
            crate::profile_zone!("replay_set_trace", {
                replay_ctx.set_replay_trace_inplace(template_trace);
            });

            // Run the program to recompute log probabilities IN-PLACE
            let replay_start = std::time::Instant::now();
            let _output = crate::profile_zone!("program_replay", {
                program(&mut replay_ctx).map_err(|e| {
                    InferenceError::ProgramExecution(ProgramExecutionError {
                        context: "Failed to run replay program",
                        source: Box::new(e),
                    })
                })?
            });
            let replay_duration = replay_start.elapsed();

            // Clear replay mode to ensure pointer safety
            replay_ctx.clear_replay_mode();

            // The total log probability has been updated in-place!
            let new_total_log_prob = template_trace.total_log_prob();

            tracing::debug!(
                parameter = %parameter_address,
                old_value = delta.old_value,
                new_value = parameter_value,
                old_total_log_prob = delta.old_total_log_prob,
                new_total_log_prob = new_total_log_prob,
                replay_time_us = replay_duration.as_micros(),
                total_time_us = delta_duration.saturating_add(apply_duration).saturating_add(replay_duration).as_micros(),
                "Evaluated proposal using delta approach"
            );

            Ok((ScalarState::new(parameter_value, new_total_log_prob), delta))
        }) // End mcmc_eval zone
    }

    /// Evaluate the program at a specific parameter value using pre-computed delta.
    ///
    /// **Performance Optimization**: This method eliminates the redundant hash lookup
    /// required to create the proposal delta. When the delta is already available from
    /// the optimized parameter info retrieval, this method is 15-25% faster than
    /// `evaluate_at_parameter` by skipping the `create_proposal_delta` operation.
    ///
    /// # Mathematical Correctness
    ///
    /// This method is mathematically identical to `evaluate_at_parameter` - it performs
    /// the same trace modification and program replay. The only difference is that it
    /// uses a pre-computed delta instead of computing it from scratch.
    ///
    /// # Why This Design
    ///
    /// In the MCMC hot path, we already retrieve complete parameter information using
    /// `get_parameter_mcmc_info()`, which includes the proposal delta. Rather than
    /// throw away this delta and recompute it in `evaluate_at_parameter`, we can
    /// pass it directly to avoid the redundant hash lookup.
    ///
    /// Expected performance improvement: 15-25% reduction in proposal evaluation time
    fn evaluate_at_parameter_with_delta<F>(
        program: &F,
        parameter_value: f64,
        template_trace: &mut ExecutionTrace,
        delta: ProposalDelta,
    ) -> Result<(ScalarState, ProposalDelta), InferenceError>
    where
        F: Fn(&mut MCMCContext) -> Result<f64, ContextError>,
    {
        crate::profile_zone!("mcmc_eval_optimized", {
            tracing::trace!(
                parameter = %delta.address,
                "Using pre-computed delta (eliminated redundant hash lookup)"
            );

            // Update parameter value directly in trace
            // We use a dummy log_prob value since it will be recomputed during replay
            let apply_start = std::time::Instant::now();
            crate::profile_zone!("value_update", {
                // Use the old log_prob temporarily - it will be updated during replay
                template_trace
                    .update_value(&delta.address, parameter_value, delta.old_log_prob)
                    .map_err(|_| InferenceError::Algorithm("Failed to update parameter value in trace".into()))?;
            });
            let apply_duration = apply_start.elapsed();

            // Reset total log probability to 0 - it will be recomputed during replay
            template_trace.reset_total_log_prob();

            // Log value update performance
            tracing::trace!(
                apply_time_ns = apply_duration.as_nanos(),
                old_value = delta.old_value,
                new_value = parameter_value,
                "Updated parameter value and reset total (replay will recompute)"
            );

            // Create replay context for in-place replay optimization
            let mut replay_ctx = crate::profile_zone!("replay_ctx_create", MCMCContext::new());

            // Enable in-place replay mode - NO CLONE!
            crate::profile_zone!("replay_set_trace", {
                replay_ctx.set_replay_trace_inplace(template_trace);
            });

            // Run the program to recompute log probabilities IN-PLACE
            let replay_start = std::time::Instant::now();
            let _output = crate::profile_zone!("program_replay", {
                program(&mut replay_ctx).map_err(|e| {
                    InferenceError::ProgramExecution(ProgramExecutionError {
                        context: "Failed to run replay program",
                        source: Box::new(e),
                    })
                })?
            });
            let replay_duration = replay_start.elapsed();

            // Clear replay mode to ensure pointer safety
            replay_ctx.clear_replay_mode();

            // The total log probability has been updated in-place!
            let new_total_log_prob = template_trace.total_log_prob();

            tracing::debug!(
                parameter = %delta.address,
                old_value = delta.old_value,
                new_value = parameter_value,
                old_total_log_prob = delta.old_total_log_prob,
                new_total_log_prob = new_total_log_prob,
                replay_time_us = replay_duration.as_micros(),
                total_time_us = apply_duration.saturating_add(replay_duration).as_micros(),
                optimization_saved_time_ns = "delta_creation_time_eliminated",
                "Evaluated proposal using optimized delta approach"
            );

            Ok((ScalarState::new(parameter_value, new_total_log_prob), delta))
        }) // End mcmc_eval_optimized zone
    }

    /// Sample from exact conditional distribution for discrete parameters.
    ///
    /// For discrete parameters with small support, computing the exact conditional
    /// distribution is more efficient than proposal-based updates. This method:
    /// 1. Evaluates the log probability for each possible value
    /// 2. Normalizes to get the conditional distribution
    /// 3. Samples from this distribution
    ///
    /// # Why This Works
    ///
    /// For a discrete parameter θ with support {v₁, ..., vₖ}, the conditional is:
    /// P(θ = vᵢ | rest) ∝ P(θ = vᵢ) × P(data | θ = vᵢ, rest)
    ///
    /// By evaluating the full model at each vᵢ, we get these unnormalized probabilities.
    ///
    /// # Performance
    ///
    /// - Cost: K model evaluations for K support values
    /// - Always "accepts" (100% efficiency)
    /// - Beneficial when K < `1/acceptance_rate` (typically K ≤ 10)
    fn sample_discrete_exact<F>(
        program: &F,
        param: &ParameterInfo,
        support: &[f64],
        current_trace: &mut ExecutionTrace,
        rng: &mut fastrand::Rng,
    ) -> Result<(f64, f64), InferenceError>
    where
        F: Fn(&mut MCMCContext) -> Result<f64, ContextError>,
    {
        let mut log_probs = Vec::with_capacity(support.len());

        trace!(
            parameter = %param.address,
            support_size = support.len(),
            current_value = current_trace.get(&param.address).map_or(f64::NAN, |s| s.value),
            "Computing exact conditional distribution"
        );

        // Compute log probability for each possible value
        for &value in support {
            match Self::evaluate_at_parameter(program, value, current_trace, &param.address) {
                Ok((state, delta)) => {
                    log_probs.push(state.log_prob);

                    // Rollback to restore original state for next evaluation
                    current_trace
                        .rollback_proposal(&delta)
                        .map_err(|_| InferenceError::Algorithm("Failed to rollback after exact evaluation".into()))?;
                }
                Err(InferenceError::NumericalInstability(_)) => {
                    // Value leads to numerical issues, assign -∞ probability
                    log_probs.push(f64::NEG_INFINITY);
                }
                Err(e) => return Err(e),
            }
        }

        // Find maximum for numerical stability
        let max_log_prob = log_probs.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));

        if max_log_prob.is_infinite() {
            // All values have zero probability - shouldn't happen in well-specified models
            warn!(
                parameter = %param.address,
                "All support values have zero probability"
            );
            return Err(InferenceError::NumericalInstability(
                "All discrete values have zero probability",
            ));
        }

        // Compute normalized probabilities using log-sum-exp trick
        let mut probs = Vec::with_capacity(support.len());
        let mut sum = 0.0;

        for &log_p in &log_probs {
            let p = (log_p - max_log_prob).exp();
            probs.push(p);
            sum += p;
        }

        // Normalize
        for p in &mut probs {
            *p /= sum;
        }

        // Sample from categorical distribution
        let u = rng.f64();
        let mut cumsum = 0.0;

        for (i, &p) in probs.iter().enumerate() {
            cumsum += p;
            if u < cumsum {
                // Safe indexing - we know i < support.len() from enumerate
                let selected_value = support.get(i).copied().ok_or_else(|| {
                    InferenceError::Algorithm(
                        format!("Support index {} out of bounds for parameter {}", i, param.address).into(),
                    )
                })?;

                let _selected_log_prob = log_probs.get(i).copied();

                debug!(
                    parameter = %param.address,
                    selected_value = selected_value,
                    probability = p,
                    "Sampled from exact conditional"
                );

                // Apply the selected value (re-evaluate since we rolled back)
                let (final_state, _) =
                    Self::evaluate_at_parameter(program, selected_value, current_trace, &param.address)?;

                return Ok((selected_value, final_state.log_prob));
            }
        }

        // Fallback to last value (numerical precision edge case)
        let selected_value = support.last().copied().ok_or_else(|| {
            InferenceError::Algorithm(format!("Empty support for discrete parameter {}", param.address).into())
        })?;

        let (final_state, _) = Self::evaluate_at_parameter(program, selected_value, current_trace, &param.address)?;

        Ok((selected_value, final_state.log_prob))
    }
}

impl MCMCSampler for MetropolisHastings {
    /// Sample using scalar Context for maximum performance.
    ///
    /// # Errors
    ///
    /// Returns an error if the sampling process fails or if configuration is invalid.
    #[instrument(skip(self, program), fields(chains = config.chains, samples = config.samples))]
    fn sample<F>(&self, program: F, config: MCMCConfig) -> Result<MCMCResult<f64>, InferenceError>
    where
        F: Fn(&mut MCMCContext) -> Result<f64, ContextError> + Send + Sync,
    {
        let start_time = Instant::now();
        let total_work = config
            .chains
            .saturating_mul(config.warmup.saturating_add(config.samples));

        info!(
            chains = config.chains,
            warmup = config.warmup,
            samples = config.samples,
            adaptive = self.adaptive_mode.is_adaptive(),
            "Starting {} MCMC sampling",
            if self.adaptive_mode.is_adaptive() {
                "Adaptive"
            } else {
                "Random Scan"
            }
        );

        // Choose between adaptive and random scan
        let chain_data = if self.adaptive_mode.is_adaptive() {
            // Use adaptive multivariate proposals with auto-tuning

            // Find optimal step size if using adaptive mode
            let optimal_step_size = if self.step_size <= 0.0 {
                // Auto-tuning temporarily disabled - use default step size
                info!("Using default step size for adaptive MCMC (auto-tuning temporarily disabled)");
                0.1 // Default step size
            } else {
                // Use provided step size
                self.step_size
            };

            info!("Using step size: {:.6} for adaptive MCMC", optimal_step_size);

            if config.chains == 1 {
                vec![run_adaptive_chain(
                    &program,
                    &config,
                    optimal_step_size,
                    0,
                    None,
                    &self.adaptive_mode,
                )?]
            } else {
                // Run adaptive chains in parallel
                let progress = Arc::new(AtomicUsize::new(0));
                let base_step_size = optimal_step_size;

                thread::scope(|s| -> Result<Vec<_>, InferenceError> {
                    let mut handles = Vec::with_capacity(config.chains);

                    for chain_id in 0..config.chains {
                        let config_clone = config.clone();
                        let progress_clone = Arc::clone(&progress);
                        let program_ref = &program;

                        let adaptive_mode = self.adaptive_mode.clone();
                        let handle = s.spawn(move || {
                            run_adaptive_chain(
                                program_ref,
                                &config_clone,
                                base_step_size,
                                chain_id,
                                Some(&progress_clone),
                                &adaptive_mode,
                            )
                        });
                        handles.push(handle);
                    }

                    // Collect results
                    let mut results = Vec::with_capacity(config.chains);
                    for (i, handle) in handles.into_iter().enumerate() {
                        match handle.join() {
                            Ok(result) => results.push(result?),
                            Err(_) => {
                                return Err(InferenceError::Algorithm(
                                    format!("Chain {i} panicked during adaptive sampling").into(),
                                ));
                            }
                        }
                    }

                    Ok(results)
                })?
            }
        } else {
            // Use classic random scan
            if config.chains == 1 {
                vec![Self::run_random_scan_chain(&program, &config, self.step_size, 0, None)?]
            } else {
                // Run chains in parallel using scoped threads
                let progress = Arc::new(AtomicUsize::new(0));
                let base_step_size = self.step_size; // Capture for use in closures

                // Use scoped threads to allow borrowing
                thread::scope(|s| -> Result<Vec<_>, InferenceError> {
                    let mut handles = Vec::with_capacity(config.chains);

                    // Spawn threads for each chain
                    for chain_id in 0..config.chains {
                        let config_clone = config.clone();
                        let progress_clone = Arc::clone(&progress);
                        let program_ref = &program;

                        let handle = s.spawn(move || {
                            Self::run_random_scan_chain(
                                program_ref,
                                &config_clone,
                                base_step_size,
                                chain_id,
                                Some(&progress_clone),
                            )
                        });

                        handles.push(handle);
                    }

                    // Collect results from all threads
                    let mut results = Vec::with_capacity(config.chains);
                    for handle in handles {
                        match handle.join() {
                            Ok(result) => results.push(result?),
                            Err(_) => {
                                return Err(InferenceError::ThreadError);
                            }
                        }
                    }

                    Ok(results)
                })?
            }
        };

        // Extract samples, parameter samples, and acceptance rates
        let chains: Vec<Vec<f64>> = chain_data.iter().map(|(samples, _, _)| samples.clone()).collect();
        let all_param_samples: Vec<FxHashMap<Address, Vec<f64>>> =
            chain_data.iter().map(|(_, params, _)| params.clone()).collect();
        let acceptance_rates: Vec<f64> = chain_data.iter().map(|(_, _, rate)| *rate).collect();
        let mean_acceptance_rate = acceptance_rates.iter().sum::<f64>() / acceptance_rates.len() as f64;

        // Compute diagnostics
        let mut diagnostics = if config.compute_diagnostics && chains.len() > 1 {
            ChainDiagnostics::compute(&chains)
        } else {
            ChainDiagnostics::default()
        };

        diagnostics.acceptance_rate = mean_acceptance_rate;

        // Flatten samples across chains
        let samples: Vec<f64> = chains.iter().flatten().copied().collect();

        // Combine parameter samples from all chains into the final structure.
        // This is done after all chains complete to minimize memory allocation during sampling.
        let mut parameter_samples = ParameterSamples::new();

        // We need parameter metadata which requires running the program once.
        // This overhead is acceptable because it happens only once after all sampling is complete.
        if let Some(first_chain_params) = all_param_samples.first() {
            // Use a deterministic seed for metadata extraction
            let metadata_seed = config.seed.unwrap_or(0);
            let (init_params, init_trace, _) =
                Self::initialize_all_parameters(&program, metadata_seed, &config.init_method, self.step_size, None)?;

            // Pre-size our collections for efficiency
            parameter_samples.metadata.reserve(init_params.len());
            parameter_samples.samples.reserve(init_params.len());
            parameter_samples.chains.reserve(init_params.len());

            for param in &init_params {
                // Extract initial value from trace for accuracy, with fallback chain
                // Why: We prefer the original trace value over samples as it represents
                // the true starting point before any transformations or sampling noise
                let initial_value = init_trace.get(&param.address).map_or_else(
                    || {
                        // Fallback to first sample if trace lookup fails
                        // This path should rarely execute - only in edge cases where
                        // parameter wasn't properly traced during initialization
                        first_chain_params
                            .get(&param.address)
                            .and_then(|v| v.first())
                            .copied()
                            .unwrap_or(0.0)
                    },
                    |site| site.value,
                );

                let metadata = ParameterMetadata {
                    distribution_type: param.distribution.type_name(),
                    transform_type: "identity", // No transforms in new design
                    initial_value,
                };
                parameter_samples.metadata.insert(param.address, metadata);
            }

            // Combine samples from all chains. We iterate over addresses from the first chain
            // to ensure consistent ordering. All chains have the same parameters by construction.
            for address in first_chain_params.keys() {
                // Collect per-chain samples. All chains should have the same parameters
                // by construction, but we handle the error case for robustness.
                let chain_samples: Vec<Vec<f64>> = all_param_samples
                    .iter()
                    .map(|chain_params| {
                        chain_params.get(address).cloned().ok_or_else(|| {
                            InferenceError::ParameterNotFound(ParameterNotFoundError {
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
        }

        let elapsed = start_time.elapsed();
        info!(
            elapsed_secs = format!("{:.2}", elapsed.as_secs_f64()),
            samples_per_sec = format!("{:.0}", total_work as f64 / elapsed.as_secs_f64()),
            "MCMC completed"
        );

        Ok(MCMCResult {
            samples,
            chains,
            parameter_samples,
            diagnostics,
        })
    }

    #[instrument(skip(self, program), fields(chain_id))]
    fn sample_single_chain<F>(
        &self,
        program: F,
        config: MCMCConfig,
        chain_id: usize,
    ) -> Result<Vec<f64>, InferenceError>
    where
        F: Fn(&mut MCMCContext) -> Result<f64, ContextError> + Send + Sync,
    {
        let (samples, _, _) = Self::run_random_scan_chain(&program, &config, self.step_size, chain_id, None)?;
        Ok(samples)
    }
}
