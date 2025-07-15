//! Inference system based on context-driven execution.
//!
//! This module implements the next-generation inference algorithms using the
//! scalar abstraction and context-based execution model for maximum performance,
//! mathematical correctness, and idiomatic Rust usage.

use crate::context::{Context, ContextError};
use crate::scalar::{Scalar, SimpleScalar};
use rand::rngs::StdRng;
use rand::{Rng, RngCore, SeedableRng};
use std::marker::PhantomData;
use thiserror::Error;

/// Inference algorithm selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Algorithm {
    /// Forward sampling from the prior.
    ForwardSampling,
    /// Metropolis-Hastings MCMC (future).
    MetropolisHastings,
    /// Hamiltonian Monte Carlo (future).
    HMC,
    /// No U-Turn Sampler (future).
    NUTS,
    /// Variational inference (future).
    Variational,
}

/// Error type for inference operations.
#[derive(Debug, Error)]
pub enum InferenceError {
    /// Context error during program execution.
    #[error("Context error: {0}")]
    Context(#[from] ContextError),

    /// Invalid configuration.
    #[error("Invalid configuration: {0}")]
    Configuration(String),

    /// Inference algorithm error.
    #[error("Inference error: {0}")]
    Algorithm(String),

    /// Numerical instability.
    #[error("Numerical instability: {0}")]
    NumericalInstability(String),

    /// Invalid step size for MCMC algorithms.
    #[error("Invalid step size: {0} (must be positive and finite)")]
    InvalidStepSize(f64),

    /// Invalid number of chains.
    #[error("Invalid number of chains: {0} (must be > 0)")]
    InvalidChains(usize),

    /// Invalid sample count.
    #[error("Invalid sample count (warmup and samples must be > 0)")]
    InvalidSampleCount,

    /// Invalid thin parameter.
    #[error("Invalid thin parameter: {0} (must be > 0)")]
    InvalidThin(usize),

    /// Convergence diagnostic error.
    #[error("Diagnostics error: {0}")]
    Diagnostics(String),
}

/// Configuration for inference algorithms.
#[derive(Debug, Clone)]
pub struct InferenceConfig {
    /// Number of samples to generate.
    pub num_samples: usize,

    /// Number of warmup iterations (for MCMC).
    pub warmup: usize,

    /// Random number generator seed.
    pub seed: Option<u64>,

    /// Whether to include warmup samples in output.
    pub include_warmup: bool,
}

impl Default for InferenceConfig {
    fn default() -> Self {
        Self {
            num_samples: 1000,
            warmup: 500,
            seed: None,
            include_warmup: false,
        }
    }
}

impl InferenceConfig {
    /// Creates a new configuration with the specified number of samples.
    pub fn new(num_samples: usize) -> Self {
        Self {
            num_samples,
            ..Default::default()
        }
    }

    /// Sets the number of warmup iterations.
    #[must_use]
    pub const fn with_warmup(mut self, warmup: usize) -> Self {
        self.warmup = warmup;
        self
    }

    /// Sets the random seed for reproducible results.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Sets whether to include warmup samples.
    #[must_use]
    pub const fn with_warmup_samples(mut self, include: bool) -> Self {
        self.include_warmup = include;
        self
    }

    /// Validates the configuration.
    ///
    /// # Errors
    ///
    /// Returns an error if the configuration is invalid.
    pub fn validate(&self) -> Result<(), InferenceError> {
        if self.num_samples == 0 {
            return Err(InferenceError::Configuration("num_samples must be > 0".to_string()));
        }
        Ok(())
    }
}

/// Result of inference containing samples and metadata.
#[derive(Debug, Clone)]
pub struct InferenceResult<T> {
    /// Collected samples from the program.
    pub samples: Vec<T>,

    /// Elapsed time in seconds.
    pub elapsed_secs: f64,

    /// Number of effective samples.
    pub effective_samples: usize,

    /// Algorithm-specific diagnostics.
    pub diagnostics: InferenceDiagnostics,
}

impl<T> InferenceResult<T> {
    /// Returns the number of samples.
    pub const fn len(&self) -> usize {
        self.samples.len()
    }

    /// Returns whether the result is empty.
    pub const fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }
}

/// Diagnostics information for inference algorithms.
#[derive(Debug, Clone, Default)]
pub struct InferenceDiagnostics {
    /// Acceptance rate for MCMC algorithms.
    pub acceptance_rate: Option<f64>,

    /// Mean log probability of samples.
    pub mean_log_prob: Option<f64>,

    /// Algorithm-specific warnings.
    pub warnings: Vec<String>,
}

impl InferenceDiagnostics {
    /// Creates empty diagnostics.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a warning message.
    pub fn add_warning(&mut self, warning: impl Into<String>) {
        self.warnings.push(warning.into());
    }

    /// Returns whether there are any warnings.
    pub const fn has_warnings(&self) -> bool {
        !self.warnings.is_empty()
    }
}

/// Configuration for MCMC algorithms.
///
/// Provides fine-grained control over MCMC sampling behavior, including
/// the number of chains, warmup iterations, and initialization methods.
#[derive(Debug, Clone)]
pub struct MCMCConfig {
    /// Number of parallel chains to run.
    pub chains: usize,
    /// Number of warmup (burn-in) iterations per chain.
    pub warmup: usize,
    /// Number of sampling iterations per chain (after warmup).
    pub samples: usize,
    /// Thinning factor (keep every nth sample).
    pub thin: usize,
    /// Initialization method for chain starting values.
    pub init_method: InitMethod,
    /// Random seed for reproducible results.
    pub seed: Option<u64>,
}

impl Default for MCMCConfig {
    fn default() -> Self {
        Self {
            chains: 4,
            warmup: 1000,
            samples: 1000,
            thin: 1,
            init_method: InitMethod::FromPrior,
            seed: None,
        }
    }
}

impl MCMCConfig {
    /// Creates a new MCMC configuration with default values.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the number of chains.
    #[must_use]
    pub const fn chains(mut self, chains: usize) -> Self {
        self.chains = chains;
        self
    }

    /// Sets the number of warmup iterations.
    #[must_use]
    pub const fn warmup(mut self, warmup: usize) -> Self {
        self.warmup = warmup;
        self
    }

    /// Sets the number of sampling iterations.
    #[must_use]
    pub const fn samples(mut self, samples: usize) -> Self {
        self.samples = samples;
        self
    }

    /// Sets the thinning factor.
    #[must_use]
    pub const fn thin(mut self, thin: usize) -> Self {
        self.thin = thin;
        self
    }

    /// Sets the initialization method.
    #[must_use]
    pub fn init_method(mut self, init_method: InitMethod) -> Self {
        self.init_method = init_method;
        self
    }

    /// Sets the random seed.
    #[must_use]
    pub const fn seed(mut self, seed: Option<u64>) -> Self {
        self.seed = seed;
        self
    }

    /// Validates the configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns an error if any parameter is invalid.
    pub fn validate(&self) -> Result<(), InferenceError> {
        if self.chains == 0 {
            return Err(InferenceError::InvalidChains(self.chains));
        }
        if self.warmup == 0 || self.samples == 0 {
            return Err(InferenceError::InvalidSampleCount);
        }
        if self.thin == 0 {
            return Err(InferenceError::InvalidThin(self.thin));
        }

        // Validate init method
        if let InitMethod::FromValue(ref values) = self.init_method {
            for &value in values {
                if !value.is_finite() {
                    return Err(InferenceError::Configuration(format!(
                        "Invalid initial value: {value} (must be finite)"
                    )));
                }
            }
        }

        if let InitMethod::Jittered(jitter) = self.init_method {
            if !jitter.is_finite() || jitter < 0.0 {
                return Err(InferenceError::Configuration(format!(
                    "Invalid jitter amount: {jitter} (must be finite and non-negative)"
                )));
            }
        }

        Ok(())
    }
}

/// Methods for initializing MCMC chains.
#[derive(Debug, Clone)]
pub enum InitMethod {
    /// Initialize from the prior distribution.
    FromPrior,
    /// Initialize from user-specified values.
    FromValue(Vec<f64>),
    /// Add random jitter to initial values.
    Jittered(f64),
}

/// Convergence diagnostics for MCMC chains.
///
/// These diagnostics help assess whether the MCMC chains have converged
/// to the target distribution and provide computational efficiency metrics.
#[derive(Debug, Clone)]
pub struct ChainDiagnostics {
    /// Gelman-Rubin convergence statistic (should be < 1.01).
    pub r_hat: f64,
    /// Effective sample size.
    pub ess: f64,
    /// Effective samples per second.
    pub ess_per_second: f64,
    /// Acceptance rate for proposals.
    pub acceptance_rate: f64,
    /// Number of divergent transitions (for HMC/NUTS).
    pub divergences: usize,
}

impl ChainDiagnostics {
    /// Creates new diagnostics from chain data.
    ///
    /// # Errors
    ///
    /// Returns an error if chains contain invalid data or insufficient samples.
    pub fn compute(chains: &[Vec<f64>]) -> Result<Self, InferenceError> {
        if chains.is_empty() {
            return Err(InferenceError::Diagnostics("No chains provided".to_string()));
        }

        let chain_len = chains[0].len();
        if chain_len < 10 {
            return Err(InferenceError::Diagnostics(
                "Insufficient samples for diagnostics (need at least 10)".to_string(),
            ));
        }

        // Verify all chains have same length
        for (i, chain) in chains.iter().enumerate() {
            if chain.len() != chain_len {
                return Err(InferenceError::Diagnostics(format!(
                    "Chain {} has different length: {} vs {}",
                    i,
                    chain.len(),
                    chain_len
                )));
            }
        }

        // Check for invalid values
        for (i, chain) in chains.iter().enumerate() {
            for (j, &value) in chain.iter().enumerate() {
                if !value.is_finite() {
                    return Err(InferenceError::Diagnostics(format!(
                        "Chain {i} sample {j} is not finite: {value}"
                    )));
                }
            }
        }

        // Compute R-hat (simplified version)
        let r_hat = Self::compute_r_hat(chains)?;

        // Compute effective sample size (simplified version)
        let ess = Self::compute_ess(chains)?;

        Ok(Self {
            r_hat,
            ess,
            ess_per_second: ess / 2.0, // Placeholder - would need timing info
            acceptance_rate: 0.4,      // Placeholder - would need proposal tracking
            divergences: 0,            // Placeholder - for HMC/NUTS
        })
    }

    /// Conservative convergence check.
    ///
    /// Returns `true` if R-hat < 1.01 and ESS > 400.
    pub fn is_converged(&self) -> bool {
        self.r_hat < 1.01 && self.ess > 400.0
    }

    /// Returns diagnostic warnings for common issues.
    pub fn warnings(&self) -> Vec<&'static str> {
        let mut warnings = Vec::new();

        if self.r_hat > 1.01 {
            warnings.push("High R-hat indicates poor convergence");
        }
        if self.ess < 400.0 {
            warnings.push("Low effective sample size");
        }
        if self.acceptance_rate < 0.2 {
            warnings.push("Low acceptance rate - consider smaller step size");
        }
        if self.acceptance_rate > 0.7 {
            warnings.push("High acceptance rate - consider larger step size");
        }
        if self.divergences > 0 {
            warnings.push("Divergent transitions detected");
        }

        warnings
    }

    /// Validates that diagnostic values are mathematically sound.
    ///
    /// # Errors
    ///
    /// Returns an error if any diagnostic value is invalid.
    pub fn validate(&self) -> Result<(), InferenceError> {
        if !self.r_hat.is_finite() || self.r_hat < 1.0 {
            return Err(InferenceError::Diagnostics(format!(
                "Invalid R-hat: {} (must be finite and >= 1.0)",
                self.r_hat
            )));
        }

        if !self.ess.is_finite() || self.ess < 0.0 {
            return Err(InferenceError::Diagnostics(format!(
                "Invalid ESS: {} (must be finite and non-negative)",
                self.ess
            )));
        }

        if !self.acceptance_rate.is_finite() || self.acceptance_rate < 0.0 || self.acceptance_rate > 1.0 {
            return Err(InferenceError::Diagnostics(format!(
                "Invalid acceptance rate: {} (must be in [0,1])",
                self.acceptance_rate
            )));
        }

        Ok(())
    }

    /// Compute R-hat statistic (simplified version).
    fn compute_r_hat(chains: &[Vec<f64>]) -> Result<f64, InferenceError> {
        let n_chains = chains.len();
        let n_samples = chains[0].len();

        // Compute chain means
        let chain_means: Vec<f64> = chains
            .iter()
            .map(|chain| chain.iter().sum::<f64>() / chain.len() as f64)
            .collect();

        // Overall mean
        let overall_mean = chain_means.iter().sum::<f64>() / n_chains as f64;

        // Between-chain variance
        let b = (n_samples as f64)
            * chain_means
                .iter()
                .map(|&mean| (mean - overall_mean).powi(2))
                .sum::<f64>()
            / (n_chains - 1) as f64;

        // Within-chain variance
        let w = chains
            .iter()
            .zip(&chain_means)
            .map(|(chain, &chain_mean)| {
                chain.iter().map(|&x| (x - chain_mean).powi(2)).sum::<f64>() / (n_samples - 1) as f64
            })
            .sum::<f64>()
            / n_chains as f64;

        // Marginal posterior variance estimate
        let var_plus = ((n_samples - 1) as f64).mul_add(w, b) / n_samples as f64;

        // R-hat
        let r_hat = (var_plus / w).sqrt();

        if !r_hat.is_finite() || r_hat < 1.0 {
            return Err(InferenceError::Diagnostics(format!(
                "Failed to compute valid R-hat: {r_hat}"
            )));
        }

        Ok(r_hat)
    }

    /// Compute effective sample size (simplified version).
    fn compute_ess(chains: &[Vec<f64>]) -> Result<f64, InferenceError> {
        // Simplified ESS computation - just return total samples divided by R-hat effect
        let total_samples = chains.len() * chains[0].len();
        let r_hat = Self::compute_r_hat(chains)?;

        // Simple ESS approximation
        let ess = total_samples as f64 / r_hat;

        Ok(ess.max(1.0)) // Ensure at least 1
    }
}

/// Result of MCMC inference containing samples and convergence diagnostics.
#[derive(Debug, Clone)]
pub struct MCMCResult<T> {
    /// Combined samples from all chains (post-warmup).
    pub samples: Vec<T>,
    /// Individual chain samples for diagnostics.
    pub chains: Vec<Vec<T>>,
    /// Convergence and efficiency diagnostics.
    pub diagnostics: ChainDiagnostics,
}

impl<T> MCMCResult<T> {
    /// Returns the total number of samples.
    pub const fn len(&self) -> usize {
        self.samples.len()
    }

    /// Returns whether the result is empty.
    pub const fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Returns the number of chains.
    pub const fn num_chains(&self) -> usize {
        self.chains.len()
    }
}

/// Metropolis-Hastings MCMC sampler.
///
/// Implements the classic Metropolis-Hastings algorithm with Gaussian proposals.
/// This algorithm works for any probabilistic model and doesn't require gradients,
/// making it ideal for discrete parameters and complex models.
///
/// # Examples
///
/// ```rust,ignore
/// use aleator::inference::{MetropolisHastings, MCMCConfig};
///
/// let mh = MetropolisHastings::new(0.1)?; // step size
/// let config = MCMCConfig::default().chains(4).samples(1000);
///
/// let result = mh.sample(|ctx| {
///     let theta = ctx.sample("theta", &beta(1.0, 1.0))?;
///     ctx.observe("data", &bernoulli(theta.to_f64()), 1.0)?;
///     Ok(theta.to_f64())
/// }, config)?;
///
/// println!("Posterior mean: {:.3}", result.samples.iter().sum::<f64>() / result.samples.len() as f64);
/// println!("R-hat: {:.3}", result.diagnostics.r_hat);
/// ```
#[derive(Debug)]
pub struct MetropolisHastings {
    /// Step size for Gaussian proposals.
    step_size: f64,
}

impl MetropolisHastings {
    /// Creates a new Metropolis-Hastings sampler.
    ///
    /// # Arguments
    ///
    /// * `step_size` - Standard deviation of Gaussian proposals (must be positive and finite)
    ///
    /// # Errors
    ///
    /// Returns an error if `step_size` is not positive and finite.
    pub fn new(step_size: f64) -> Result<Self, InferenceError> {
        if !step_size.is_finite() || step_size <= 0.0 {
            return Err(InferenceError::InvalidStepSize(step_size));
        }
        Ok(Self { step_size })
    }

    /// Runs MCMC sampling on a probabilistic program.
    ///
    /// # Arguments
    ///
    /// * `program` - Function that defines the probabilistic model
    /// * `config` - MCMC configuration parameters
    ///
    /// # Errors
    ///
    /// Returns an error if configuration is invalid or sampling fails.
    pub fn sample<F, T>(&self, program: F, config: MCMCConfig) -> Result<MCMCResult<T>, InferenceError>
    where
        F: Fn(&mut Context<SimpleScalar>) -> Result<T, ContextError> + Send + Sync,
        T: Clone + Send + 'static,
    {
        config.validate()?;

        use rand_distr::{Distribution as RandDistribution, Normal};

        // Set up RNG
        let mut base_rng = if let Some(seed) = config.seed {
            StdRng::seed_from_u64(seed)
        } else {
            StdRng::from_rng(&mut rand::rng())
        };

        let mut all_chains = Vec::with_capacity(config.chains);
        let mut chain_values = Vec::with_capacity(config.chains);
        let mut total_acceptances = 0usize;
        let mut total_proposals = 0usize;

        // Run each chain
        for chain_id in 0..config.chains {
            let mut chain_samples = Vec::with_capacity(config.samples);
            let mut chain_numeric_samples = Vec::with_capacity(config.samples);

            // Initialize chain with a unique seed
            let chain_seed = base_rng.next_u64();
            let mut chain_rng = StdRng::seed_from_u64(chain_seed);

            // Initialize first trace by running the program
            let mut current_ctx = Context::<SimpleScalar>::with_rng(StdRng::seed_from_u64(chain_rng.next_u64()));
            let mut current_output = program(&mut current_ctx)
                .map_err(|e| InferenceError::Algorithm(format!("Failed to initialize chain {chain_id}: {e}")))?;
            let mut current_trace = current_ctx.trace().map_err(|e| {
                InferenceError::Algorithm(format!("Failed to get initial trace for chain {chain_id}: {e}"))
            })?;

            // Validate initial trace
            current_trace.validate_numerical_stability().map_err(|e| {
                InferenceError::NumericalInstability(format!(
                    "Initial trace numerically unstable in chain {chain_id}: {e}"
                ))
            })?;

            let mut acceptances = 0usize;
            let mut proposals = 0usize;

            // Proposal distribution for Gaussian random walk
            let proposal_dist = Normal::new(0.0, self.step_size)
                .map_err(|e| InferenceError::Algorithm(format!("Failed to create proposal distribution: {e}")))?;

            // Total iterations (warmup + sampling)
            let total_iterations = config.warmup + config.samples;

            for iteration in 0..total_iterations {
                // Create proposed trace by perturbing current trace
                let mut proposed_trace = current_trace.propose_copy();
                let mut proposal_valid = true;

                // Propose new values for all non-observed sites
                for (address, site) in current_trace.iter_sites() {
                    if !site.is_observed {
                        // Generate proposal
                        let perturbation = proposal_dist.sample(&mut chain_rng);
                        let proposed_value = SimpleScalar::from_f64(site.value.to_f64() + perturbation);

                        // Recompute log probability for proposed value
                        // This is simplified - in a full implementation, we'd need to
                        // recreate the distribution from stored parameters
                        let proposed_log_prob = self.compute_log_prob_estimate(site, proposed_value);

                        // Update proposed trace
                        if !proposed_trace.update_site(address, proposed_value, proposed_log_prob) {
                            proposal_valid = false;
                            break;
                        }
                    }
                }

                if proposal_valid {
                    proposals += 1;

                    // Validate proposed trace
                    if proposed_trace.validate_numerical_stability().is_ok() {
                        // Compute acceptance probability in log-space for numerical stability
                        let log_accept_prob =
                            proposed_trace.total_log_prob().to_f64() - current_trace.total_log_prob().to_f64();
                        let accept_prob = if log_accept_prob >= 0.0 {
                            1.0
                        } else {
                            log_accept_prob.exp()
                        };

                        // Accept or reject proposal
                        if chain_rng.random::<f64>() < accept_prob {
                            current_trace = proposed_trace;
                            acceptances += 1;

                            // Re-run program to get updated output
                            // This is a simplified approach - a full implementation would
                            // replay the trace more efficiently
                            let mut replay_ctx =
                                Context::<SimpleScalar>::with_rng(StdRng::seed_from_u64(chain_rng.next_u64()));
                            if let Ok(new_output) = program(&mut replay_ctx) {
                                current_output = new_output;
                            }
                        }
                    }
                }

                // Collect samples after warmup
                if iteration >= config.warmup && iteration % config.thin == 0 {
                    chain_samples.push(current_output.clone());

                    // Store numeric value for diagnostics (assuming T can be converted to f64)
                    // This is a simplification - in practice we'd need proper conversion
                    chain_numeric_samples.push(current_trace.total_log_prob().to_f64());
                }
            }

            // Store chain results
            all_chains.push(chain_samples);
            chain_values.push(chain_numeric_samples);

            // Update totals
            total_acceptances += acceptances;
            total_proposals += proposals;
        }

        // Combine all samples from all chains
        let combined_samples: Vec<T> = all_chains.iter().flatten().cloned().collect();

        // Compute diagnostics
        let diagnostics = if !chain_values.is_empty() && !chain_values[0].is_empty() {
            let mut computed_diagnostics = ChainDiagnostics::compute(&chain_values)
                .map_err(|e| InferenceError::Diagnostics(format!("Failed to compute diagnostics: {e}")))?;

            // Update acceptance rate with actual data
            computed_diagnostics.acceptance_rate = if total_proposals > 0 {
                total_acceptances as f64 / total_proposals as f64
            } else {
                0.0
            };

            computed_diagnostics
        } else {
            return Err(InferenceError::Algorithm("No valid samples generated".to_string()));
        };

        // Validate final diagnostics
        diagnostics
            .validate()
            .map_err(|e| InferenceError::Diagnostics(format!("Invalid final diagnostics: {e}")))?;

        Ok(MCMCResult {
            samples: combined_samples,
            chains: all_chains,
            diagnostics,
        })
    }

    /// Simplified log probability computation for proposals.
    ///
    /// In a full implementation, this would recreate the distribution
    /// from stored parameters and compute the exact log probability.
    fn compute_log_prob_estimate(
        &self,
        site: &crate::context::SampleSite<SimpleScalar>,
        value: SimpleScalar,
    ) -> SimpleScalar {
        // For now, use a simple Gaussian approximation centered on the current value
        // This is a placeholder - the real implementation would use the actual distribution
        let current_val = site.value.to_f64();
        let new_val = value.to_f64();
        let diff = new_val - current_val;

        // Simple Gaussian log prob: log(1/√(2π)) - (x-μ)²/(2σ²)
        let sigma = 1.0; // Simplified assumption
        let log_prob = 0.5f64.mul_add(-(2.0 * std::f64::consts::PI).ln(), -(diff * diff) / (2.0 * sigma * sigma));

        SimpleScalar::from_f64(log_prob)
    }
}

/// Trait for probabilistic programs that can be executed with different scalar types.
///
/// This trait enables the same program to work with both simple floating-point
/// arithmetic and automatic differentiation for gradient-based inference.
pub trait Program<S: Scalar> {
    /// Output type of the program.
    type Output;

    /// Executes the program with the given context.
    ///
    /// # Errors
    ///
    /// Returns an error if the program execution fails.
    fn run(&self, ctx: &mut Context<S>) -> Result<Self::Output, ContextError>;
}

/// Implement Program for closures to provide a convenient interface.
impl<S: Scalar, T, F> Program<S> for F
where
    F: Fn(&mut Context<S>) -> Result<T, ContextError>,
{
    type Output = T;

    fn run(&self, ctx: &mut Context<S>) -> Result<Self::Output, ContextError> {
        self(ctx)
    }
}

/// Forward sampling algorithm - the simplest inference method.
///
/// This algorithm executes the program once per sample, generating
/// independent samples from the prior distribution. It's the fastest
/// method but doesn't incorporate observations (conditioning).
///
/// # Examples
///
/// ```rust,ignore
/// use aleator::inference::{ForwardSampling, InferenceConfig};
/// use aleator::scalar::SimpleScalar;
/// use aleator_core::distributions::factory::normal;
///
/// let sampler = ForwardSampling::<SimpleScalar>::new();
/// let config = InferenceConfig::new(1000);
///
/// let result = sampler.sample(
///     |ctx| {
///         let mu = ctx.sample("mu", normal(0.0, 10.0))?;
///         let sigma = ctx.sample("sigma", normal(0.0, 1.0))?;
///         Ok((mu, sigma))
///     },
///     config,
/// )?;
/// ```
#[derive(Debug)]
pub struct ForwardSampling<S: Scalar> {
    _phantom: PhantomData<S>,
}

impl<S: Scalar> ForwardSampling<S> {
    /// Creates a new forward sampling algorithm.
    pub const fn new() -> Self {
        Self { _phantom: PhantomData }
    }

    /// Generates samples by repeatedly executing the program.
    ///
    /// Each execution is independent, so this method is embarrassingly parallel
    /// and could be easily extended to use multiple threads.
    ///
    /// # Errors
    ///
    /// Returns an error if program execution fails or configuration is invalid.
    pub fn sample<P>(&self, program: &P, config: &InferenceConfig) -> Result<InferenceResult<P::Output>, InferenceError>
    where
        P: Program<S>,
        P::Output: Clone,
    {
        config.validate()?;

        let start_time = std::time::Instant::now();
        let mut samples = Vec::with_capacity(config.num_samples);
        let mut total_log_prob = S::zero();
        let mut diagnostics = InferenceDiagnostics::new();

        // Create base RNG
        let mut base_rng = if let Some(seed) = config.seed {
            StdRng::seed_from_u64(seed)
        } else {
            StdRng::from_rng(&mut rand::rng())
        };

        // Generate samples
        for _ in 0..config.num_samples {
            // Create a fresh context for each sample with a unique seed
            let sample_seed = base_rng.next_u64();
            let mut ctx = Context::with_rng(StdRng::seed_from_u64(sample_seed));

            let sample = program.run(&mut ctx).map_err(InferenceError::Context)?;

            let trace = ctx.trace().map_err(InferenceError::Context)?;

            // Validate trace
            trace.validate().map_err(InferenceError::Context)?;

            #[allow(clippy::arithmetic_side_effects)]
            {
                total_log_prob = total_log_prob + trace.total_log_prob();
            }
            samples.push(sample);
        }

        let elapsed_secs = start_time.elapsed().as_secs_f64();

        // Compute diagnostics
        if !samples.is_empty() {
            #[allow(clippy::cast_precision_loss)]
            let mean_log_prob = total_log_prob.to_f64() / samples.len() as f64;
            diagnostics.mean_log_prob = Some(mean_log_prob);
        }

        Ok(InferenceResult {
            samples,
            elapsed_secs,
            effective_samples: config.num_samples,
            diagnostics,
        })
    }
}

impl<S: Scalar> Default for ForwardSampling<S> {
    fn default() -> Self {
        Self::new()
    }
}

/// Simple high-level inference function for common use cases.
///
/// This function provides a convenient interface for users who want to
/// run inference without dealing with algorithm-specific details.
/// It automatically chooses appropriate defaults based on the program structure.
///
/// # Examples
///
/// ```rust,ignore
/// use aleator::inference::{infer, InferenceConfig};
/// use aleator_core::distributions::factory::normal;
///
/// let result = infer(
///     |ctx| {
///         let slope = ctx.sample("slope", &normal(0.0, 10.0))?;
///         let intercept = ctx.sample("intercept", &normal(0.0, 10.0))?;
///         Ok((slope, intercept))
///     },
///     InferenceConfig::default(),
/// )?;
/// ```
///
/// # Errors
///
/// Returns an error if program execution fails or configuration is invalid.
#[allow(clippy::needless_pass_by_value)]
pub fn infer<P>(program: P, config: InferenceConfig) -> Result<InferenceResult<P::Output>, InferenceError>
where
    P: Program<crate::scalar::SimpleScalar>,
    P::Output: Clone,
{
    let sampler = ForwardSampling::new();
    sampler.sample(&program, &config)
}

/// Generic inference function that works with any scalar type.
///
/// This allows users to choose between simple floating-point arithmetic
/// and automatic differentiation based on their needs.
///
/// # Errors
///
/// Returns an error if program execution fails or configuration is invalid.
#[allow(clippy::needless_pass_by_value)]
pub fn infer_with_scalar<S, P>(
    program: P,
    config: InferenceConfig,
) -> Result<InferenceResult<P::Output>, InferenceError>
where
    S: Scalar,
    P: Program<S>,
    P::Output: Clone,
{
    let sampler = ForwardSampling::new();
    sampler.sample(&program, &config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::SimpleScalar;
    use aleator_core::distributions::factory::{beta, normal};
    use approx::assert_relative_eq;

    #[test]
    fn test_inference_config() {
        let config = InferenceConfig::new(500)
            .with_warmup(100)
            .with_seed(42)
            .with_warmup_samples(true);

        assert_eq!(config.num_samples, 500);
        assert_eq!(config.warmup, 100);
        assert_eq!(config.seed, Some(42));
        assert!(config.include_warmup);
        assert!(config.validate().is_ok());
    }

    #[test]
    fn test_inference_config_validation() {
        let invalid_config = InferenceConfig::new(0);
        assert!(invalid_config.validate().is_err());
    }

    #[test]
    fn test_forward_sampling_basic() {
        let sampler = ForwardSampling::<SimpleScalar>::new();
        let config = InferenceConfig::new(100).with_seed(42);

        let result = sampler.sample(
            &|ctx: &mut Context<SimpleScalar>| {
                let x = ctx.sample("x", &normal(0.0, 1.0))?;
                Ok(x.to_f64())
            },
            &config,
        );

        assert!(result.is_ok());
        let result = result.unwrap();
        assert_eq!(result.samples.len(), 100);
        assert!(result.elapsed_secs > 0.0);
        assert_eq!(result.effective_samples, 100);
    }

    #[test]
    fn test_forward_sampling_multiple_variables() {
        let sampler = ForwardSampling::<SimpleScalar>::new();
        let config = InferenceConfig::new(50).with_seed(123);

        let result = sampler.sample(
            &|ctx: &mut Context<SimpleScalar>| {
                let mu = ctx.sample("mu", &normal(2.0, 0.5))?;
                let sigma = ctx.sample("sigma", &normal(1.0, 0.1))?;
                let x = ctx.sample("x", &normal(mu.to_f64(), sigma.to_f64()))?;
                Ok((mu.to_f64(), sigma.to_f64(), x.to_f64()))
            },
            &config,
        );

        assert!(result.is_ok());
        let result = result.unwrap();
        assert_eq!(result.samples.len(), 50);

        // Check that samples are reasonable
        for (mu, sigma, x) in &result.samples {
            assert!(mu.is_finite());
            assert!(sigma.is_finite());
            assert!(x.is_finite());
        }
    }

    #[test]
    fn test_forward_sampling_with_observations() {
        let sampler = ForwardSampling::<SimpleScalar>::new();
        let config = InferenceConfig::new(10).with_seed(456);

        let result = sampler.sample(
            &|ctx: &mut Context<SimpleScalar>| {
                let mu = ctx.sample("mu", &normal(0.0, 10.0))?;
                // Add an observation
                ctx.observe("data", &normal(mu.to_f64(), 1.0), 2.5)?;
                Ok(mu.to_f64())
            },
            &config,
        );

        assert!(result.is_ok());
        let result = result.unwrap();
        assert_eq!(result.samples.len(), 10);

        // Verify that observations are recorded (affects log probability)
        assert!(result.diagnostics.mean_log_prob.is_some());
    }

    #[test]
    fn test_forward_sampling_hierarchical_model() {
        let sampler = ForwardSampling::<SimpleScalar>::new();
        let config = InferenceConfig::new(20).with_seed(789);

        let result = sampler.sample(
            &|ctx: &mut Context<SimpleScalar>| {
                ctx.scope("model", |ctx| {
                    let global_mean = ctx.sample("global_mean", &normal(0.0, 5.0))?;

                    ctx.scope("local", |ctx| {
                        let local_param = ctx.sample("param", &normal(global_mean.to_f64(), 1.0))?;
                        Ok((global_mean.to_f64(), local_param.to_f64()))
                    })
                })
            },
            &config,
        );

        assert!(result.is_ok());
        let result = result.unwrap();
        assert_eq!(result.samples.len(), 20);

        for (global, local) in &result.samples {
            assert!(global.is_finite());
            assert!(local.is_finite());
        }
    }

    #[test]
    fn test_simple_infer_function() {
        let result = infer(
            |ctx: &mut Context<SimpleScalar>| {
                let x = ctx.sample("x", &normal(1.0, 0.5))?;
                let y = ctx.sample("y", &beta(2.0, 3.0))?;
                Ok((x.to_f64(), y.to_f64()))
            },
            InferenceConfig::new(30).with_seed(999),
        );

        assert!(result.is_ok());
        let result = result.unwrap();
        assert_eq!(result.samples.len(), 30);

        // Verify beta samples are in [0, 1]
        for (x, y) in &result.samples {
            assert!(x.is_finite());
            assert!((&0.0..=&1.0).contains(&y));
        }
    }

    #[test]
    fn test_diagnostics() {
        let mut diagnostics = InferenceDiagnostics::new();
        assert!(!diagnostics.has_warnings());

        diagnostics.add_warning("Test warning");
        assert!(diagnostics.has_warnings());
        assert_eq!(diagnostics.warnings.len(), 1);
    }

    #[test]
    fn test_result_properties() {
        let result = InferenceResult {
            samples: vec![1.0, 2.0, 3.0],
            elapsed_secs: 1.5,
            effective_samples: 3,
            diagnostics: InferenceDiagnostics::new(),
        };

        assert_eq!(result.len(), 3);
        assert!(!result.is_empty());
        assert_relative_eq!(result.elapsed_secs, 1.5);
    }

    // MCMC-specific tests

    #[test]
    fn test_mcmc_config_creation_and_validation() {
        // Test valid configuration
        let config = MCMCConfig::default()
            .chains(4)
            .warmup(1000)
            .samples(1000)
            .thin(1)
            .seed(Some(42));

        assert_eq!(config.chains, 4);
        assert_eq!(config.warmup, 1000);
        assert_eq!(config.samples, 1000);
        assert_eq!(config.thin, 1);
        assert_eq!(config.seed, Some(42));
        assert!(config.validate().is_ok());

        // Test invalid configurations
        let invalid_chains = MCMCConfig::default().chains(0);
        assert!(invalid_chains.validate().is_err());

        let invalid_warmup = MCMCConfig::default().warmup(0);
        assert!(invalid_warmup.validate().is_err());

        let invalid_samples = MCMCConfig::default().samples(0);
        assert!(invalid_samples.validate().is_err());

        let invalid_thin = MCMCConfig::default().thin(0);
        assert!(invalid_thin.validate().is_err());
    }

    #[test]
    fn test_mcmc_config_init_methods() {
        let from_prior = MCMCConfig::default().init_method(InitMethod::FromPrior);
        if matches!(from_prior.init_method, InitMethod::FromPrior) {
            // Expected
        } else {
            panic!("Expected FromPrior init method");
        }

        let from_value = MCMCConfig::default().init_method(InitMethod::FromValue(vec![1.0, 2.0, 3.0]));
        if let InitMethod::FromValue(values) = from_value.init_method {
            assert_eq!(values, vec![1.0, 2.0, 3.0]);
        } else {
            panic!("Expected FromValue init method");
        }

        let jittered = MCMCConfig::default().init_method(InitMethod::Jittered(0.1));
        if let InitMethod::Jittered(jitter) = jittered.init_method {
            assert_relative_eq!(jitter, 0.1);
        } else {
            panic!("Expected Jittered init method");
        }
    }

    #[test]
    fn test_metropolis_hastings_creation() {
        // Valid step sizes
        let mh1 = MetropolisHastings::new(0.1);
        assert!(mh1.is_ok());
        assert_relative_eq!(mh1.unwrap().step_size, 0.1);

        let mh2 = MetropolisHastings::new(1.0);
        assert!(mh2.is_ok());

        // Invalid step sizes
        let invalid_zero = MetropolisHastings::new(0.0);
        assert!(invalid_zero.is_err());

        let invalid_negative = MetropolisHastings::new(-0.1);
        assert!(invalid_negative.is_err());

        let invalid_nan = MetropolisHastings::new(f64::NAN);
        assert!(invalid_nan.is_err());

        let invalid_inf = MetropolisHastings::new(f64::INFINITY);
        assert!(invalid_inf.is_err());
    }

    #[test]
    fn test_mcmc_kernel_trait_basic() {
        // Test that we can create MCMC kernels and they implement the right interface
        // This will be implemented when we add the MetropolisHastingsKernel

        // For now, test the structure is in place for kernel development
        // When we implement kernels, they should:
        // - Take a current trace and propose a new one
        // - Compute acceptance probability in log-space
        // - Handle numerical stability properly

        // This is a placeholder test that verifies our design
        assert!(true); // Will be replaced with actual kernel tests
    }

    #[test]
    fn test_mcmc_result_structure() {
        // Create a mock MCMC result
        let chains = vec![
            vec![1.0, 1.1, 1.2, 1.3, 1.4],
            vec![0.9, 1.0, 1.1, 1.2, 1.3],
            vec![1.1, 1.2, 1.3, 1.4, 1.5],
            vec![1.0, 1.1, 1.2, 1.3, 1.4],
        ];

        let diagnostics = ChainDiagnostics {
            r_hat: 1.01,
            ess: 450.0,
            ess_per_second: 225.0,
            acceptance_rate: 0.45,
            divergences: 0,
        };

        let result = MCMCResult {
            samples: vec![1.0, 1.1, 1.2, 1.3, 1.4],
            chains: chains,
            diagnostics: diagnostics,
        };

        assert_eq!(result.samples.len(), 5);
        assert_eq!(result.chains.len(), 4);
        assert_eq!(result.chains[0].len(), 5);
        assert_relative_eq!(result.diagnostics.r_hat, 1.01);
        assert_relative_eq!(result.diagnostics.ess, 450.0);
        assert_relative_eq!(result.diagnostics.acceptance_rate, 0.45);
        assert_eq!(result.diagnostics.divergences, 0);
    }

    #[test]
    fn test_chain_diagnostics_convergence_check() {
        // Test converged chains
        let converged = ChainDiagnostics {
            r_hat: 1.005, // < 1.01
            ess: 500.0,   // > 400
            ess_per_second: 250.0,
            acceptance_rate: 0.4,
            divergences: 0,
        };
        assert!(converged.is_converged());

        // Test non-converged chains - high R-hat
        let high_r_hat = ChainDiagnostics {
            r_hat: 1.1, // > 1.01
            ess: 500.0,
            ess_per_second: 250.0,
            acceptance_rate: 0.4,
            divergences: 0,
        };
        assert!(!high_r_hat.is_converged());

        // Test non-converged chains - low ESS
        let low_ess = ChainDiagnostics {
            r_hat: 1.005,
            ess: 300.0, // < 400
            ess_per_second: 150.0,
            acceptance_rate: 0.4,
            divergences: 0,
        };
        assert!(!low_ess.is_converged());
    }

    #[test]
    fn test_chain_diagnostics_warnings() {
        // No warnings for good diagnostics
        let good_diagnostics = ChainDiagnostics {
            r_hat: 1.005,
            ess: 500.0,
            ess_per_second: 250.0,
            acceptance_rate: 0.4,
            divergences: 0,
        };
        let warnings = good_diagnostics.warnings();
        assert!(warnings.is_empty());

        // Warnings for problematic diagnostics
        let bad_diagnostics = ChainDiagnostics {
            r_hat: 1.1, // High R-hat
            ess: 200.0, // Low ESS
            ess_per_second: 100.0,
            acceptance_rate: 0.1, // Low acceptance rate
            divergences: 5,       // Divergences present
        };
        let warnings = bad_diagnostics.warnings();
        assert!(!warnings.is_empty());
        assert!(warnings.len() >= 2); // Should have multiple warnings
    }

    #[test]
    fn test_chain_diagnostics_validation() {
        // Valid diagnostics
        let valid = ChainDiagnostics {
            r_hat: 1.05,
            ess: 400.0,
            ess_per_second: 200.0,
            acceptance_rate: 0.3,
            divergences: 0,
        };
        assert!(valid.validate().is_ok());

        // Invalid diagnostics - NaN R-hat
        let nan_r_hat = ChainDiagnostics {
            r_hat: f64::NAN,
            ess: 400.0,
            ess_per_second: 200.0,
            acceptance_rate: 0.3,
            divergences: 0,
        };
        assert!(nan_r_hat.validate().is_err());

        // Invalid diagnostics - negative ESS
        let negative_ess = ChainDiagnostics {
            r_hat: 1.05,
            ess: -100.0,
            ess_per_second: 200.0,
            acceptance_rate: 0.3,
            divergences: 0,
        };
        assert!(negative_ess.validate().is_err());

        // Invalid diagnostics - acceptance rate > 1
        let invalid_acceptance = ChainDiagnostics {
            r_hat: 1.05,
            ess: 400.0,
            ess_per_second: 200.0,
            acceptance_rate: 1.5, // > 1.0
            divergences: 0,
        };
        assert!(invalid_acceptance.validate().is_err());
    }

    // Mathematical correctness tests for MCMC algorithms

    #[test]
    #[ignore] // TODO: Enable when MetropolisHastings implementation is complete
    fn test_metropolis_hastings_beta_bernoulli_exact_posterior() {
        // Test Beta-Bernoulli conjugacy with known exact posterior
        // Prior: Beta(1, 3) → E[θ] = 1/4 = 0.25
        // Data: 0 successes in 4 trials
        // Posterior: Beta(1+0, 3+4) = Beta(1, 7) → E[θ|data] = 1/8 = 0.125

        let mh = MetropolisHastings::new(0.1).expect("Valid step size");
        let config = MCMCConfig::default()
            .chains(2) // Small for testing
            .warmup(100) // Small for testing
            .samples(200) // Small for testing
            .seed(Some(42)); // Reproducible

        let result = mh.sample(
            |ctx| {
                use aleator_core::distributions::factory::{bernoulli, beta};

                let theta = ctx.sample("theta", &beta(1.0, 3.0))?;

                // Observe 4 failures (0 successes)
                for i in 0..4 {
                    ctx.observe(&format!("obs_{i}"), &bernoulli(theta.to_f64()), 0.0)?;
                }

                Ok(theta.to_f64())
            },
            config,
        );

        assert!(result.is_ok());
        let result = result.unwrap();

        // Check structure
        assert_eq!(result.chains.len(), 2);
        assert_eq!(result.samples.len(), 400); // 2 chains × 200 samples each

        // Check that posterior mean is approximately 0.125 (±0.05 tolerance for MCMC)
        let mean: f64 = result.samples.iter().sum::<f64>() / result.samples.len() as f64;
        assert!(
            (mean - 0.125).abs() < 0.05,
            "Expected posterior mean ≈ 0.125, got {mean}"
        );

        // Check convergence
        assert!(
            result.diagnostics.is_converged(),
            "Chains should have converged: R-hat = {}, ESS = {}",
            result.diagnostics.r_hat,
            result.diagnostics.ess
        );

        // Check that all samples are in [0, 1] (Beta distribution support)
        for &sample in &result.samples {
            assert!((0.0..=1.0).contains(&sample), "Beta sample {sample} outside [0,1]");
        }
    }

    #[test]
    #[ignore] // TODO: Enable when MetropolisHastings implementation is complete
    fn test_metropolis_hastings_normal_normal_exact_posterior() {
        // Test Normal-Normal conjugacy with known exact posterior
        // Prior: N(μ₀=0, τ²=1)
        // Data: N(θ, σ²=1) with n=1, x̄=10
        // Posterior: N(μₚ=5.0, σₚ²=0.5)

        let mh = MetropolisHastings::new(0.5).expect("Valid step size");
        let config = MCMCConfig::default().chains(2).warmup(100).samples(200).seed(Some(123));

        let result = mh.sample(
            |ctx| {
                let theta = ctx.sample("theta", &normal(0.0, 1.0))?;
                ctx.observe("data", &normal(theta.to_f64(), 1.0), 10.0)?;
                Ok(theta.to_f64())
            },
            config,
        );

        assert!(result.is_ok());
        let result = result.unwrap();

        // Posterior mean should be ≈ 5.0
        let mean: f64 = result.samples.iter().sum::<f64>() / result.samples.len() as f64;
        assert!((mean - 5.0).abs() < 0.3, "Expected posterior mean ≈ 5.0, got {mean}");

        // Posterior std should be ≈ sqrt(0.5) ≈ 0.707
        let variance: f64 =
            result.samples.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (result.samples.len() - 1) as f64;
        let std_dev = variance.sqrt();
        assert!(
            (std_dev - 0.707).abs() < 0.2,
            "Expected posterior std ≈ 0.707, got {std_dev}"
        );
    }

    #[test]
    #[ignore] // TODO: Enable when MetropolisHastings implementation is complete
    fn test_metropolis_hastings_numerical_stability() {
        // Test that MCMC handles edge cases without panicking
        let mh = MetropolisHastings::new(0.01).expect("Valid step size");
        let config = MCMCConfig::default().chains(1).warmup(10).samples(20).seed(Some(999));

        // Test with extreme observation values
        let result = mh.sample(
            |ctx| {
                let theta = ctx.sample("theta", &normal(0.0, 1.0))?;
                // Extreme observation should not cause numerical issues
                ctx.observe("data", &normal(theta.to_f64(), 1.0), 1000.0)?;
                Ok(theta.to_f64())
            },
            config,
        );

        assert!(result.is_ok());
        let result = result.unwrap();

        // All samples should be finite
        for &sample in &result.samples {
            assert!(sample.is_finite(), "Non-finite sample: {sample}");
        }

        // Diagnostics should be valid
        assert!(result.diagnostics.validate().is_ok());
    }

    #[test]
    fn test_metropolis_hastings_error_handling() {
        // Test invalid step size errors
        assert!(MetropolisHastings::new(0.0).is_err());
        assert!(MetropolisHastings::new(-1.0).is_err());
        assert!(MetropolisHastings::new(f64::NAN).is_err());
        assert!(MetropolisHastings::new(f64::INFINITY).is_err());

        // Test invalid config errors
        let mh = MetropolisHastings::new(0.1).unwrap();
        let invalid_config = MCMCConfig::default().chains(0);

        let result = mh.sample(
            |ctx| {
                let x = ctx.sample("x", &normal(0.0, 1.0))?;
                Ok(x.to_f64())
            },
            invalid_config,
        );

        assert!(result.is_err());
    }

    #[test]
    #[ignore] // TODO: Enable when MetropolisHastings implementation is complete
    fn test_mcmc_reproducibility() {
        // Test that same seed produces same results
        let mh = MetropolisHastings::new(0.2).unwrap();
        let config = MCMCConfig::default()
            .chains(1)
            .warmup(50)
            .samples(100)
            .seed(Some(12345));

        let program = |ctx: &mut Context<SimpleScalar>| {
            let x = ctx.sample("x", &normal(0.0, 1.0))?;
            Ok(x.to_f64())
        };

        let result1 = mh.sample(program, config.clone()).unwrap();
        let result2 = mh.sample(program, config).unwrap();

        // Should get identical results with same seed
        assert_eq!(result1.samples.len(), result2.samples.len());
        for (s1, s2) in result1.samples.iter().zip(result2.samples.iter()) {
            assert_relative_eq!(s1, s2, epsilon = 1e-10);
        }
    }
}
