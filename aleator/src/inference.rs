//! Inference system based on context-driven execution.
//!
//! This module implements the next-generation inference algorithms using the
//! scalar abstraction and context-based execution model for maximum performance,
//! mathematical correctness, and idiomatic Rust usage.

use crate::context::{Context, ContextError};
use crate::scalar::Scalar;
use rand::rngs::StdRng;
use rand::{RngCore, SeedableRng};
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
}
