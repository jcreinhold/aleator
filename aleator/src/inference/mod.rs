#![allow(clippy::type_repetition_in_bounds)]
//! Inference system based on context-driven execution.
//!
//! This module provides a comprehensive suite of inference algorithms for probabilistic
//! programming, built on the scalar abstraction and context-based execution model for
//! maximum performance, mathematical correctness, and idiomatic Rust usage.
//!
//! # Available Algorithms
//!
//! ## Forward Sampling
//! - **`ForwardSampling`**: Samples from the prior distribution (no conditioning)
//!
//! ## MCMC Algorithms
//! - **`MetropolisHastings`**: Classic random-walk MCMC
//! - **HMC**: Hamiltonian Monte Carlo (future)
//! - **NUTS**: No U-Turn Sampler (future)
//!
//! # Examples
//!
//! ## Forward Sampling
//! ```rust
//! use aleator::inference::{ForwardSampling, InferenceConfig};
//! use aleator::Context;
//! use aleator_core::backend::{NativeBackend, TensorOps};
//! use aleator_core::distributions::normal;
//!
//! let backend = NativeBackend::<f64>::new();
//! let sampler = ForwardSampling::new();
//! let config = InferenceConfig::new(1000);
//! let result = sampler.sample(&backend, &|ctx: &mut Context<NativeBackend>| {
//!     let x = ctx.sample("x", &normal(&backend, 0.0, 1.0))?;
//!     Ok(x)
//! }, &config)?;
//! # Ok::<(), aleator::inference::InferenceError>(())
//! ```
//!
//! ## MCMC Sampling
//! ```rust
//! use aleator::inference::mcmc::{MetropolisHastings, MCMCSampler};
//! use aleator::inference::MCMCConfig;
//! use aleator::context::MCMCContext;
//! use aleator_core::backend::{NativeBackend, TensorOps};
//! use aleator_core::distributions::{beta, bernoulli};
//!
//! let backend = NativeBackend::<f64>::new();
//! let mcmc = MetropolisHastings::new(0.1)?;
//! let config = MCMCConfig::new().chains(4).warmup(1000).samples(2000);
//! let result = mcmc.sample(|ctx: &mut MCMCContext<NativeBackend<f64>>| {
//!     let theta = ctx.sample("theta", &beta(&backend, 1.0, 1.0))?;
//!     ctx.observe("obs", &bernoulli(&backend, theta.as_scalar()), backend.scalar(1.0))?;
//!     Ok(theta.as_scalar())
//! }, config)?;
//! # Ok::<(), aleator::inference::InferenceError>(())
//! ```

pub mod config;
pub mod diagnostics;
pub mod errors;
pub mod forward_sampling;
pub mod mcmc;
pub mod results;
pub mod transforms;

// Automatic differentiation components (requires burn-backend feature)
#[cfg(feature = "burn-backend")]
pub mod autodiff;

// Re-export core types and configs
pub use config::{InferenceConfig, InitMethod, MCMCConfig};
pub use diagnostics::ChainDiagnostics;
pub use errors::InferenceError;
pub use results::{InferenceDiagnostics, InferenceResult, MCMCResult};

// Re-export algorithms
pub use forward_sampling::ForwardSampling;
pub use mcmc::{MCMCSampler, MetropolisHastings};

use crate::context::{Context, ContextError};
use aleator_core::backend::ComputeBackend;

/// Inference algorithm selection enumeration.
///
/// Used for algorithm dispatch and configuration in high-level interfaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Algorithm {
    /// Forward sampling from the prior distribution.
    ForwardSampling,
    /// Metropolis-Hastings MCMC algorithm.
    MetropolisHastings,
    /// Hamiltonian Monte Carlo (future implementation).
    HMC,
    /// No U-Turn Sampler (future implementation).
    NUTS,
    /// Variational inference (future implementation).
    Variational,
}

/// Trait for probabilistic programs that can be executed with a context.
///
/// This trait abstracts over different representations of probabilistic programs,
/// allowing both closures and structured program types to be used with inference algorithms.
///
/// # Examples
///
/// ```rust
/// use aleator::inference::Program;
/// use aleator::Context;
/// use aleator_core::backend::{NativeBackend, TensorOps};
/// use aleator_core::distributions::normal;
///
/// let backend = NativeBackend::<f64>::new();
/// // Closure automatically implements Program
/// let program = |ctx: &mut Context<NativeBackend>| -> Result<f64, aleator::context::ContextError> {
///     let x = ctx.sample("x", &normal(&backend, 0.0, 1.0))?;
///     Ok(x.as_scalar())
/// };
///
/// // Can be used with any inference algorithm
/// # Ok::<(), aleator::context::ContextError>(())
/// ```
pub trait Program<B: ComputeBackend + Clone> {
    /// The output type of the program.
    type Output;

    /// Executes the program with the given context.
    ///
    /// # Arguments
    ///
    /// * `ctx` - The execution context for sampling and observation
    ///
    /// # Returns
    ///
    /// The result of program execution.
    ///
    /// # Errors
    ///
    /// Returns an error if program execution fails.
    fn call(&self, ctx: &mut Context<B>) -> Result<Self::Output, ContextError>;
}

// Implement Program for closure types
impl<B: ComputeBackend + Clone, T, F> Program<B> for F
where
    F: Fn(&mut Context<B>) -> Result<T, ContextError>,
{
    type Output = T;

    fn call(&self, ctx: &mut Context<B>) -> Result<Self::Output, ContextError> {
        self(ctx)
    }
}

/// High-level inference function for simple use cases.
///
/// This provides a convenient interface for forward sampling without needing
/// to explicitly create a `ForwardSampling` instance.
///
/// # Arguments
///
/// * `program` - The probabilistic program to sample from
/// * `config` - Configuration for the inference algorithm
///
/// # Returns
///
/// Results containing samples and diagnostics.
///
/// # Errors
///
/// Returns an error if program execution fails or configuration is invalid.
///
/// # Examples
///
/// ```rust
/// use aleator::inference::{infer, InferenceConfig};
/// use aleator::Context;
/// use aleator_core::backend::{NativeBackend, TensorOps};
/// use aleator_core::distributions::normal;
///
/// let config = InferenceConfig::new(100);
/// let result = infer(|ctx: &mut Context<NativeBackend>| {
///     let backend = NativeBackend::<f64>::new();
///     let x = ctx.sample("x", &normal(&backend, 0.0, 1.0))?;
///     Ok(x.as_scalar())
/// }, config)?;
/// # Ok::<(), aleator::inference::InferenceError>(())
/// ```
#[allow(clippy::needless_pass_by_value)]
pub fn infer<P>(program: P, config: InferenceConfig) -> Result<InferenceResult<P::Output>, InferenceError>
where
    P: Program<aleator_core::backend::NativeBackend<f64>>,
    P::Output: Clone,
{
    let backend = aleator_core::backend::NativeBackend::<f64>::new();
    let sampler = ForwardSampling::new();
    sampler.sample(&backend, &program, &config)
}

/// Initialize tracing for inference algorithms.
///
/// This function initializes the tracing subscriber with an environment filter
/// that reads from the `RUST_LOG` environment variable. This allows you to
/// control logging verbosity at runtime.
///
/// # Environment Variables
///
/// - `RUST_LOG`: Controls logging level. Examples:
///   - `RUST_LOG=info` - Show info, warn, and error messages
///   - `RUST_LOG=aleator=debug` - Show debug messages for aleator crate
///   - `RUST_LOG=aleator::inference::mcmc=trace` - Show trace messages for MCMC
///
/// # Examples
///
/// ```rust,no_run
/// use aleator::inference::init_tracing;
///
/// // Initialize tracing at the start of your program
/// init_tracing();
///
/// // Now run inference with logging enabled
/// // Set RUST_LOG=info to see chain progress
/// // Set RUST_LOG=debug to see divergence details
/// ```
///
/// # Panics
///
/// This function will panic if called multiple times, as only one global
/// subscriber can be set. Call this once at the start of your program.
pub fn init_tracing() {
    use tracing_subscriber::EnvFilter;

    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env())
        .init();
}
