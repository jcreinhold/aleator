//! Inference system based on context-driven execution.
//!
//! This module implements the next-generation inference algorithms using the
//! scalar abstraction and context-based execution model for maximum performance,
//! mathematical correctness, and idiomatic Rust usage.

pub mod config;
pub mod diagnostics;
pub mod errors;
pub mod results;

pub use config::{InferenceConfig, InitMethod, MCMCConfig};
pub use diagnostics::ChainDiagnostics;
pub use errors::InferenceError;
pub use results::{InferenceDiagnostics, InferenceResult, MCMCResult};

use crate::context::{Context, ContextError};
use crate::scalar::Scalar;
use rand::SeedableRng;
use rand::rngs::StdRng;
use std::marker::PhantomData;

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

/// Trait for probabilistic programs that can be executed with a context.
pub trait Program<S: Scalar> {
    /// The output type of the program.
    type Output;
    /// Executes the program with the given context.
    ///
    /// # Errors
    ///
    /// Returns an error if program execution fails.
    fn call(&self, ctx: &mut Context<S>) -> Result<Self::Output, ContextError>;
}

// Implement Program for closure types
impl<S: Scalar, T, F> Program<S> for F
where
    F: Fn(&mut Context<S>) -> Result<T, ContextError>,
{
    type Output = T;

    fn call(&self, ctx: &mut Context<S>) -> Result<Self::Output, ContextError> {
        self(ctx)
    }
}

/// Forward sampling algorithm that samples from the prior distribution.
pub struct ForwardSampling<S: Scalar> {
    _phantom: PhantomData<S>,
}

impl<S: Scalar> ForwardSampling<S> {
    /// Creates a new forward sampler.
    pub const fn new() -> Self {
        Self { _phantom: PhantomData }
    }

    /// Samples from the program using forward sampling.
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

        let mut samples = Vec::with_capacity(config.num_samples);
        let mut total_log_prob = S::zero();
        let start_time = std::time::Instant::now();

        // Set up RNG
        let mut rng = if let Some(seed) = config.seed {
            StdRng::seed_from_u64(seed)
        } else {
            StdRng::from_rng(&mut rand::rng())
        };

        for _ in 0..config.num_samples {
            let mut ctx = Context::with_rng(StdRng::from_rng(&mut rng));
            let output = program.call(&mut ctx)?;
            let trace = ctx.trace()?;
            let log_prob = trace.total_log_prob();

            #[allow(clippy::arithmetic_side_effects)]
            {
                total_log_prob = total_log_prob + log_prob;
            }

            samples.push(output);
        }

        let elapsed = start_time.elapsed();
        let mut diagnostics = InferenceDiagnostics::new();

        if !samples.is_empty() {
            let mean_log_prob = {
                let len = samples.len();
                if len == 0 {
                    0.0
                } else {
                    #[allow(clippy::cast_precision_loss)]
                    {
                        total_log_prob.to_f64() / (len as f64)
                    }
                }
            };
            diagnostics.mean_log_prob = Some(mean_log_prob);
        }

        Ok(InferenceResult {
            samples,
            elapsed_secs: elapsed.as_secs_f64(),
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
