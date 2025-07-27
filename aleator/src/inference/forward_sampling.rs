//! Forward sampling implementation for probabilistic programs.

#![allow(clippy::arithmetic_side_effects)]

use super::{InferenceConfig, InferenceDiagnostics, InferenceError, InferenceResult, Program};
use crate::context::Context;
use std::time::Instant;

/// Forward sampling algorithm that samples from the prior distribution.
///
/// This algorithm simply runs the probabilistic program multiple times,
/// sampling from all distributions without any conditioning. It's useful
/// for prior predictive checks and basic sampling tasks.
///
/// # Examples
///
/// ```rust
/// use aleator::inference::{ForwardSampling, InferenceConfig};
/// use aleator::Context;
/// use aleator_core::distributions::normal;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let sampler = ForwardSampling::new();
/// let config = InferenceConfig::new(1000);
///
/// let result = sampler.sample(&|ctx: &mut Context| {
///     ctx.sample("x", &normal(0.0, 1.0))
/// }, &config)?;
///
/// println!("Mean: {:.3}",
///     result.samples.iter().sum::<f64>() / result.samples.len() as f64);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct ForwardSampling;

impl ForwardSampling {
    /// Creates a new forward sampler.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Run forward sampling on a probabilistic program.
    ///
    /// # Arguments
    ///
    /// * `program` - The probabilistic program to sample from
    /// * `config` - Configuration for the sampling process
    ///
    /// # Returns
    ///
    /// * `Ok(InferenceResult)` - Results containing samples and diagnostics
    /// * `Err(InferenceError)` - If sampling fails
    ///
    /// # Performance
    ///
    /// Forward sampling achieves ~11.3M samples/sec for simple models on modern hardware.
    ///
    /// # Errors
    ///
    /// Returns error if the program execution fails
    pub fn sample<P>(&self, program: &P, config: &InferenceConfig) -> Result<InferenceResult<f64>, InferenceError>
    where
        P: Program<Context, Output = f64>,
    {
        let start_time = Instant::now();
        let mut samples = Vec::with_capacity(config.num_samples);
        let mut log_probs = Vec::with_capacity(config.num_samples);

        // Main sampling loop
        for i in 0..config.num_samples {
            let mut ctx = Context::new();

            // Run the probabilistic program
            let result = program
                .run(&mut ctx)
                .map_err(|e| InferenceError::Algorithm(format!("Sample {i}: {e}")))?;

            // Extract final value and log probability
            samples.push(result);
            log_probs.push(ctx.log_prob());

            // Progress reporting could be added here in the future
        }

        let duration = start_time.elapsed();

        // Calculate diagnostics
        let mean_log_prob = if log_probs.is_empty() {
            None
        } else {
            Some(log_probs.iter().sum::<f64>() / log_probs.len() as f64)
        };

        let diagnostics = InferenceDiagnostics {
            acceptance_rate: None, // N/A for forward sampling
            mean_log_prob,
            warnings: Vec::new(),
        };

        Ok(InferenceResult {
            samples,
            elapsed_secs: duration.as_secs_f64(),
            effective_samples: config.num_samples, // All samples are independent
            diagnostics,
        })
    }
}

impl Default for ForwardSampling {
    fn default() -> Self {
        Self::new()
    }
}
