//! Forward sampling implementation for probabilistic programs.

#![allow(clippy::arithmetic_side_effects)]

use super::{
    ForwardSamplingConfig, ForwardSamplingContext, ForwardSamplingDiagnostics, ForwardSamplingError,
    ForwardSamplingResult, ProgramExecutionError,
};
use aleator_core::Program;
use std::time::Instant;
use tracing::{debug, info};

/// Forward sampling algorithm that samples from the prior distribution.
///
/// This algorithm simply runs the probabilistic program multiple times,
/// sampling from all distributions without any conditioning. It's useful
/// for prior predictive checks and basic sampling tasks.
///
/// # Examples
///
/// ```rust
/// use aleator::forward_sampling::{ForwardSampling, ForwardSamplingConfig, ForwardSamplingContext};
/// use aleator_core::{Context, distributions::normal};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let sampler = ForwardSampling::new();
/// let config = ForwardSamplingConfig::new(1000);
///
/// let result = sampler.sample(&|ctx: &mut ForwardSamplingContext| {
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
    pub fn sample<P>(
        &self,
        program: &P,
        config: &ForwardSamplingConfig,
    ) -> Result<ForwardSamplingResult<f64>, ForwardSamplingError>
    where
        P: Program<ForwardSamplingContext, Output = f64>,
    {
        info!(num_samples = config.num_samples, "Starting forward sampling");

        let start_time = Instant::now();
        let mut samples = Vec::with_capacity(config.num_samples);
        let mut log_probs = Vec::with_capacity(config.num_samples);

        // Main sampling loop
        for i in 0..config.num_samples {
            let mut ctx = ForwardSamplingContext::new();

            // Run the probabilistic program
            let result = program.run(&mut ctx).map_err(|e| {
                ForwardSamplingError::ProgramExecution(ProgramExecutionError {
                    context: "Failed to run forward sampling",
                    source: Box::new(e),
                })
            })?;

            // Extract final value and log probability
            let log_prob = ctx.log_prob();
            samples.push(result);
            log_probs.push(log_prob);

            // Log progress for first few samples and milestones
            if i < 5 || (i > 0 && i % 1000 == 0) {
                debug!(sample = i, value = result, log_prob = log_prob, "Forward sample");
            }
        }

        let duration = start_time.elapsed();

        // Calculate diagnostics
        let mean_log_prob = if log_probs.is_empty() {
            None
        } else {
            Some(log_probs.iter().sum::<f64>() / log_probs.len() as f64)
        };

        let diagnostics = ForwardSamplingDiagnostics {
            mean_log_prob,
            samples_per_sec: config.num_samples as f64 / duration.as_secs_f64(),
        };

        info!(
            elapsed_secs = duration.as_secs_f64(),
            samples_per_sec = config.num_samples as f64 / duration.as_secs_f64(),
            mean_log_prob = ?mean_log_prob,
            "Forward sampling completed"
        );

        Ok(ForwardSamplingResult {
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
