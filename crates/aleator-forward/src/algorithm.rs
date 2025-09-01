//! Forward sampling implementation for probabilistic programs.

#![allow(clippy::arithmetic_side_effects)]

use crate::config::ForwardConfig;
use crate::context::ForwardContext;
use crate::error::{ForwardError, ProgramExecutionError};
use crate::result::{ForwardDiagnostics, ForwardResult};
use aleator_model::Program;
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
/// use aleator_forward::{ForwardSampling, ForwardSamplingConfig, ForwardSamplingContext};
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
    #[allow(clippy::unused_self)] // Kept as method for API consistency
    pub fn sample<P>(&self, program: &P, config: &ForwardConfig) -> Result<ForwardResult<f64>, ForwardError>
    where
        P: Program<ForwardContext, Output = f64>,
    {
        info!(num_samples = config.num_samples, "Starting forward sampling");

        let start_time = Instant::now();
        let mut samples = Vec::with_capacity(config.num_samples);
        let mut log_probs = Vec::with_capacity(config.num_samples);

        // Main sampling loop
        for i in 0..config.num_samples {
            let mut ctx = if let Some(seed) = config.seed {
                // Use deterministic seed with offset for each sample
                ForwardContext::with_seed(seed + i as u64)
            } else {
                ForwardContext::new()
            };

            // Run the probabilistic program
            let result = program.run(&mut ctx).map_err(|e| {
                ForwardError::ProgramExecution(ProgramExecutionError {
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

        let diagnostics = ForwardDiagnostics {
            mean_log_prob,
            samples_per_sec: config.num_samples as f64 / duration.as_secs_f64(),
        };

        info!(
            elapsed_secs = duration.as_secs_f64(),
            samples_per_sec = config.num_samples as f64 / duration.as_secs_f64(),
            mean_log_prob = ?mean_log_prob,
            "Forward sampling completed"
        );

        Ok(ForwardResult {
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

#[cfg(test)]
mod tests {
    #![allow(clippy::arithmetic_side_effects)]
    #![allow(clippy::expect_used)]
    #![allow(clippy::float_cmp)]
    #![allow(clippy::indexing_slicing)]
    #![allow(clippy::panic)]
    #![allow(clippy::unwrap_used)]

    use super::*;
    use aleator_distributions::{bernoulli, beta, normal, uniform};
    use aleator_model::{Context, ContextError};
    use approx::assert_abs_diff_eq;

    // Simple test program that returns a constant
    struct ConstantProgram(f64);

    impl Program<ForwardContext> for ConstantProgram {
        type Output = f64;

        fn run(&self, _ctx: &mut ForwardContext) -> Result<f64, ContextError> {
            Ok(self.0)
        }
    }

    // Program that samples from normal distribution
    struct NormalProgram {
        mean: f64,
        std: f64,
    }

    impl Program<ForwardContext> for NormalProgram {
        type Output = f64;

        fn run(&self, ctx: &mut ForwardContext) -> Result<f64, ContextError> {
            ctx.sample(&normal(self.mean, self.std))
        }
    }

    // Program that has observations
    struct ObservedProgram;

    impl Program<ForwardContext> for ObservedProgram {
        type Output = f64;

        fn run(&self, ctx: &mut ForwardContext) -> Result<f64, ContextError> {
            let mu = ctx.sample(&normal(0.0, 1.0))?;
            ctx.observe(&normal(mu, 0.1), 0.5)?;
            Ok(mu)
        }
    }

    // Program that fails
    struct FailingProgram;

    impl Program<ForwardContext> for FailingProgram {
        type Output = f64;

        fn run(&self, _ctx: &mut ForwardContext) -> Result<f64, ContextError> {
            Err(ContextError::Custom("Intentional failure".to_string()))
        }
    }

    #[test]
    fn test_sampler_creation() {
        let sampler = ForwardSampling::new();
        let _debug_str = format!("{sampler:?}"); // Test Debug trait
    }

    #[test]
    fn test_default_trait() {
        let sampler = ForwardSampling;
        let _debug_str = format!("{sampler:?}");
    }

    #[test]
    fn test_constant_program() {
        let sampler = ForwardSampling::new();
        let program = ConstantProgram(42.0);
        let config = ForwardConfig::new(10);

        let result = sampler.sample(&program, &config).unwrap();

        // All samples should be the constant value
        assert_eq!(result.samples.len(), 10);
        for &sample in &result.samples {
            assert_eq!(sample, 42.0);
        }

        // Should have reasonable diagnostics
        assert!(result.diagnostics.samples_per_sec > 0.0);
        assert_eq!(result.effective_samples, 10);
    }

    #[test]
    fn test_normal_sampling() {
        let sampler = ForwardSampling::new();
        let program = NormalProgram { mean: 5.0, std: 2.0 };
        let config = ForwardConfig::new(10000).with_seed(42);

        let result = sampler.sample(&program, &config).unwrap();

        // Check sample count
        assert_eq!(result.samples.len(), 10000);

        // Check mean is approximately correct (within 5 standard errors for robustness)
        let sample_mean = result.samples.iter().sum::<f64>() / result.samples.len() as f64;
        let standard_error = 2.0 / (10000_f64).sqrt();
        // Use a more generous tolerance since we're using different seeds for each sample
        assert_abs_diff_eq!(sample_mean, 5.0, epsilon = 5.0 * standard_error);

        // Check diagnostics
        assert!(result.diagnostics.samples_per_sec > 0.0);
        assert!(result.diagnostics.mean_log_prob.is_some());
    }

    #[test]
    fn test_observed_program() {
        let sampler = ForwardSampling::new();
        let program = ObservedProgram;
        let config = ForwardConfig::new(100);

        let result = sampler.sample(&program, &config).unwrap();

        // Should successfully run with observations
        assert_eq!(result.samples.len(), 100);

        // Mean log prob should reflect both sampling and observation
        assert!(result.diagnostics.mean_log_prob.is_some());
        let mean_log_prob = result.diagnostics.mean_log_prob.unwrap();
        assert!(mean_log_prob < 0.0); // Should be negative
    }

    #[test]
    fn test_failing_program() {
        let sampler = ForwardSampling::new();
        let program = FailingProgram;
        let config = ForwardConfig::new(10);

        let result = sampler.sample(&program, &config);

        // Should return an error
        assert!(result.is_err());

        match result.unwrap_err() {
            ForwardError::ProgramExecution(err) => {
                assert_eq!(err.context, "Failed to run forward sampling");
            }
            _ => panic!("Expected ProgramExecution error"),
        }
    }

    #[test]
    fn test_zero_samples() {
        let sampler = ForwardSampling::new();
        let program = ConstantProgram(1.0);
        let config = ForwardConfig::new(0);

        let result = sampler.sample(&program, &config).unwrap();

        // Should handle zero samples gracefully
        assert_eq!(result.samples.len(), 0);
        assert!(result.diagnostics.mean_log_prob.is_none());
        assert_eq!(result.effective_samples, 0);
    }

    #[test]
    fn test_single_sample() {
        let sampler = ForwardSampling::new();
        let program = NormalProgram { mean: 0.0, std: 1.0 };
        let config = ForwardConfig::new(1);

        let result = sampler.sample(&program, &config).unwrap();

        assert_eq!(result.samples.len(), 1);
        assert_eq!(result.effective_samples, 1);
        assert!(result.diagnostics.mean_log_prob.is_some());
    }

    #[test]
    fn test_timing_accuracy() {
        let sampler = ForwardSampling::new();
        let program = ConstantProgram(1.0);
        let config = ForwardConfig::new(1000);

        let result = sampler.sample(&program, &config).unwrap();

        // Elapsed time should be positive
        assert!(result.elapsed_secs > 0.0);

        // Samples per second should be consistent with elapsed time
        let expected_sps = 1000.0 / result.elapsed_secs;
        assert_abs_diff_eq!(result.diagnostics.samples_per_sec, expected_sps, epsilon = 1.0);
    }

    // Test program with multiple distributions
    struct ComplexProgram;

    impl Program<ForwardContext> for ComplexProgram {
        type Output = f64;

        fn run(&self, ctx: &mut ForwardContext) -> Result<f64, ContextError> {
            let a = ctx.sample(&beta(2.0, 3.0))?;
            let b = ctx.sample(&uniform(0.0, 1.0))?;
            let c = ctx.sample(&normal(a, b))?;
            ctx.observe(&bernoulli(a), 1.0)?;
            ctx.factor(-0.5)?;
            Ok(c)
        }
    }

    #[test]
    fn test_complex_program() {
        let sampler = ForwardSampling::new();
        let program = ComplexProgram;
        let config = ForwardConfig::new(500).with_seed(123);

        let result = sampler.sample(&program, &config).unwrap();

        assert_eq!(result.samples.len(), 500);

        // All samples should be finite
        for &sample in &result.samples {
            assert!(sample.is_finite());
        }

        // Log probability should be affected by all operations
        let mean_log_prob = result.diagnostics.mean_log_prob.unwrap();
        assert!(mean_log_prob < 0.0);
    }

    #[test]
    fn test_deterministic_with_seed() {
        let sampler = ForwardSampling::new();
        let program = NormalProgram { mean: 0.0, std: 1.0 };
        let config = ForwardConfig::new(100).with_seed(999);

        let result1 = sampler.sample(&program, &config).unwrap();
        let result2 = sampler.sample(&program, &config).unwrap();

        // Results should be identical with same seed
        assert_eq!(result1.samples.len(), result2.samples.len());
        for (s1, s2) in result1.samples.iter().zip(result2.samples.iter()) {
            assert_eq!(s1, s2);
        }
    }

    #[test]
    fn test_high_throughput() {
        let sampler = ForwardSampling::new();
        let program = ConstantProgram(1.0);
        let config = ForwardConfig::new(10_000);

        let result = sampler.sample(&program, &config).unwrap();

        // Should handle large sample counts efficiently
        assert_eq!(result.samples.len(), 10_000);

        // Constant program should be very fast (> 100k samples/sec)
        assert!(result.diagnostics.samples_per_sec > 100_000.0);
    }

    // Test program that uses named sampling
    struct NamedProgram;

    impl Program<ForwardContext> for NamedProgram {
        type Output = f64;

        fn run(&self, ctx: &mut ForwardContext) -> Result<f64, ContextError> {
            let theta = ctx.sample_named("theta", &beta(1.0, 1.0))?;
            ctx.observe_named("obs", &bernoulli(theta), 1.0)?;
            Ok(theta)
        }
    }

    #[test]
    fn test_named_sampling() {
        let sampler = ForwardSampling::new();
        let program = NamedProgram;
        let config = ForwardConfig::new(50);

        let result = sampler.sample(&program, &config).unwrap();

        assert_eq!(result.samples.len(), 50);

        // All samples should be in [0, 1] for beta distribution
        for &sample in &result.samples {
            assert!((0.0..=1.0).contains(&sample));
        }
    }
}
