//! Forward sampling implementation for probabilistic programs.

#![allow(clippy::arithmetic_side_effects)]

use super::{InferenceConfig, InferenceDiagnostics, InferenceError, InferenceResult, Program};
use crate::context::Context;
use aleator_core::backend::ComputationBackend;
use rand::SeedableRng;
use rand::rngs::StdRng;
use std::marker::PhantomData;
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
/// use aleator::{normal, Context};
/// use aleator_core::backend::SimpleBackend;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let sampler = ForwardSampling::<SimpleBackend>::new();
/// let config = InferenceConfig::new(1000);
///
/// let result = sampler.sample(&|ctx: &mut Context<SimpleBackend>| {
///     let x = ctx.sample("x", &normal(0.0, 1.0))?;
///     Ok(x)
/// }, &config)?;
///
/// println!("Mean: {:.3}",
///     result.samples.iter().sum::<f64>() / result.samples.len() as f64);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct ForwardSampling<B: ComputationBackend> {
    _phantom: PhantomData<B>,
}

impl<B: ComputationBackend + Clone> ForwardSampling<B> {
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
        P: Program<B>,
        P::Output: Clone,
    {
        config.validate()?;

        let mut samples = Vec::with_capacity(config.num_samples);
        let mut total_log_prob = B::from_f64(0.0);
        let start_time = Instant::now();

        // Set up RNG
        let mut rng = if let Some(seed) = config.seed {
            StdRng::seed_from_u64(seed)
        } else {
            StdRng::from_rng(&mut rand::rng())
        };

        for _ in 0..config.num_samples {
            let mut ctx = Context::<B>::with_rng(StdRng::from_rng(&mut rng));
            let output = program.call(&mut ctx)?;
            let trace = ctx.trace()?;
            let log_prob = trace.total_log_prob();

            total_log_prob = total_log_prob + log_prob;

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
                        B::to_f64(&total_log_prob) / (len as f64)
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

impl<B: ComputationBackend + Clone> Default for ForwardSampling<B> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::Context;
    use crate::{beta, normal};
    use aleator_core::backend::SimpleBackend;

    #[test]
    fn test_forward_sampling_basic() -> Result<(), Box<dyn std::error::Error>> {
        let sampler = ForwardSampling::<SimpleBackend>::new();
        let config = InferenceConfig::new(100);

        let result = sampler.sample(
            &|ctx: &mut Context<SimpleBackend>| {
                let x = ctx.sample("x", &normal(0.0, 1.0))?;
                Ok(SimpleBackend::to_f64(&x))
            },
            &config,
        )?;

        assert_eq!(result.samples.len(), 100);
        assert!(result.elapsed_secs > 0.0);
        assert_eq!(result.effective_samples, 100);

        // Check that samples are reasonable (should be roughly normal(0,1))
        #[allow(clippy::cast_precision_loss)]
        let mean: f64 = result.samples.iter().sum::<f64>() / result.samples.len() as f64;
        assert!(mean.abs() < 0.5); // Should be close to 0

        Ok(())
    }

    #[test]
    fn test_forward_sampling_with_seed() -> Result<(), Box<dyn std::error::Error>> {
        let sampler = ForwardSampling::<SimpleBackend>::new();
        let config = InferenceConfig::new(10).with_seed(42);

        let result1 = sampler.sample(
            &|ctx: &mut Context<SimpleBackend>| {
                let x = ctx.sample("x", &beta(2.0, 3.0))?;
                Ok(SimpleBackend::to_f64(&x))
            },
            &config,
        )?;

        let result2 = sampler.sample(
            &|ctx: &mut Context<SimpleBackend>| {
                let x = ctx.sample("x", &beta(2.0, 3.0))?;
                Ok(SimpleBackend::to_f64(&x))
            },
            &config,
        )?;

        // Results should be identical with same seed
        assert_eq!(result1.samples, result2.samples);

        Ok(())
    }

    #[test]
    fn test_forward_sampling_diagnostics() -> Result<(), Box<dyn std::error::Error>> {
        let sampler = ForwardSampling::<SimpleBackend>::new();
        let config = InferenceConfig::new(50);

        let result = sampler.sample(
            &|ctx: &mut Context<SimpleBackend>| {
                let x = ctx.sample("x", &normal(1.0, 0.5))?;
                Ok(SimpleBackend::to_f64(&x))
            },
            &config,
        )?;

        assert!(result.diagnostics.mean_log_prob.is_some());
        let mean_log_prob = result.diagnostics.mean_log_prob.unwrap();
        assert!(mean_log_prob.is_finite());

        Ok(())
    }
}
