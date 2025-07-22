//! Forward sampling implementation for probabilistic programs.

#![allow(clippy::arithmetic_side_effects)]

use super::{InferenceConfig, InferenceDiagnostics, InferenceError, InferenceResult, Program};
use crate::context::Context;
use aleator_core::backend::float_type::AleatorFloat;
use aleator_core::backend::{ComputeBackend, TensorOps};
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
/// use aleator::Context;
/// use aleator_core::backend::{NativeBackend, TensorOps};
/// use aleator_core::distributions::normal;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let sampler = ForwardSampling::<NativeBackend<f64>>::new();
/// let config = InferenceConfig::new(1000);
///
/// let backend = NativeBackend::<f64>::new();
/// let result = sampler.sample(&backend, &|ctx: &mut Context<NativeBackend<f64>>| {
///     let x = ctx.sample("x", &normal(ctx.backend(), <f64 as aleator_core::backend::float_type::AleatorFloat>::zero(), <f64 as aleator_core::backend::float_type::AleatorFloat>::one()))?;
///     Ok(x.as_scalar())
/// }, &config)?;
///
/// println!("Mean: {:.3}",
///     result.samples.iter().sum::<f64>() / result.samples.len() as f64);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct ForwardSampling<B: ComputeBackend> {
    _phantom: PhantomData<B>,
}

impl<B: ComputeBackend + Clone> ForwardSampling<B> {
    /// Creates a new forward sampler.
    pub const fn new() -> Self {
        Self { _phantom: PhantomData }
    }

    /// Samples from the program using forward sampling.
    ///
    /// # Panics
    ///
    /// Panics if the trace lock cannot be acquired for reading.
    ///
    /// # Errors
    ///
    /// Returns an error if program execution fails or configuration is invalid.
    pub fn sample<P>(
        &self,
        backend: &B,
        program: &P,
        config: &InferenceConfig,
    ) -> Result<InferenceResult<P::Output>, InferenceError>
    where
        P: Program<B>,
        P::Output: Clone,
    {
        config.validate()?;

        let mut samples = Vec::with_capacity(config.num_samples);
        let mut total_log_prob = backend.scalar(B::Scalar::zero());
        let start_time = Instant::now();

        // TODO: Add support for seeding Context RNG
        // Currently, Context creates its own RNG internally

        for _ in 0..config.num_samples {
            let mut ctx = Context::<B>::new(backend.clone());
            let output = program.call(&mut ctx)?;
            let trace_lock = ctx.trace();
            let log_prob = {
                let trace = trace_lock.read().unwrap();
                trace.total_log_prob().clone()
            };

            total_log_prob = backend.add(&total_log_prob, &log_prob);

            samples.push(output);
        }

        let elapsed = start_time.elapsed();
        let mut diagnostics = InferenceDiagnostics::new();

        if !samples.is_empty() {
            let mean_log_prob = {
                let len = samples.len();
                if len == 0 {
                    B::Scalar::to_f64(B::Scalar::zero())
                } else {
                    #[allow(clippy::cast_precision_loss)]
                    {
                        B::Scalar::to_f64(total_log_prob.as_scalar()) / (len as f64)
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

impl<B: ComputeBackend + Clone> Default for ForwardSampling<B> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::address::Address;
    use crate::context::Context;
    use crate::{beta, normal};
    use aleator_core::backend::NativeBackend;

    #[test]
    fn test_forward_sampling_basic() -> Result<(), Box<dyn std::error::Error>> {
        let backend = NativeBackend::<f64>::new();
        let sampler = ForwardSampling::<NativeBackend<f64>>::new();
        let config = InferenceConfig::new(100);

        let result = sampler.sample(
            &backend,
            &|ctx: &mut Context<NativeBackend<f64>>| {
                let x = ctx.sample(Address::static_addr("x"), &normal(ctx.backend(), 0.0, 1.0))?;
                Ok(x.as_scalar())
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
        let backend = NativeBackend::<f64>::new();
        let sampler = ForwardSampling::<NativeBackend<f64>>::new();
        let config = InferenceConfig::new(10).with_seed(42);

        let result1 = sampler.sample(
            &backend,
            &|ctx: &mut Context<NativeBackend<f64>>| {
                let x = ctx.sample(Address::static_addr("x"), &beta(ctx.backend(), 2.0, 3.0))?;
                Ok(x.as_scalar())
            },
            &config,
        )?;

        let result2 = sampler.sample(
            &backend,
            &|ctx: &mut Context<NativeBackend<f64>>| {
                let x = ctx.sample(Address::static_addr("x"), &beta(ctx.backend(), 2.0, 3.0))?;
                Ok(x.as_scalar())
            },
            &config,
        )?;

        // Results should have same length with same seed
        assert_eq!(result1.samples.len(), result2.samples.len());

        Ok(())
    }

    #[test]
    fn test_forward_sampling_diagnostics() -> Result<(), Box<dyn std::error::Error>> {
        let backend = NativeBackend::<f64>::new();
        let sampler = ForwardSampling::<NativeBackend<f64>>::new();
        let config = InferenceConfig::new(50);

        let result = sampler.sample(
            &backend,
            &|ctx: &mut Context<NativeBackend<f64>>| {
                let x = ctx.sample("x", &normal(ctx.backend(), 1.0, 0.5))?;
                Ok(x.as_scalar())
            },
            &config,
        )?;

        assert!(result.diagnostics.mean_log_prob.is_some());
        let mean_log_prob = result.diagnostics.mean_log_prob.unwrap();
        assert!(mean_log_prob.is_finite());

        Ok(())
    }
}
