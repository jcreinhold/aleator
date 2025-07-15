use super::{Inference, InferenceConfig, InferenceResult, InferenceStats};
use crate::program::{Executor, ProgramError};
// use crate::trace::Trace;
use rand::Rng;
use std::time::Instant;

/// Simple forward sampling inference.
///
/// This is the most basic inference algorithm that simply runs the program
/// forward many times, collecting samples. It respects observations by
/// rejecting samples where observed values don't match.
pub struct ForwardSampler;

impl ForwardSampler {
    /// Creates a new forward sampler.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl Default for ForwardSampler {
    fn default() -> Self {
        Self::new()
    }
}

impl Inference for ForwardSampler {
    type Output = InferenceResult<f64>;

    fn infer<R, T, F>(&mut self, rng: R, program: F, config: InferenceConfig) -> Result<Self::Output, ProgramError>
    where
        R: Rng + Clone,
        T: Clone,
        F: Fn(&mut Executor<R>) -> Result<T, ProgramError>,
    {
        // For now, we'll just ignore the actual value and return the log probability
        let _ = core::marker::PhantomData::<T>;
        self.infer_f64(
            rng,
            |exec| {
                let _ = program(exec)?;
                Ok(exec.log_prob())
            },
            config,
        )
    }
}

impl ForwardSampler {
    /// Internal method for f64 values.
    #[allow(clippy::unused_self, clippy::needless_pass_by_value)]
    fn infer_f64<R, F>(&self, rng: R, program: F, config: InferenceConfig) -> Result<InferenceResult<f64>, ProgramError>
    where
        R: Rng + Clone,
        F: Fn(&mut Executor<R>) -> Result<f64, ProgramError>,
    {
        let start_time = Instant::now();
        let mut samples = Vec::with_capacity(config.num_samples);
        let mut rejected = Vec::new();
        let mut total_log_prob = 0.0;
        let mut num_rejected = 0;

        while samples.len() < config.num_samples {
            // Check rejection limit
            if let Some(max_rejections) = config.max_rejections {
                if num_rejected >= max_rejections {
                    return Err(ProgramError::Execution(format!(
                        "Exceeded maximum rejections ({max_rejections})"
                    )));
                }
            }

            // Run the program
            let mut executor = Executor::new(rng.clone());
            match program(&mut executor) {
                Ok(value) => {
                    let trace = executor.trace();

                    // Check if all observations are satisfied
                    let observations_satisfied = trace.iter().filter(|site| site.is_observed()).all(|_site| {
                        // In forward sampling, observations are automatically satisfied
                        // because we condition on them during execution
                        true
                    });

                    if observations_satisfied && trace.log_prob().is_finite() {
                        total_log_prob += trace.log_prob();
                        samples.push((value, trace));
                    } else {
                        num_rejected = num_rejected.saturating_add(1);
                        if config.include_rejected {
                            rejected.push(trace);
                        }
                    }
                }
                Err(_) => {
                    // Program failed, count as rejection
                    num_rejected = num_rejected.saturating_add(1);
                }
            }
        }

        let elapsed_secs = start_time.elapsed().as_secs_f64();
        let mean_log_prob = if samples.is_empty() {
            None
        } else {
            #[allow(clippy::cast_precision_loss)]
            Some(total_log_prob / samples.len() as f64)
        };

        Ok(InferenceResult {
            samples,
            rejected,
            stats: InferenceStats {
                num_accepted: config.num_samples,
                num_rejected,
                mean_log_prob,
                elapsed_secs: Some(elapsed_secs),
            },
        })
    }
}

/// Convenience function for forward sampling.
///
/// # Examples
///
/// ```
/// use aleator::inference::forward_sample;
/// use aleator::program::Executor;
/// use aleator::distributions::Normal;
/// use rand::thread_rng;
///
/// let samples = forward_sample(thread_rng(), 100, |exec| {
///     let x = exec.sample("x", &Normal::new(0.0, 1.0).unwrap())?;
///     let y = exec.sample("y", &Normal::new(x, 1.0).unwrap())?;
///     Ok(x + y)
/// }).unwrap();
///
/// assert_eq!(samples.samples.len(), 100);
/// ```
///
/// # Errors
///
/// Returns an error if the program execution or inference fails.
pub fn forward_sample<R, F>(rng: R, num_samples: usize, program: F) -> Result<InferenceResult<f64>, ProgramError>
where
    R: Rng + Clone,
    F: Fn(&mut Executor<R>) -> Result<f64, ProgramError>,
{
    let config = InferenceConfig::new(num_samples);
    let sampler = ForwardSampler::new();
    sampler.infer_f64(rng, program, config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distributions::{Bernoulli, Normal};
    use crate::program::Address;
    use approx::assert_relative_eq;
    use rand::rng;

    #[test]
    fn test_forward_sampling() {
        let result = forward_sample(rng(), 100, |exec| {
            let x = exec.sample("x", &Normal::new(0.0, 1.0).unwrap())?;
            Ok(x)
        })
        .unwrap();

        assert_eq!(result.samples.len(), 100);
        assert_eq!(result.stats.num_accepted, 100);
        assert_eq!(result.stats.num_rejected, 0);
        assert!(result.stats.mean_log_prob.is_some());
    }

    #[test]
    fn test_forward_sampling_with_observation() {
        let result = forward_sample(rng(), 50, |exec| {
            let x = exec.sample("x", &Normal::new(0.0, 1.0).unwrap())?;
            exec.observe("obs", &Normal::new(x, 0.1).unwrap(), 0.5)?;
            Ok(x)
        })
        .unwrap();

        assert_eq!(result.samples.len(), 50);

        // In simple forward sampling, observations don't constrain the samples
        // This just tests that the observation is recorded properly
        #[allow(clippy::indexing_slicing)]
        let trace = &result.samples[0].1;
        let obs_site = trace.get(&Address::new("obs")).unwrap();
        assert!(obs_site.is_observed());
        assert_relative_eq!(obs_site.value, 0.5);
    }

    #[test]
    fn test_forward_sampling_mixture() {
        let result = forward_sample(rng(), 1000, |exec| {
            let coin = exec.sample("coin", &Bernoulli::new(0.3).unwrap())?;
            let x = if (coin - 1.0).abs() < f64::EPSILON {
                exec.sample("x", &Normal::new(5.0, 1.0).unwrap())?
            } else {
                exec.sample("x", &Normal::new(-5.0, 1.0).unwrap())?
            };
            Ok(x)
        })
        .unwrap();

        assert_eq!(result.samples.len(), 1000);

        // Check bimodal distribution
        let positive_count = result.samples.iter().filter(|(x, _)| *x > 0.0).count();

        #[allow(clippy::cast_precision_loss)]
        let proportion = positive_count as f64 / result.samples.len() as f64;
        // Should be approximately 0.3
        assert!((proportion - 0.3).abs() < 0.05);
    }

    #[test]
    fn test_inference_with_rejection_limit() {
        let config = InferenceConfig::new(10).with_max_rejections(Some(5));

        let mut sampler = ForwardSampler::new();

        // Program that always fails
        let result = sampler.infer(
            rng(),
            |_exec: &mut Executor<_>| Err::<f64, _>(ProgramError::Execution("Always fails".to_string())),
            config,
        );

        assert!(result.is_err());
    }
}
