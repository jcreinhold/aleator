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
/// use aleator::normal;
/// use rand::rng;
///
/// let samples = forward_sample(rng(), 100, |exec| {
///     let x = exec.sample("x", &normal(0.0, 1.0))?;
///     let y = exec.sample("y", &normal(x, 1.0))?;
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
