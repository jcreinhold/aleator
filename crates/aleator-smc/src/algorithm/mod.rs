//! Core Sequential Monte Carlo algorithm implementations
//!
//! This module provides two complementary SMC implementations:
//! - **Batch SMC**: Processes all observations at once for offline inference
//! - **Streaming SMC**: Processes observations one at a time for online inference

pub mod batch;
pub mod streaming;

// Re-export the main types for backward compatibility
pub use batch::SMC;
pub use streaming::StreamingSMC;

#[cfg(test)]
mod tests {
    #![allow(clippy::trivially_copy_pass_by_ref)]
    #![allow(clippy::expect_used)]
    use super::*;
    use crate::api::config::SMCConfig;
    use crate::engine::context::SMCContext;
    use aleator_core::{Context, ContextError, auto, distributions::normal};

    #[test]
    fn test_smc_basic() {
        // Simple state-space model
        fn model(ctx: &mut SMCContext, obs: &f64, prev_state: Option<&f64>, _t: usize) -> Result<f64, ContextError> {
            // Proper sequential state-space model using previous particle value
            let state = match prev_state {
                None => {
                    // Initial state at t=0: sample from prior
                    ctx.sample("state", &normal(0.0, 1.0))?
                }
                Some(&prev) => {
                    // State evolution at t>0: condition on previous state
                    // This is a simple random walk: x_t = x_{t-1} + noise
                    // Use the SAME address as initialization for trace replay to work
                    ctx.sample("state", &normal(prev, 0.1))?
                }
            };

            // Observe current state with measurement noise (unique per time step)
            ctx.observe(auto(), &normal(state, 0.1), *obs)?;
            Ok(state)
        }

        let observations = vec![0.5, 0.8, 1.0];
        let config = SMCConfig::new(100).seed(42);
        let smc = SMC::new();

        let result = smc
            .run(model, &observations, &config)
            .expect("SMC run should succeed in test");

        assert_eq!(result.particles.len(), 100);
        assert_eq!(result.num_observations, 3);

        assert!(
            result.log_marginal_likelihood.is_finite(),
            "Log marginal likelihood is not finite: {}",
            result.log_marginal_likelihood
        );
    }

    #[test]
    fn test_streaming_smc() {
        // Same model as above
        fn model(ctx: &mut SMCContext, obs: &f64, prev_state: Option<&f64>, _t: usize) -> Result<f64, ContextError> {
            let state = match prev_state {
                None => ctx.sample("state", &normal(0.0, 1.0))?,
                Some(&prev) => ctx.sample("state", &normal(prev, 0.1))?,
            };
            ctx.observe(auto(), &normal(state, 0.1), *obs)?;
            Ok(state)
        }

        let observations = [0.5, 0.8, 1.0];
        let config = SMCConfig::new(100).seed(42);
        let mut streaming = StreamingSMC::new(config).expect("Streaming SMC creation should succeed");

        let mut _total_log_ml = 0.0;
        let mut _resampling_count = 0;

        // Process observations one at a time
        for (i, obs) in observations.iter().enumerate() {
            let step = streaming.step(model, obs).expect("Streaming step should succeed");

            assert_eq!(step.time, i);
            assert_eq!(step.particles.len(), 100);
            assert!(step.log_likelihood_increment.is_finite());
            assert!(step.ess_before_resampling > 0.0);

            _total_log_ml += step.log_likelihood_increment;
            if step.resampled {
                _resampling_count += 1;
            }
        }

        // Get final state
        let final_state = streaming.current_state();
        assert_eq!(final_state.particles.len(), 100);
        assert_eq!(final_state.num_observations, 3);

        // The accumulated log marginal likelihood should match
        assert!(
            (final_state.log_marginal_likelihood - streaming.log_marginal_likelihood).abs() < 1e-10,
            "Log marginal likelihoods don't match: {} vs {}",
            final_state.log_marginal_likelihood,
            streaming.log_marginal_likelihood
        );
    }
}
