//! Primary inference entry point.
//!
//! This module provides the thin, user-facing interface for MCMC sampling.
//! All complexity is hidden behind a single function call.

use aleator_model::ContextError;

use super::{MCMCConfig, MCMCError, MCMCResult};
use crate::api::sampler::MCMCSampler;
use crate::sampling::{MCMCContext, MetropolisHastings};

/// Run MCMC inference on a probabilistic model.
///
/// This is the single entry point for all MCMC sampling. Pass a model and
/// configuration to get posterior samples with convergence diagnostics.
///
/// # Example
/// ```rust,ignore
/// use aleator_mcmc::{mcmc, MCMCConfig};
///
/// let model = |ctx: &mut MCMCContext| -> Result<(), ContextError> {
///     let p = ctx.sample(&beta(1.0, 1.0))?;
///     ctx.observe(&bernoulli(p), 1.0)?;
///     Ok(())
/// };
///
/// // Use default configuration
/// let result = mcmc(model, MCMCConfig::default())?;
///
/// // Or customize configuration
/// let config = MCMCConfig::new()
///     .with_samples(50_000)
///     .with_chains(8);
/// let result = mcmc(model, config)?;
///
/// // Access results by parameter position
/// let posterior = result.parameter_at(0);
/// ```
///
/// # Errors
///
/// Returns `MCMCError` if:
/// - The sampler fails to initialize (invalid step size)
/// - The model execution fails during sampling
/// - Convergence diagnostics cannot be computed
pub fn mcmc<F>(model: F, config: MCMCConfig) -> Result<MCMCResult, MCMCError>
where
    F: Fn(&mut MCMCContext) -> Result<(), ContextError> + Send + Sync,
{
    let step_size = config.step_size().unwrap_or(1.0);
    let sampler = MetropolisHastings::new(step_size)?;
    sampler.sample(model, config)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::arithmetic_side_effects)]
    #![allow(clippy::expect_used)]
    #![allow(clippy::indexing_slicing)]
    #![allow(clippy::panic)]
    #![allow(clippy::unwrap_used)]

    use super::*;
    use aleator_distributions::distribution::{bernoulli, beta, normal};
    use aleator_model::Context;

    /// Helper function to create a simple beta-bernoulli model.
    ///
    /// # Mathematical Model
    /// Prior: p ~ Beta(α, β)
    /// Likelihood: x ~ Bernoulli(p)
    /// Posterior: p | x ~ Beta(α + Σx, β + n - Σx)
    fn beta_bernoulli_model(
        alpha: f64,
        beta_param: f64,
        observations: Vec<f64>,
    ) -> impl Fn(&mut MCMCContext) -> Result<(), ContextError> {
        move |ctx: &mut MCMCContext| -> Result<(), ContextError> {
            // Sample from prior
            let p = ctx.sample(&beta(alpha, beta_param))?;

            // Observe data
            for &obs in &observations {
                ctx.observe(&bernoulli(p), obs)?;
            }

            Ok(())
        }
    }

    /// Test basic MCMC inference with default configuration.
    #[test]
    fn test_mcmc_default_config() {
        // Create a simple model
        let model = beta_bernoulli_model(1.0, 1.0, vec![1.0, 0.0, 1.0]);

        // Run with default configuration
        let result = mcmc(model, MCMCConfig::default());

        // Should succeed
        assert!(result.is_ok());

        let result = result.unwrap();

        // Check result structure
        assert_eq!(result.num_parameters(), 1); // only one parameter (p)

        // Get posterior samples for p
        let posterior = result.parameter_at(0).expect("Should have parameter 0");

        // With Beta(1,1) prior and observations [1, 0, 1]:
        // Posterior is Beta(1 + 2, 1 + 1) = Beta(3, 2)
        // Mean = 3/(3+2) = 0.6
        let mean: f64 = posterior.iter().sum::<f64>() / posterior.len() as f64;
        assert!((mean - 0.6).abs() < 0.1, "Expected mean near 0.6, got {mean}");
    }

    /// Test MCMC with custom configuration.
    #[test]
    fn test_mcmc_custom_config() {
        let model = beta_bernoulli_model(2.0, 2.0, vec![1.0]);

        // Custom configuration
        let config = MCMCConfig::new()
            .with_chains(2)
            .with_samples(100)
            .with_warmup(50)
            .with_step_size(0.5)
            .with_seed(Some(42));

        let result = mcmc(model, config);
        assert!(result.is_ok());

        let result = result.unwrap();
        assert_eq!(result.num_parameters(), 1);
        // Check that we got samples
        let samples = result.parameter_at(0).expect("Should have parameter 0");
        assert!(!samples.is_empty());
    }

    /// Test that mcmc properly handles invalid step size.
    #[test]
    fn test_mcmc_invalid_step_size() {
        let model = |_ctx: &mut MCMCContext| Ok(());

        // Negative step size should cause error
        let config = MCMCConfig::new().with_step_size(-1.0);
        let result = mcmc(model, config);

        assert!(result.is_err());
        // The actual error is Configuration, not InvalidStepSize
        if let Err(MCMCError::Configuration(msg)) = result {
            assert!(msg.contains("Step size") || msg.contains("step size"));
        } else {
            panic!("Expected Configuration error, got {result:?}");
        }

        // Test with NaN step size
        let config = MCMCConfig::new().with_step_size(f64::NAN);
        let result = mcmc(model, config);
        assert!(result.is_err());

        // Test with infinite step size
        let config = MCMCConfig::new().with_step_size(f64::INFINITY);
        let result = mcmc(model, config);
        assert!(result.is_err());
    }

    /// Test that mcmc properly handles model errors.
    #[test]
    fn test_mcmc_model_error() {
        // Model that always fails
        let failing_model = |_ctx: &mut MCMCContext| -> Result<(), ContextError> {
            Err(ContextError::Custom("Model failure".to_string()))
        };

        let config = MCMCConfig::new().with_chains(1).with_samples(10);
        let result = mcmc(failing_model, config);

        // Should propagate the model error
        assert!(result.is_err());
    }

    /// Test configuration validation.
    ///
    /// Note: The current implementation doesn't validate config in the sample method.
    /// This test verifies that the `validate()` method itself works correctly.
    #[test]
    fn test_mcmc_config_validation() {
        // Test that MCMCConfig::validate() catches invalid configurations
        let config = MCMCConfig {
            chains: 0,
            ..Default::default()
        };

        let validation_result = config.validate();
        assert!(validation_result.is_err());
        if let Err(MCMCError::Configuration(msg)) = validation_result {
            assert!(msg.contains("chains"));
        } else {
            panic!("Expected Configuration error");
        }

        // Test invalid samples
        let config = MCMCConfig {
            samples: 0,
            ..Default::default()
        };

        let validation_result = config.validate();
        assert!(validation_result.is_err());
        if let Err(MCMCError::Configuration(msg)) = validation_result {
            assert!(msg.contains("samples"));
        } else {
            panic!("Expected Configuration error for samples");
        }
    }

    /// Test reproducibility with seed.
    #[test]
    fn test_mcmc_reproducibility() {
        let model = |ctx: &mut MCMCContext| -> Result<(), ContextError> {
            ctx.sample(&normal(0.0, 1.0))?;
            Ok(())
        };

        let config = MCMCConfig::new()
            .with_chains(1)
            .with_samples(100)
            .with_seed(Some(12345));

        // Run twice with same seed
        let result1 = mcmc(model, config.clone()).unwrap();
        let result2 = mcmc(model, config).unwrap();

        // Results should be identical
        let samples1 = result1.parameter_at(0).expect("Should have parameter 0");
        let samples2 = result2.parameter_at(0).expect("Should have parameter 0");

        // Check first few samples are identical
        let check_count = samples1.len().min(samples2.len()).min(10);
        for i in 0..check_count {
            assert!(
                (samples1[i] - samples2[i]).abs() < f64::EPSILON,
                "Sample {} differs: {} vs {}",
                i,
                samples1[i],
                samples2[i]
            );
        }
    }

    /// Test that default step size is used when not specified.
    #[test]
    fn test_mcmc_default_step_size() {
        let model = |ctx: &mut MCMCContext| -> Result<(), ContextError> {
            ctx.sample(&normal(0.0, 1.0))?;
            Ok(())
        };

        // Config without explicit step size
        let config = MCMCConfig::new().with_chains(1).with_samples(50);

        // Should use default step size of 1.0
        let result = mcmc(model, config);
        assert!(result.is_ok());
    }

    /// Test mathematical correctness with known posterior.
    ///
    /// # Mathematical Verification
    /// For Beta(α, β) prior with n Bernoulli observations:
    /// - Prior: p ~ Beta(α, β)
    /// - Data: x₁, ..., xₙ ~ Bernoulli(p)
    /// - Posterior: p | x ~ Beta(α + Σxᵢ, β + n - Σxᵢ)
    ///
    /// With α = β = 1 (uniform prior) and observations [1, 1, 0, 1]:
    /// - Σxᵢ = 3, n = 4
    /// - Posterior: Beta(1 + 3, 1 + 1) = Beta(4, 2)
    /// - Mean = 4/(4+2) = 2/3 ≈ 0.667
    /// - Variance = (4×2)/((4+2)²×(4+2+1)) = 8/252 ≈ 0.032
    #[test]
    fn test_mcmc_mathematical_correctness() {
        let observations = vec![1.0, 1.0, 0.0, 1.0];
        let model = beta_bernoulli_model(1.0, 1.0, observations);

        // Use more samples for better accuracy
        let config = MCMCConfig::new()
            .with_chains(4)
            .with_samples(5000)
            .with_warmup(1000)
            .with_seed(Some(99999));

        let result = mcmc(model, config).unwrap();
        let posterior = result.parameter_at(0).expect("Should have parameter 0");

        // Check against analytical posterior Beta(4, 2)
        let expected_mean = 4.0 / 6.0; // ≈ 0.667
        let expected_var = (4.0 * 2.0) / ((6.0 * 6.0) * 7.0); // ≈ 0.032

        // Compute actual statistics
        let actual_mean: f64 = posterior.iter().sum::<f64>() / posterior.len() as f64;
        let actual_var: f64 = posterior.iter().map(|x| (x - actual_mean).powi(2)).sum::<f64>() / posterior.len() as f64;

        // Per testing conventions: 2% tolerance for mean, 10% for variance
        assert!(
            (actual_mean - expected_mean).abs() / expected_mean < 0.02,
            "Mean outside 2% tolerance: expected {expected_mean:.4}, got {actual_mean:.4}"
        );

        assert!(
            (actual_var - expected_var).abs() / expected_var < 0.10,
            "Variance outside 10% tolerance: expected {expected_var:.4}, got {actual_var:.4}"
        );
    }

    /// Test thread safety of the model function.
    #[test]
    fn test_mcmc_thread_safety() {
        // Create a model that uses Send + Sync
        let shared_data = [1.0, 0.0];

        let model = move |ctx: &mut MCMCContext| -> Result<(), ContextError> {
            let p = ctx.sample(&beta(1.0, 1.0))?;
            for &obs in &shared_data {
                ctx.observe(&bernoulli(p), obs)?;
            }
            Ok(())
        };

        // Run with multiple chains (requires Send + Sync)
        let config = MCMCConfig::new().with_chains(2).with_samples(50);
        let result = mcmc(model, config);

        assert!(result.is_ok());
    }
}
