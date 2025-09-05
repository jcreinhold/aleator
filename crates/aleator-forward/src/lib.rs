//! Forward sampling using the mathematical foundation framework.
//!
//! This crate implements prior sampling (forward sampling from the generative model)
//! using the mathematically rigorous R/I/P/G framework from `aleator-model`.
//!
//! ## Mathematical Correspondence
//!
//! Forward sampling generates samples from the prior distribution P(R, ∅) where:
//! - R: Persistent randomness mapping (varies across samples)
//! - I: Empty intervention set (factual world)
//! - P: Prior probability (no conditioning)
//! - G: No gradients needed for forward sampling
//!
//! ## Design Principles
//!
//! This crate leverages the `ExecutionContext` from `aleator-model` directly,
//! providing a thin wrapper focused solely on the forward sampling algorithm.
//! This ensures mathematical consistency across all inference methods.

pub mod config;
pub mod error;
pub mod result;

pub use config::ForwardConfig;
pub use error::ForwardError;
pub use result::{ForwardDiagnostics, ForwardResult};

use aleator_model::{Context, ExecutionContext, Program};
use error::ProgramExecutionError;
use std::time::Instant;
use tracing::{debug, info};

/// Run forward sampling on a probabilistic program.
///
/// Design rationale: Forward sampling specifically uses `StandardContext`
/// (Float = f64) for numerical stability. This is a deliberate choice -
/// forward sampling is typically used for prior predictive checks where
/// f64 precision is preferred. For memory-constrained scenarios, users
/// can implement custom sampling with `CompactContext` (Float = f32).
///
/// # Errors
///
/// Returns `ForwardError::ProgramExecution` if the program fails during execution,
/// wrapping the underlying context error.
///
/// # Example
///
/// ```rust,ignore
/// use aleator_forward::{forward, ForwardConfig};
/// use aleator_model::{StandardContext, Context, Program, ContextError};
/// use aleator_distributions::distribution::normal;
///
/// struct MyModel;
///
/// impl Program<f64> for MyModel {
///     type Output = f64;
///
///     fn run<C: Context<Float = f64>>(&self, ctx: &mut C) -> Result<f64, ContextError> {
///         // Now distributions are generic - Normal<f64> matches Context<Float = f64>
///         let dist = Normal::new(0.0_f64, 1.0_f64);
///         let mu = ctx.sample_named("mu", &dist)?;
///
///         let obs_dist = Normal::new(mu, 0.5);
///         let x = ctx.sample_named("x", &obs_dist)?;
///
///         Ok(x)
///     }
/// }
///
/// let result = forward(MyModel, ForwardConfig::default())?;
/// println!("Generated {} samples", result.samples.len());
/// ```
#[allow(clippy::needless_pass_by_value)]
pub fn forward<T, P>(program: P, config: ForwardConfig) -> Result<ForwardResult<T>, ForwardError>
where
    T: Clone,
    P: Program<Output = T>,
{
    if config.num_samples == 0 {
        return Ok(ForwardResult {
            samples: vec![],
            elapsed_secs: 0.0,
            effective_samples: 0,
            diagnostics: ForwardDiagnostics::default(),
        });
    }

    info!(num_samples = config.num_samples, "Starting forward sampling");

    let start_time = Instant::now();
    let mut samples = Vec::with_capacity(config.num_samples);
    let mut log_probs = Vec::with_capacity(config.num_samples);

    // Use deterministic seeding if provided
    let base_seed = config.seed.unwrap_or_else(|| fastrand::u64(..));

    // Main sampling loop
    for i in 0..config.num_samples {
        // Create fresh context for each sample with deterministic seed
        // Mathematical correspondence: σ₀ = (∅, ∅, 0, NoGradients)
        let mut ctx = ExecutionContext::with_seed(base_seed.wrapping_add(i as u64));

        // Execute program
        let result = program.run(&mut ctx).map_err(|e| {
            ForwardError::ProgramExecution(ProgramExecutionError {
                context: "Failed to run forward sampling",
                source: Box::new(e),
            })
        })?;

        // Extract final value and log probability
        let log_prob = ctx.log_probability();
        samples.push(result.clone());
        log_probs.push(log_prob);

        // Log progress for first few samples and milestones
        if i < 5 || (i > 0 && i % 1000 == 0) {
            debug!(sample = i, log_prob = log_prob, "Forward sample");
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
        samples_per_sec = diagnostics.samples_per_sec,
        mean_log_prob = ?mean_log_prob,
        "Forward sampling completed"
    );

    Ok(ForwardResult {
        samples,
        elapsed_secs: duration.as_secs_f64(),
        effective_samples: config.num_samples,
        diagnostics,
    })
}

/// Convenience function for simple forward sampling without configuration.
///
/// # Errors
///
/// Returns `ForwardError` if the program fails during execution or if
/// the internal sampling logic fails to produce exactly one sample.
pub fn sample_prior<T, P>(program: P) -> Result<T, ForwardError>
where
    T: Clone,
    P: Program<Output = T>,
{
    let result = forward(
        program,
        ForwardConfig {
            num_samples: 1,
            ..Default::default()
        },
    )?;

    result.samples.into_iter().next().ok_or_else(|| {
        ForwardError::Configuration("Internal error: forward() with num_samples=1 returned no samples".to_string())
    })
}

/// Prelude with common imports for forward sampling.
pub mod prelude {
    pub use crate::{ForwardConfig, ForwardError, ForwardResult, forward, sample_prior};
    pub use aleator_model::{
        Context,
        ContextError,
        ExecutionContext,
        Interventional, // For counterfactual capabilities
        Program,
    };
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
    use aleator_model::{Context, ContextError};

    // Since forward() always uses StandardContext with Float = f64,
    // test programs can assume this constraint. However, the Program trait
    // doesn't allow adding such constraints, so we use a workaround.

    // Test with f64 distributions (since forward uses StandardContext)
    struct SimpleProgram;

    impl Program for SimpleProgram {
        type Output = f64;

        fn run<C: Context>(&self, ctx: &mut C) -> Result<f64, ContextError> {
            // Now we can use f64 distributions since we know Float = f64
            use aleator_distributions::distribution::normal;
            let dist = normal(1.0_f64, 0.1_f64);
            ctx.sample(&dist)
        }
    }

    #[test]
    fn test_simple_forward_sampling_generic() {
        let result = forward(
            SimpleProgram,
            ForwardConfig {
                num_samples: 500,
                seed: Some(42),
            },
        )
        .unwrap();

        assert_eq!(result.samples.len(), 500);
        assert!(result.diagnostics.mean_log_prob.is_some());

        // SimpleProgram samples from Normal(1.0, 0.1), so mean should be close to 1.0
        let mean: f64 = result.samples.iter().sum::<f64>() / result.samples.len() as f64;
        assert!((mean - 1.0).abs() < 0.05, "Mean {mean} should be close to 1.0");

        // All samples should be within reasonable range
        for &sample in &result.samples {
            assert!((sample - 1.0).abs() < 0.5, "Sample {sample} too far from mean");
        }
    }

    // Test that properly matches float types
    struct TypedProgram;

    impl Program for TypedProgram {
        type Output = f64;

        fn run<C: Context>(&self, ctx: &mut C) -> Result<f64, ContextError> {
            // Now we can use f64 distributions since we know Float = f64
            use aleator_distributions::distribution::uniform;
            let dist = uniform(2.5_f64, 3.5_f64);
            ctx.sample(&dist)
        }
    }

    #[test]
    fn test_typed_program() {
        let result = forward(
            TypedProgram,
            ForwardConfig {
                num_samples: 1000,
                seed: Some(123),
            },
        )
        .unwrap();

        assert_eq!(result.samples.len(), 1000);

        // TypedProgram samples from Uniform(2.5, 3.5), so mean should be close to 3.0
        let mean: f64 = result.samples.iter().sum::<f64>() / result.samples.len() as f64;
        assert!((mean - 3.0).abs() < 0.1, "Mean {mean} should be close to 3.0");

        // All samples should be in [2.5, 3.5]
        for &sample in &result.samples {
            assert!((2.5..=3.5).contains(&sample), "Sample {sample} not in [2.5, 3.5]");
        }
    }

    #[test]
    fn test_sample_prior_convenience() {
        let sample = sample_prior(TypedProgram).unwrap();
        assert!(sample.is_finite());
    }

    #[test]
    fn test_zero_samples() {
        let result = forward(
            SimpleProgram,
            ForwardConfig {
                num_samples: 0,
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(result.samples.len(), 0);
        assert_eq!(result.effective_samples, 0);
        assert!(result.diagnostics.mean_log_prob.is_none());
    }
}
