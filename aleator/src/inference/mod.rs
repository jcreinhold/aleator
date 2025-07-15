//! Inference algorithms for probabilistic programs.
//!
//! This module provides the infrastructure for running inference
//! on probabilistic programs, starting with simple forward sampling.

mod diagnostics;
mod forward;
mod mcmc;
mod metropolis;

pub use diagnostics::{ChainDiagnostics, DiagnosticsError};
pub use forward::{ForwardSampler, forward_sample};
pub use mcmc::{InitMethod, MCMCConfig, MCMCError, MCMCKernel};
pub use metropolis::{MetropolisHastings, MetropolisHastingsKernel};

use crate::program::{Executor, ProgramError};
use crate::trace::Trace;
use rand::Rng;

/// Trait for inference algorithms.
///
/// All inference algorithms must implement this trait to provide
/// a consistent interface for running inference on programs.
pub trait Inference {
    /// The type of output produced by the inference algorithm.
    type Output;

    /// Runs inference on a program.
    ///
    /// # Errors
    ///
    /// Returns an error if inference fails.
    fn infer<R, T, F>(&mut self, rng: R, program: F, config: InferenceConfig) -> Result<Self::Output, ProgramError>
    where
        R: Rng + Clone,
        T: Clone,
        F: Fn(&mut Executor<R>) -> Result<T, ProgramError>;
}

/// Configuration for inference algorithms.
#[derive(Debug, Clone, Copy)]
pub struct InferenceConfig {
    /// Number of samples to generate.
    pub num_samples: usize,

    /// Whether to include rejected samples in output.
    pub include_rejected: bool,

    /// Maximum number of rejections before giving up.
    pub max_rejections: Option<usize>,
}

impl Default for InferenceConfig {
    fn default() -> Self {
        Self {
            num_samples: 1000,
            include_rejected: false,
            max_rejections: Some(10000),
        }
    }
}

impl InferenceConfig {
    /// Creates a new inference configuration.
    #[must_use]
    pub fn new(num_samples: usize) -> Self {
        Self {
            num_samples,
            ..Default::default()
        }
    }

    /// Sets whether to include rejected samples.
    #[must_use]
    pub const fn with_rejected(mut self, include: bool) -> Self {
        self.include_rejected = include;
        self
    }

    /// Sets the maximum number of rejections.
    #[must_use]
    pub const fn with_max_rejections(mut self, max: Option<usize>) -> Self {
        self.max_rejections = max;
        self
    }
}

/// Result of an inference run.
#[derive(Debug, Clone)]
pub struct InferenceResult<T> {
    /// Successful samples and their traces.
    pub samples: Vec<(T, Trace)>,

    /// Rejected traces (if configured to include).
    pub rejected: Vec<Trace>,

    /// Statistics about the inference run.
    pub stats: InferenceStats,
}

/// Statistics about an inference run.
#[derive(Debug, Clone, Default)]
pub struct InferenceStats {
    /// Number of successful samples.
    pub num_accepted: usize,

    /// Number of rejected samples.
    pub num_rejected: usize,

    /// Average log probability of accepted samples.
    pub mean_log_prob: Option<f64>,

    /// Time taken for inference (in seconds).
    pub elapsed_secs: Option<f64>,
}

impl InferenceStats {
    /// Computes the acceptance rate.
    #[must_use]
    pub fn acceptance_rate(&self) -> f64 {
        #[allow(clippy::arithmetic_side_effects)]
        let total = self.num_accepted + self.num_rejected;
        if total == 0 {
            0.0
        } else {
            #[allow(clippy::cast_precision_loss)]
            let result = self.num_accepted as f64 / total as f64;
            result
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_inference_config() {
        let config = InferenceConfig::new(100)
            .with_rejected(true)
            .with_max_rejections(Some(1000));

        assert_eq!(config.num_samples, 100);
        assert!(config.include_rejected);
        assert_eq!(config.max_rejections, Some(1000));
    }

    #[test]
    fn test_inference_stats() {
        let stats = InferenceStats {
            num_accepted: 800,
            num_rejected: 200,
            mean_log_prob: Some(-2.5),
            elapsed_secs: Some(1.5),
        };

        assert_relative_eq!(stats.acceptance_rate(), 0.8);
    }
}
