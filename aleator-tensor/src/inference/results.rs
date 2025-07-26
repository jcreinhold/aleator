//! Result types for inference algorithms.

use super::diagnostics::ChainDiagnostics;

/// Result of inference containing samples and metadata.
#[derive(Debug, Clone)]
pub struct InferenceResult<T> {
    /// Collected samples from the program.
    pub samples: Vec<T>,

    /// Elapsed time in seconds.
    pub elapsed_secs: f64,

    /// Number of effective samples.
    pub effective_samples: usize,

    /// Algorithm-specific diagnostics.
    pub diagnostics: InferenceDiagnostics,
}

impl<T> InferenceResult<T> {
    /// Returns the number of samples.
    pub const fn len(&self) -> usize {
        self.samples.len()
    }

    /// Returns whether the result is empty.
    pub const fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }
}

/// Diagnostics information for inference algorithms.
#[derive(Debug, Clone, Default)]
pub struct InferenceDiagnostics {
    /// Acceptance rate for MCMC algorithms.
    pub acceptance_rate: Option<f64>,

    /// Mean log probability of samples.
    pub mean_log_prob: Option<f64>,

    /// Algorithm-specific warnings.
    pub warnings: Vec<String>,
}

impl InferenceDiagnostics {
    /// Creates empty diagnostics.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a warning message.
    pub fn add_warning(&mut self, warning: impl Into<String>) {
        self.warnings.push(warning.into());
    }

    /// Returns whether there are any warnings.
    pub const fn has_warnings(&self) -> bool {
        !self.warnings.is_empty()
    }
}

/// Result type for MCMC algorithms containing samples and diagnostics.
#[derive(Debug, Clone)]
pub struct MCMCResult<T> {
    /// Combined samples from all chains (post-warmup).
    pub samples: Vec<T>,
    /// Individual chain samples for diagnostics.
    pub chains: Vec<Vec<T>>,
    /// Convergence and efficiency diagnostics.
    pub diagnostics: ChainDiagnostics,
}

impl<T> MCMCResult<T> {
    /// Returns the total number of samples.
    pub const fn len(&self) -> usize {
        self.samples.len()
    }

    /// Returns whether the result is empty.
    pub const fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }
}
