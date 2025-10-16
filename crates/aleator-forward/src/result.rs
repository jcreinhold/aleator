//! Result types for forward sampling.

/// Result of forward sampling containing samples and metadata.
#[derive(Debug, Clone)]
pub struct ForwardSamplingResult<T> {
    /// Collected samples from the program.
    pub samples: Vec<T>,

    /// Elapsed time in seconds.
    pub elapsed_secs: f64,

    /// Number of effective samples (same as `samples.len()` for forward sampling).
    pub effective_samples: usize,

    /// Algorithm-specific diagnostics.
    pub diagnostics: ForwardSamplingDiagnostics,
}

impl<T> ForwardSamplingResult<T> {
    /// Returns the number of samples.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.samples.len()
    }

    /// Returns whether the result is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }
}

/// Diagnostics information for forward sampling.
#[derive(Debug, Clone, Default)]
pub struct ForwardSamplingDiagnostics {
    /// Mean log probability of samples.
    pub mean_log_prob: Option<f64>,

    /// Samples per second achieved.
    pub samples_per_sec: f64,
}
