//! Configuration for forward sampling.

/// Configuration for forward sampling algorithm.
#[derive(Debug, Clone)]
pub struct ForwardSamplingConfig {
    /// Number of samples to generate.
    pub num_samples: usize,
    /// Random seed for reproducibility.
    pub seed: Option<u64>,
}

impl ForwardSamplingConfig {
    /// Create new configuration with specified number of samples.
    pub const fn new(num_samples: usize) -> Self {
        Self {
            num_samples,
            seed: None,
        }
    }

    /// Set the random seed.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }
}

impl Default for ForwardSamplingConfig {
    fn default() -> Self {
        Self {
            num_samples: 1000,
            seed: None,
        }
    }
}
