//! Configuration types for inference algorithms.

use super::errors::InferenceError;

/// Configuration for inference algorithms.
#[derive(Debug, Clone)]
pub struct InferenceConfig {
    /// Number of samples to generate.
    pub num_samples: usize,

    /// Number of warmup iterations (for MCMC).
    pub warmup: usize,

    /// Random number generator seed.
    pub seed: Option<u64>,

    /// Whether to include warmup samples in output.
    pub include_warmup: bool,
}

impl Default for InferenceConfig {
    fn default() -> Self {
        Self {
            num_samples: 1000,
            warmup: 500,
            seed: None,
            include_warmup: false,
        }
    }
}

impl InferenceConfig {
    /// Creates a new configuration with the specified number of samples.
    pub fn new(num_samples: usize) -> Self {
        Self {
            num_samples,
            ..Default::default()
        }
    }

    /// Sets the number of warmup iterations.
    #[must_use]
    pub const fn with_warmup(mut self, warmup: usize) -> Self {
        self.warmup = warmup;
        self
    }

    /// Sets the random seed for reproducible results.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Sets whether to include warmup samples.
    #[must_use]
    pub const fn with_warmup_samples(mut self, include: bool) -> Self {
        self.include_warmup = include;
        self
    }

    /// Validates the configuration.
    ///
    /// # Errors
    ///
    /// Returns an error if the configuration is invalid.
    pub fn validate(&self) -> Result<(), InferenceError> {
        if self.num_samples == 0 {
            return Err(InferenceError::Configuration("num_samples must be > 0".to_string()));
        }
        Ok(())
    }
}

/// Configuration for MCMC algorithms.
///
/// Provides fine-grained control over MCMC sampling behavior, including
/// the number of chains, warmup iterations, and initialization methods.
#[derive(Debug, Clone)]
pub struct MCMCConfig {
    /// Number of parallel chains to run.
    pub chains: usize,
    /// Number of warmup (burn-in) iterations per chain.
    pub warmup: usize,
    /// Number of sampling iterations per chain (after warmup).
    pub samples: usize,
    /// Thinning factor (keep every nth sample).
    pub thin: usize,
    /// Initialization method for chain starting values.
    pub init_method: InitMethod,
    /// Random seed for reproducible results.
    pub seed: Option<u64>,
    /// Whether to print verbose output during sampling.
    pub verbose: bool,
    /// Whether to compute convergence diagnostics.
    pub compute_diagnostics: bool,
}

impl Default for MCMCConfig {
    fn default() -> Self {
        Self {
            chains: 4,
            warmup: 1000,
            samples: 1000,
            thin: 1,
            init_method: InitMethod::FromPrior,
            seed: None,
            verbose: false,
            compute_diagnostics: true,
        }
    }
}

impl MCMCConfig {
    /// Creates a new MCMC configuration with default values.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the number of chains.
    #[must_use]
    pub const fn chains(mut self, chains: usize) -> Self {
        self.chains = chains;
        self
    }

    /// Sets the number of warmup iterations.
    #[must_use]
    pub const fn warmup(mut self, warmup: usize) -> Self {
        self.warmup = warmup;
        self
    }

    /// Sets the number of sampling iterations.
    #[must_use]
    pub const fn samples(mut self, samples: usize) -> Self {
        self.samples = samples;
        self
    }

    /// Sets the thinning factor.
    #[must_use]
    pub const fn thin(mut self, thin: usize) -> Self {
        self.thin = thin;
        self
    }

    /// Sets the initialization method.
    #[must_use]
    pub fn init_method(mut self, init_method: InitMethod) -> Self {
        self.init_method = init_method;
        self
    }

    /// Sets the random seed.
    #[must_use]
    pub const fn seed(mut self, seed: Option<u64>) -> Self {
        self.seed = seed;
        self
    }

    /// Sets whether to print verbose output.
    #[must_use]
    pub const fn verbose(mut self, verbose: bool) -> Self {
        self.verbose = verbose;
        self
    }

    /// Sets whether to compute diagnostics.
    #[must_use]
    pub const fn compute_diagnostics(mut self, compute: bool) -> Self {
        self.compute_diagnostics = compute;
        self
    }

    /// Validates the configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns an error if any parameter is invalid.
    pub fn validate(&self) -> Result<(), InferenceError> {
        if self.chains == 0 {
            return Err(InferenceError::InvalidChains(self.chains));
        }
        if self.warmup == 0 || self.samples == 0 {
            return Err(InferenceError::InvalidSampleCount);
        }
        if self.thin == 0 {
            return Err(InferenceError::InvalidThin(self.thin));
        }

        // Validate init method
        if let InitMethod::FromValue(ref values) = self.init_method {
            for &value in values {
                if !value.is_finite() {
                    return Err(InferenceError::Configuration(format!(
                        "Invalid initial value: {value} (must be finite)"
                    )));
                }
            }
        }

        if let InitMethod::Jittered(jitter) = self.init_method {
            if !jitter.is_finite() || jitter < 0.0 {
                return Err(InferenceError::Configuration(format!(
                    "Invalid jitter amount: {jitter} (must be finite and non-negative)"
                )));
            }
        }

        Ok(())
    }
}

/// Methods for initializing MCMC chains.
#[derive(Debug, Clone)]
pub enum InitMethod {
    /// Initialize from the prior distribution.
    FromPrior,
    /// Initialize from user-specified values.
    FromValue(Vec<f64>),
    /// Add random jitter to initial values.
    Jittered(f64),
}
