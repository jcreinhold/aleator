//! Configuration for Metropolis-Hastings MCMC algorithm.

use crate::metropolis_hastings::error::InferenceError;

/// Configuration for Metropolis-Hastings MCMC algorithm.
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

    /// Sets the number of samples.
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
    pub const fn init_method(mut self, method: InitMethod) -> Self {
        self.init_method = method;
        self
    }

    /// Sets the random seed.
    #[must_use]
    pub const fn seed(mut self, seed: Option<u64>) -> Self {
        self.seed = seed;
        self
    }

    /// Disables convergence diagnostics computation.
    #[must_use]
    pub const fn no_diagnostics(mut self) -> Self {
        self.compute_diagnostics = false;
        self
    }

    /// Validates the configuration.
    ///
    /// # Errors
    ///
    /// Returns an error if the configuration is invalid.
    pub fn validate(&self) -> Result<(), InferenceError> {
        if self.chains == 0 {
            return Err(InferenceError::Configuration("chains must be > 0".into()));
        }
        if self.samples == 0 {
            return Err(InferenceError::Configuration("samples must be > 0".into()));
        }
        if self.thin == 0 {
            return Err(InferenceError::Configuration("thin must be > 0".into()));
        }
        Ok(())
    }
}

/// Initialization method for MCMC chains.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InitMethod {
    /// Sample initial values from the prior.
    FromPrior,
    /// Use a fixed value for all chains.
    Fixed(i32), // Simplified for now
    /// Initialize with values dispersed around a center point.
    Dispersed {
        /// Center value.
        center: i32,
        /// Scale of dispersion.
        scale: i32,
    },
}
