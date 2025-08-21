//! Configuration for NUTS sampling
//!
//! This module provides a unified configuration structure for NUTS sampling,
//! combining both single-chain and multi-chain parameters.

use crate::trajectory::InitializationStrategy;

/// Unified configuration for NUTS sampling.
///
/// This struct contains all parameters needed for both single-chain
/// and multi-chain NUTS sampling, with sensible defaults based on
/// Hoffman & Gelman (2014) and Stan's implementation.
#[derive(Clone, Debug)]
#[allow(clippy::struct_excessive_bools)]
pub struct NutsConfig {
    // Multi-chain parameters
    /// Number of chains to run
    pub chains: usize,
    /// Whether to run chains sequentially (vs parallel)
    pub sequential: bool,
    /// Random seed for reproducibility
    pub seed: Option<u64>,

    // Sampling parameters
    /// Number of warmup iterations per chain
    pub warmup: usize,
    /// Number of samples to collect per chain (after warmup)
    pub samples: usize,

    // Algorithm parameters
    /// Initial step size for leapfrog integration
    pub initial_step_size: f64,
    /// Whether to use `find_reasonable_step_size` to automatically tune the initial step size
    pub find_reasonable_step_size: bool,
    /// Maximum tree depth (prevents excessive computation)
    pub max_tree_depth: usize,
    /// Target acceptance probability for step size adaptation
    pub target_accept_prob: f64,

    // Mass matrix parameters
    /// Whether to use dense mass matrix (vs diagonal)
    pub use_dense_mass_matrix: bool,
    /// Number of iterations to use diagonal preconditioning
    pub diagonal_preconditioning_iters: usize,

    // Divergence handling
    /// Energy threshold for divergence detection
    pub energy_threshold: f64,
    /// Whether to enable divergence recovery attempts
    pub enable_divergence_recovery: bool,

    // Initialization
    /// Initialization strategy
    pub initialization_strategy: InitializationStrategy,
}

impl Default for NutsConfig {
    fn default() -> Self {
        Self {
            // Multi-chain defaults
            chains: 4,
            sequential: false,
            seed: None,

            // Sampling defaults
            warmup: 1000,
            samples: 1000,

            // Algorithm defaults (based on Stan)
            initial_step_size: 0.1,           // Default to 0.1 which works well for most models
            find_reasonable_step_size: false, // Disabled by default as 0.1 works well
            max_tree_depth: 10,
            target_accept_prob: 0.8, // Optimal for NUTS

            // Mass matrix defaults
            use_dense_mass_matrix: false,
            diagonal_preconditioning_iters: 200,

            // Divergence defaults
            energy_threshold: 1000.0,
            enable_divergence_recovery: true,

            // Initialization default
            initialization_strategy: InitializationStrategy::Simple,
        }
    }
}

impl NutsConfig {
    /// Create a new configuration with specified chain count.
    pub fn new(chains: usize) -> Self {
        Self {
            chains,
            ..Default::default()
        }
    }

    /// Set the number of chains (builder pattern).
    #[must_use]
    pub fn with_chains(mut self, chains: usize) -> Self {
        self.chains = chains;
        self
    }

    /// Set warmup iterations (builder pattern).
    #[must_use]
    pub fn with_warmup(mut self, warmup: usize) -> Self {
        self.warmup = warmup;
        self
    }

    /// Set number of samples (builder pattern).
    #[must_use]
    pub fn with_samples(mut self, samples: usize) -> Self {
        self.samples = samples;
        self
    }

    /// Set initial step size (builder pattern).
    #[must_use]
    pub fn with_step_size(mut self, step_size: f64) -> Self {
        self.initial_step_size = step_size;
        self
    }

    /// Enable automatic step size finding (builder pattern).
    #[must_use]
    pub fn with_find_reasonable_step_size(mut self, enabled: bool) -> Self {
        self.find_reasonable_step_size = enabled;
        self
    }

    /// Set maximum tree depth (builder pattern).
    #[must_use]
    pub fn with_max_tree_depth(mut self, depth: usize) -> Self {
        self.max_tree_depth = depth;
        self
    }

    /// Set target acceptance probability (builder pattern).
    #[must_use]
    pub fn with_target_accept_prob(mut self, prob: f64) -> Self {
        self.target_accept_prob = prob;
        self
    }

    /// Enable dense mass matrix (builder pattern).
    #[must_use]
    pub fn with_dense_mass_matrix(mut self, dense: bool) -> Self {
        self.use_dense_mass_matrix = dense;
        self
    }

    /// Set random seed (builder pattern).
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Set sequential execution (builder pattern).
    #[must_use]
    pub fn with_sequential(mut self, sequential: bool) -> Self {
        self.sequential = sequential;
        self
    }

    /// Validate configuration parameters.
    ///
    /// # Errors
    /// Returns error if any configuration parameter is invalid:
    /// - chains, warmup, samples, or `max_tree_depth` is 0
    /// - `initial_step_size` or `energy_threshold` is not positive
    /// - `target_accept_prob` is not in (0, 1)
    pub fn validate(&self) -> Result<(), String> {
        if self.chains == 0 {
            return Err("chains must be > 0".to_string());
        }
        if self.warmup == 0 {
            return Err("warmup must be > 0".to_string());
        }
        if self.samples == 0 {
            return Err("samples must be > 0".to_string());
        }
        if self.initial_step_size <= 0.0 {
            return Err("initial_step_size must be positive".to_string());
        }
        if self.max_tree_depth == 0 {
            return Err("max_tree_depth must be > 0".to_string());
        }
        if self.target_accept_prob <= 0.0 || self.target_accept_prob >= 1.0 {
            return Err("target_accept_prob must be in (0, 1)".to_string());
        }
        if self.energy_threshold <= 0.0 {
            return Err("energy_threshold must be positive".to_string());
        }
        Ok(())
    }
}
