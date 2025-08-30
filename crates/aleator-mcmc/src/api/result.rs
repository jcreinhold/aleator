//! Result types for MCMC sampling.

use aleator_core::{Address, IntoAddress};
use aleator_diagnostics::ChainDiagnostics;
use fxhash::FxHashMap;

/// Result of inference containing samples and metadata.
#[derive(Debug, Clone)]
#[allow(dead_code)] // Legacy result type, replaced by MCMCResult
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
#[allow(dead_code)] // Legacy diagnostics type, replaced by ChainDiagnostics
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

/// Metadata about a parameter in the model.
///
/// Internal type.
#[derive(Debug, Clone)]
pub struct ParameterMetadata {
    /// Distribution type (e.g., "Normal", "Beta", "Bernoulli").
    /// Uses `&'static str` to avoid allocation overhead in hot paths.
    pub distribution_type: &'static str,
    /// Transform type used for unconstrained space (e.g., "identity", "logit", "log").
    /// Uses `&'static str` for consistency and performance.
    pub transform_type: &'static str,
    /// Initial value of the parameter.
    pub initial_value: f64,
}

/// Collection of samples for all parameters in the model.
///
/// Internal type - accessed through methods on `MCMCResult`.
#[derive(Debug, Clone)]
pub struct ParameterSamples {
    /// Map from parameter address to combined samples from all chains.
    pub samples: FxHashMap<Address, Vec<f64>>,
    /// Map from parameter address to per-chain samples.
    pub chains: FxHashMap<Address, Vec<Vec<f64>>>,
    /// Metadata for each parameter.
    pub metadata: FxHashMap<Address, ParameterMetadata>,
}

impl ParameterSamples {
    /// Create a new empty parameter samples collection.
    pub fn new() -> Self {
        Self {
            samples: FxHashMap::default(),
            chains: FxHashMap::default(),
            metadata: FxHashMap::default(),
        }
    }

    /// Get samples for a specific parameter by address.
    ///
    /// This is the most efficient method as it avoids address creation overhead.
    pub fn get_samples_by_address(&self, address: &Address) -> Option<&[f64]> {
        self.samples.get(address).map(Vec::as_slice)
    }

    /// Get samples for a specific parameter using a static address.
    ///
    /// Use this when the parameter name is known at compile time (most common case).
    /// This avoids the 25x overhead of dynamic address creation.
    ///
    /// # Example
    /// ```ignore
    /// let theta_samples = param_samples.get_samples_static("theta");
    /// ```
    pub fn get_samples_static(&self, address: &'static str) -> Option<&[f64]> {
        let addr = address.into_address();
        self.samples.get(&addr).map(Vec::as_slice)
    }

    /// Get samples for a specific parameter (dynamic address creation).
    ///
    /// WARNING: This method creates a dynamic address which is 25x slower than static.
    /// Prefer `get_samples_static` or `get_samples_by_address` when possible.
    pub fn get_samples(&self, address: &str) -> Option<&[f64]> {
        let addr = address.into_address();
        self.samples.get(&addr).map(Vec::as_slice)
    }

    /// Get per-chain samples for a specific parameter by address.
    pub fn get_chain_samples_by_address(&self, address: &Address) -> Option<&[Vec<f64>]> {
        self.chains.get(address).map(Vec::as_slice)
    }

    /// Get per-chain samples for a specific parameter using a static address.
    pub fn get_chain_samples_static(&self, address: &'static str) -> Option<&[Vec<f64>]> {
        let addr = address.into_address();
        self.chains.get(&addr).map(Vec::as_slice)
    }

    /// Get per-chain samples for a specific parameter (dynamic address creation).
    ///
    /// WARNING: This method creates a dynamic address which is 25x slower than static.
    pub fn get_chain_samples(&self, address: &str) -> Option<&[Vec<f64>]> {
        let addr = address.into_address();
        self.chains.get(&addr).map(Vec::as_slice)
    }

    /// Get all parameter addresses.
    pub fn parameter_addresses(&self) -> Vec<&Address> {
        self.samples.keys().collect()
    }

    /// Get metadata for a specific parameter by address.
    pub fn get_metadata_by_address(&self, address: &Address) -> Option<&ParameterMetadata> {
        self.metadata.get(address)
    }

    /// Get metadata for a specific parameter using a static address.
    pub fn get_metadata_static(&self, address: &'static str) -> Option<&ParameterMetadata> {
        let addr = address.into_address();
        self.metadata.get(&addr)
    }

    /// Get metadata for a specific parameter (dynamic address creation).
    ///
    /// WARNING: This method creates a dynamic address which is 25x slower than static.
    pub fn get_metadata(&self, address: &str) -> Option<&ParameterMetadata> {
        let addr = address.into_address();
        self.metadata.get(&addr)
    }
}

impl Default for ParameterSamples {
    fn default() -> Self {
        Self::new()
    }
}

/// Result type for MCMC algorithms containing samples and diagnostics.
/// Result from MCMC sampling.
///
/// Contains samples, chains, and convergence diagnostics.
///
/// # Example
/// ```ignore
/// let result = sampler.sample(&model)?;
///
/// // Access samples
/// let samples = result.samples();
///
/// // Check convergence
/// if result.has_converged() {
///     println!("R-hat: {:.3}", result.r_hat());
/// }
/// ```
#[derive(Debug, Clone)]
pub struct MCMCResult<T> {
    /// Combined samples from all chains (post-warmup) for the primary parameter.
    pub(crate) samples: Vec<T>,
    /// Individual chain samples for diagnostics (primary parameter only).
    pub(crate) chains: Vec<Vec<T>>,
    /// All parameter samples including the primary parameter and others.
    pub(crate) parameter_samples: ParameterSamples,
    /// Convergence and efficiency diagnostics.
    pub(crate) diagnostics: ChainDiagnostics,
}

impl<T> MCMCResult<T> {
    /// Returns all samples from all chains.
    pub fn samples(&self) -> &[T] {
        &self.samples
    }

    /// Returns samples organized by chain.
    pub fn chains(&self) -> &[Vec<T>] {
        &self.chains
    }

    /// Returns the total number of samples.
    pub const fn len(&self) -> usize {
        self.samples.len()
    }

    /// Returns whether the result is empty.
    pub const fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }
}

impl MCMCResult<f64> {
    /// Get samples for a specific parameter by address (most efficient).
    pub fn get_parameter_samples_by_address(&self, address: &Address) -> Option<&[f64]> {
        self.parameter_samples.get_samples_by_address(address)
    }

    /// Get samples for a specific parameter using a static address.
    ///
    /// Use this when the parameter name is known at compile time (most common case).
    /// This avoids the 25x overhead of dynamic address creation.
    ///
    /// # Example
    /// ```ignore
    /// let theta_samples = result.get_parameter_samples_static("theta");
    /// ```
    pub fn get_parameter_samples_static(&self, address: &'static str) -> Option<&[f64]> {
        self.parameter_samples.get_samples_static(address)
    }

    /// Get samples for a specific parameter (dynamic address creation).
    ///
    /// WARNING: This method creates a dynamic address which is 25x slower than static.
    /// Prefer `get_parameter_samples_static` when the address is known at compile time.
    ///
    /// # Arguments
    ///
    /// * `address` - The address of the parameter (e.g., "theta", "mu")
    pub fn get_parameter_samples(&self, address: &str) -> Option<&[f64]> {
        self.parameter_samples.get_samples(address)
    }

    /// Get per-chain samples for a specific parameter by address (most efficient).
    pub fn get_parameter_chain_samples_by_address(&self, address: &Address) -> Option<&[Vec<f64>]> {
        self.parameter_samples.get_chain_samples_by_address(address)
    }

    /// Get per-chain samples for a specific parameter using a static address.
    pub fn get_parameter_chain_samples_static(&self, address: &'static str) -> Option<&[Vec<f64>]> {
        self.parameter_samples.get_chain_samples_static(address)
    }

    /// Get per-chain samples for a specific parameter (dynamic address creation).
    ///
    /// WARNING: This method creates a dynamic address which is 25x slower than static.
    pub fn get_parameter_chain_samples(&self, address: &str) -> Option<&[Vec<f64>]> {
        self.parameter_samples.get_chain_samples(address)
    }

    /// Get all parameter addresses in the model.
    pub fn parameter_addresses(&self) -> Vec<&Address> {
        self.parameter_samples.parameter_addresses()
    }

    /// Get metadata for a specific parameter by address (most efficient).
    pub fn get_parameter_metadata_by_address(&self, address: &Address) -> Option<&ParameterMetadata> {
        self.parameter_samples.get_metadata_by_address(address)
    }

    /// Get metadata for a specific parameter using a static address.
    pub fn get_parameter_metadata_static(&self, address: &'static str) -> Option<&ParameterMetadata> {
        self.parameter_samples.get_metadata_static(address)
    }

    /// Get metadata for a specific parameter (dynamic address creation).
    ///
    /// WARNING: This method creates a dynamic address which is 25x slower than static.
    pub fn get_parameter_metadata(&self, address: &str) -> Option<&ParameterMetadata> {
        self.parameter_samples.get_metadata(address)
    }

    /// Get all parameter samples as a map.
    pub const fn all_parameter_samples(&self) -> &FxHashMap<Address, Vec<f64>> {
        &self.parameter_samples.samples
    }

    // Diagnostic accessors

    /// Returns R-hat convergence diagnostic.
    ///
    /// Values near 1.0 indicate convergence.
    pub const fn r_hat(&self) -> f64 {
        self.diagnostics.r_hat
    }

    /// Returns effective sample size.
    pub const fn ess(&self) -> f64 {
        self.diagnostics.ess
    }

    /// Returns effective sample size per second.
    pub const fn ess_per_second(&self) -> f64 {
        self.diagnostics.ess_per_second
    }

    /// Returns acceptance rate.
    pub const fn acceptance_rate(&self) -> f64 {
        self.diagnostics.acceptance_rate
    }

    /// Returns number of divergences.
    pub const fn divergences(&self) -> usize {
        self.diagnostics.divergences
    }

    /// Checks if chains have converged.
    ///
    /// Returns true if R-hat < 1.01 and ESS > 100.
    pub fn has_converged(&self) -> bool {
        self.diagnostics.has_converged()
    }
}
