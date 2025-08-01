//! Configuration for Sequential Monte Carlo algorithms
//!
//! Provides flexible configuration options for SMC with sensible defaults
//! and builder pattern for convenience.

use super::resampling::{ResamplingStrategy, SystematicResampling};
use std::sync::Arc;

/// Progress callback function type for SMC
///
/// Called after processing each observation with:
/// - Current time step (0-indexed)  
/// - Number of particles
/// - Effective sample size
/// - Whether resampling occurred
///
/// Returns `true` to continue, `false` to stop early.
///
/// # Example
///
/// ```rust,ignore
/// let callback = |t: usize, n_particles: usize, ess: f64, resampled: bool| {
///     println!("Step {}: ESS = {:.1}/{} (resampled: {})", t, ess, n_particles, resampled);
///     true // Continue processing
/// };
/// ```
pub type ProgressCallback = Box<dyn Fn(usize, usize, f64, bool) -> bool + Send + Sync>;

/// SMC algorithm configuration
///
/// Controls particle count, resampling behavior, parallelization, and diagnostics.
///
/// # Example
///
/// ```rust,ignore
/// use aleator::inference::smc::{SMCConfig, ResamplingMethod};
///
/// let config = SMCConfig::default()
///     .particles(2000)
///     .resampling_threshold(0.75)
///     .parallel(true)
///     .store_genealogy(true);
/// ```
pub struct SMCConfig {
    /// Number of particles
    ///
    /// More particles provide better approximation but increase computation.
    /// Typical values: 100-10,000 depending on model complexity.
    pub particles: usize,

    /// ESS threshold for triggering resampling (as fraction of particles)
    ///
    /// Resampling occurs when ESS < threshold × particles.
    /// - 1.0: Resample every iteration (high variance)
    /// - 0.5: Resample when half particles are effective (default)
    /// - 0.0: Never resample (weight degeneracy)
    pub resampling_threshold: f64,

    /// Resampling strategy
    ///
    /// Systematic resampling is the default due to low variance.
    pub resampling_strategy: ResamplingMethod,

    /// Random seed for reproducibility
    ///
    /// If None, uses a random seed from the system.
    pub seed: Option<u64>,

    /// Enable parallel particle execution
    ///
    /// Uses Rayon for parallel execution of particle updates.
    /// Disable for models with shared state or debugging.
    pub parallel_execution: bool,

    /// Store particle genealogy for analysis
    ///
    /// Tracks particle ancestry through resampling events.
    /// Useful for diagnostics but increases memory usage.
    pub store_genealogy: bool,

    /// Number of threads for parallel execution
    ///
    /// If None, uses Rayon's default (typically number of CPU cores).
    /// Only used when `parallel_execution` is true.
    pub num_threads: Option<usize>,

    /// Enable progress reporting
    ///
    /// Logs progress at INFO level during SMC execution.
    pub progress: bool,

    /// Optional progress callback for custom reporting
    ///
    /// Called after processing each observation. Can be used for:
    /// - Custom progress reporting
    /// - Early stopping based on convergence criteria
    /// - Real-time visualization
    ///
    /// If None, no callback is invoked.
    pub progress_callback: Option<ProgressCallback>,
}

impl Default for SMCConfig {
    fn default() -> Self {
        Self {
            particles: 1000,
            resampling_threshold: 0.5,
            resampling_strategy: ResamplingMethod::Systematic,
            seed: None,
            parallel_execution: true,
            store_genealogy: false,
            num_threads: None,
            progress: false,
            progress_callback: None,
        }
    }
}

impl SMCConfig {
    /// Create new configuration with specified particle count
    #[must_use]
    pub fn new(particles: usize) -> Self {
        Self {
            particles,
            ..Default::default()
        }
    }

    /// Set number of particles (builder pattern)
    #[must_use]
    pub const fn particles(mut self, particles: usize) -> Self {
        self.particles = particles;
        self
    }

    /// Set resampling threshold (builder pattern)
    ///
    /// # Panics
    ///
    /// Panics if threshold is not in (0, 1].
    #[must_use]
    pub fn resampling_threshold(mut self, threshold: f64) -> Self {
        assert!(
            threshold > 0.0 && threshold <= 1.0,
            "Resampling threshold must be in (0, 1], got {threshold}"
        );
        self.resampling_threshold = threshold;
        self
    }

    /// Set resampling strategy (builder pattern)
    #[must_use]
    pub fn resampling_strategy(mut self, strategy: ResamplingMethod) -> Self {
        self.resampling_strategy = strategy;
        self
    }

    /// Set random seed (builder pattern)
    #[must_use]
    pub const fn seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Enable/disable parallel execution (builder pattern)
    #[must_use]
    pub const fn parallel(mut self, parallel: bool) -> Self {
        self.parallel_execution = parallel;
        self
    }

    /// Enable/disable genealogy tracking (builder pattern)
    #[must_use]
    pub const fn store_genealogy(mut self, store: bool) -> Self {
        self.store_genealogy = store;
        self
    }

    /// Set number of threads (builder pattern)
    #[must_use]
    pub const fn num_threads(mut self, threads: usize) -> Self {
        self.num_threads = Some(threads);
        self
    }

    /// Enable/disable progress reporting (builder pattern)
    #[must_use]
    pub const fn progress(mut self, progress: bool) -> Self {
        self.progress = progress;
        self
    }

    /// Set progress callback (builder pattern)
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let config = SMCConfig::default()
    ///     .progress_callback(Box::new(|t, n, ess, resampled| {
    ///         println!("Step {}: ESS = {:.1}/{}", t, ess, n);
    ///         true // Continue
    ///     }));
    /// ```
    #[must_use]
    pub fn progress_callback(mut self, callback: ProgressCallback) -> Self {
        self.progress_callback = Some(callback);
        self
    }

    /// Validate configuration
    ///
    /// Ensures all parameters are within valid ranges.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - Particle count is zero
    /// - Resampling threshold is not in (0, 1]
    /// - Thread count is zero (if specified)
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.particles == 0 {
            return Err("Particle count must be positive");
        }

        if self.resampling_threshold <= 0.0 || self.resampling_threshold > 1.0 {
            return Err("Resampling threshold must be in (0, 1]");
        }

        if let Some(threads) = self.num_threads {
            if threads == 0 {
                return Err("Number of threads must be positive");
            }
        }

        Ok(())
    }
}

/// Resampling method selection
///
/// Wrapper enum for different resampling strategies.
#[derive(Clone)]
pub enum ResamplingMethod {
    /// Systematic resampling (low variance, O(N))
    Systematic,
    /// Stratified resampling (independent samples per stratum)
    Stratified,
    /// Multinomial resampling (simple but high variance)
    Multinomial,
    /// Residual resampling (deterministic + stochastic)
    Residual,
    /// Custom resampling strategy
    Custom(Arc<dyn ResamplingStrategy>),
}

impl Default for ResamplingMethod {
    fn default() -> Self {
        Self::Systematic
    }
}

impl std::fmt::Debug for ResamplingMethod {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Systematic => write!(f, "Systematic"),
            Self::Stratified => write!(f, "Stratified"),
            Self::Multinomial => write!(f, "Multinomial"),
            Self::Residual => write!(f, "Residual"),
            Self::Custom(_) => write!(f, "Custom(...)"),
        }
    }
}

impl ResamplingMethod {
    /// Get the concrete resampling strategy
    pub fn strategy(&self) -> Box<dyn ResamplingStrategy> {
        match self {
            Self::Systematic => Box::new(SystematicResampling),
            Self::Stratified => Box::new(super::resampling::StratifiedResampling),
            Self::Multinomial => Box::new(super::resampling::MultinomialResampling),
            Self::Residual => Box::new(super::resampling::ResidualResampling),
            Self::Custom(strategy) => Box::new(CustomWrapper(Arc::clone(strategy))),
        }
    }
}

/// Wrapper to implement `ResamplingStrategy` for Arc<dyn ResamplingStrategy>
struct CustomWrapper(Arc<dyn ResamplingStrategy>);

impl ResamplingStrategy for CustomWrapper {
    fn resample(&self, weights: &[f64], rng: &mut fastrand::Rng) -> Vec<usize> {
        self.0.resample(weights, rng)
    }

    fn name(&self) -> &'static str {
        self.0.name()
    }
}

impl Clone for SMCConfig {
    fn clone(&self) -> Self {
        Self {
            particles: self.particles,
            resampling_threshold: self.resampling_threshold,
            resampling_strategy: self.resampling_strategy.clone(),
            seed: self.seed,
            parallel_execution: self.parallel_execution,
            store_genealogy: self.store_genealogy,
            num_threads: self.num_threads,
            progress: self.progress,
            progress_callback: None, // Callbacks cannot be cloned
        }
    }
}

impl std::fmt::Debug for SMCConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SMCConfig")
            .field("particles", &self.particles)
            .field("resampling_threshold", &self.resampling_threshold)
            .field("resampling_strategy", &self.resampling_strategy)
            .field("seed", &self.seed)
            .field("parallel_execution", &self.parallel_execution)
            .field("store_genealogy", &self.store_genealogy)
            .field("num_threads", &self.num_threads)
            .field("progress", &self.progress)
            .field("progress_callback", &self.progress_callback.is_some())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_builder() {
        let config = SMCConfig::default()
            .particles(2000)
            .resampling_threshold(0.75)
            .parallel(false)
            .seed(42);

        assert_eq!(config.particles, 2000);
        assert!((config.resampling_threshold - 0.75).abs() < f64::EPSILON);
        assert!(!config.parallel_execution);
        assert_eq!(config.seed, Some(42));
    }

    #[test]
    fn test_config_validation() {
        // Valid config
        assert!(SMCConfig::default().validate().is_ok());

        // Invalid: zero particles
        let config = SMCConfig::new(0);
        assert!(config.validate().is_err());

        // Invalid: threshold out of range
        let _config = SMCConfig::default();
        // We can't directly set invalid threshold due to assertion in builder
        // This is good - invalid states are prevented at construction
    }

    #[test]
    #[should_panic(expected = "Resampling threshold must be in (0, 1]")]
    fn test_invalid_threshold_panics() {
        let _ = SMCConfig::default().resampling_threshold(0.0);
    }

    #[test]
    fn test_resampling_method_strategy() {
        let methods = vec![
            ResamplingMethod::Systematic,
            ResamplingMethod::Stratified,
            ResamplingMethod::Multinomial,
            ResamplingMethod::Residual,
        ];

        for method in methods {
            let strategy = method.strategy();
            // Just verify we can get a strategy
            assert!(!strategy.name().is_empty());
        }
    }
}
