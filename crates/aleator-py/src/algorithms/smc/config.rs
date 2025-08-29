//! SMC configuration types for Python bindings.
//!
//! This module provides configuration options for Sequential Monte Carlo algorithms,
//! including particle count, resampling strategies, and convergence criteria.

use aleator::smc::{ResamplingMethod, SMCConfig as RustConfig};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Resampling method for SMC.
///
/// Different resampling strategies have different performance characteristics:
/// - Systematic: O(N) time, low variance, deterministic given weights
/// - Multinomial: O(N log N) time, higher variance, fully random
/// - Stratified: O(N) time, moderate variance, partially random
/// - Residual: O(N) time, lowest variance, deterministic + random
#[pyclass(name = "ResamplingMethod")]
#[derive(Clone, Copy)]
pub enum PyResamplingMethod {
    /// Systematic resampling (default) - low variance, O(N)
    Systematic,
    /// Multinomial resampling - simple but high variance, O(N log N)
    Multinomial,
    /// Stratified resampling - moderate variance, O(N)
    Stratified,
    /// Residual resampling - lowest variance, O(N)
    Residual,
}

impl From<PyResamplingMethod> for ResamplingMethod {
    fn from(method: PyResamplingMethod) -> Self {
        match method {
            PyResamplingMethod::Systematic => Self::Systematic,
            PyResamplingMethod::Multinomial => Self::Multinomial,
            PyResamplingMethod::Stratified => Self::Stratified,
            PyResamplingMethod::Residual => Self::Residual,
        }
    }
}

/// SMC configuration.
///
/// This class configures Sequential Monte Carlo algorithms with various options
/// for particle count, resampling, and convergence.
///
/// # Examples
///
/// ```python
/// import aleator
///
/// # Basic configuration with 1000 particles
/// config = aleator.SMCConfig(num_particles=1000)
///
/// # Advanced configuration
/// config = aleator.SMCConfig(
///     num_particles=5000,
///     resampling_method=aleator.ResamplingMethod.Systematic,
///     ess_threshold=0.5,
///     seed=42
/// )
/// ```
#[pyclass(name = "SMCConfig")]
#[derive(Clone)]
pub struct PySMCConfig {
    pub inner: RustConfig,
}

#[pymethods]
impl PySMCConfig {
    /// Create a new SMC configuration.
    ///
    /// Args:
    ///     `num_particles`: Number of particles (default: 1000)
    ///     `resampling_method`: Resampling strategy (default: Systematic)
    ///     `ess_threshold`: ESS threshold for resampling (default: 0.5)
    ///     seed: Random seed for reproducibility (optional)
    ///
    /// Returns:
    ///     SMC configuration object
    ///
    /// Raises:
    ///     `ValueError`: If parameters are invalid
    #[new]
    #[pyo3(signature = (num_particles=None, resampling_method=None, ess_threshold=None, seed=None))]
    pub fn new(
        num_particles: Option<usize>,
        resampling_method: Option<PyResamplingMethod>,
        ess_threshold: Option<f64>,
        seed: Option<u64>,
    ) -> PyResult<Self> {
        let mut config = RustConfig::default();

        if let Some(n) = num_particles {
            if n == 0 {
                return Err(PyValueError::new_err("num_particles must be positive"));
            }
            config = config.particles(n);
        }

        if let Some(method) = resampling_method {
            config = config.resampling_strategy(method.into());
        }

        if let Some(threshold) = ess_threshold {
            if !(0.0..=1.0).contains(&threshold) {
                return Err(PyValueError::new_err("ess_threshold must be between 0 and 1"));
            }
            config = config.resampling_threshold(threshold);
        }

        if let Some(s) = seed {
            config = config.seed(s);
        }

        Ok(Self { inner: config })
    }

    /// Set number of particles.
    ///
    /// Args:
    ///     `num_particles`: Number of particles
    ///
    /// Returns:
    ///     Updated configuration (for method chaining)
    pub fn set_num_particles(mut slf: PyRefMut<'_, Self>, num_particles: usize) -> PyResult<PyRefMut<'_, Self>> {
        if num_particles == 0 {
            return Err(PyValueError::new_err("num_particles must be positive"));
        }
        slf.inner = slf.inner.clone().particles(num_particles);
        Ok(slf)
    }

    /// Set resampling method.
    ///
    /// Args:
    ///     method: Resampling strategy
    ///
    /// Returns:
    ///     Updated configuration (for method chaining)
    pub fn set_resampling_method(mut slf: PyRefMut<'_, Self>, method: PyResamplingMethod) -> PyRefMut<'_, Self> {
        slf.inner = slf.inner.clone().resampling_strategy(method.into());
        slf
    }

    /// Set ESS threshold for resampling.
    ///
    /// Args:
    ///     threshold: ESS threshold (0 to 1)
    ///
    /// Returns:
    ///     Updated configuration (for method chaining)
    pub fn set_ess_threshold(mut slf: PyRefMut<'_, Self>, threshold: f64) -> PyResult<PyRefMut<'_, Self>> {
        if !(0.0..=1.0).contains(&threshold) {
            return Err(PyValueError::new_err("ess_threshold must be between 0 and 1"));
        }
        slf.inner = slf.inner.clone().resampling_threshold(threshold);
        Ok(slf)
    }

    /// Set random seed.
    ///
    /// Args:
    ///     seed: Random seed
    ///
    /// Returns:
    ///     Updated configuration (for method chaining)
    pub fn set_seed(mut slf: PyRefMut<'_, Self>, seed: u64) -> PyRefMut<'_, Self> {
        slf.inner = slf.inner.clone().seed(seed);
        slf
    }

    /// Create a default configuration.
    ///
    /// Returns:
    ///     Default SMC configuration with 1000 particles
    #[staticmethod]
    pub fn create_default() -> Self {
        Self {
            inner: RustConfig::default(),
        }
    }

    // Getters for configuration values

    /// Get number of particles.
    #[getter]
    fn num_particles(&self) -> usize {
        self.inner.particles
    }

    /// Get ESS threshold.
    #[getter]
    fn ess_threshold(&self) -> f64 {
        self.inner.resampling_threshold
    }

    /// Get random seed if set.
    #[getter]
    fn seed(&self) -> Option<u64> {
        self.inner.seed
    }

    fn __repr__(&self) -> String {
        format!(
            "SMCConfig(num_particles={}, ess_threshold={:.2}, seed={:?})",
            self.inner.particles, self.inner.resampling_threshold, self.inner.seed
        )
    }
}
