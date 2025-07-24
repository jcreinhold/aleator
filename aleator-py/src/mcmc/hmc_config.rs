//! HMC configuration for Python bindings

#[cfg(feature = "burn-backend")]
use aleator::inference::mcmc::hmc::HMCConfig as RustHMCConfig;
#[cfg(not(feature = "burn-backend"))]
use pyo3::exceptions::PyRuntimeError;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Configuration for Hamiltonian Monte Carlo sampler.
///
/// HMC uses gradient information to propose efficient moves through
/// parameter space by simulating Hamiltonian dynamics.
///
/// Args:
///     step_size (float, optional): Step size for leapfrog integration. Default: 0.1
///     num_leapfrog_steps (int, optional): Number of leapfrog steps per proposal. Default: 10
///     adapt_mass_matrix (bool, optional): Whether to adapt mass matrix during warmup. Default: True
///     adapt_step_size (bool, optional): Whether to adapt step size during warmup. Default: True
///     target_accept_rate (float, optional): Target acceptance rate for adaptation. Default: 0.65
///     max_energy_divergence (float, optional): Maximum allowed energy divergence. Default: 1000.0
///
/// Example:
///     >>> config = aleator.HMCConfig(step_size=0.05, num_leapfrog_steps=20)
///     >>> config.adapt_step_size = False  # Disable step size adaptation
#[pyclass(name = "HMCConfig")]
#[derive(Clone)]
pub struct PyHMCConfig {
    #[cfg(feature = "burn-backend")]
    pub inner: RustHMCConfig,
    #[cfg(not(feature = "burn-backend"))]
    _placeholder: std::marker::PhantomData<()>,
}

#[cfg(feature = "burn-backend")]
#[pymethods]
impl PyHMCConfig {
    #[new]
    #[pyo3(signature = (
        step_size=0.1,
        num_leapfrog_steps=10,
        adapt_mass_matrix=true,
        adapt_step_size=true,
        target_accept_rate=0.65,
        max_energy_divergence=1000.0
    ))]
    fn new(
        step_size: f64,
        num_leapfrog_steps: usize,
        adapt_mass_matrix: bool,
        adapt_step_size: bool,
        target_accept_rate: f64,
        max_energy_divergence: f64,
    ) -> PyResult<Self> {
        // Validate parameters
        if step_size <= 0.0 || !step_size.is_finite() {
            return Err(PyValueError::new_err("Step size must be positive and finite"));
        }

        if num_leapfrog_steps == 0 {
            return Err(PyValueError::new_err("Number of leapfrog steps must be at least 1"));
        }

        if target_accept_rate <= 0.0 || target_accept_rate >= 1.0 {
            return Err(PyValueError::new_err("Target acceptance rate must be in (0, 1)"));
        }

        if max_energy_divergence <= 0.0 || !max_energy_divergence.is_finite() {
            return Err(PyValueError::new_err(
                "Maximum energy divergence must be positive and finite",
            ));
        }

        let config = RustHMCConfig::new()
            .step_size(step_size)
            .num_leapfrog_steps(num_leapfrog_steps)
            .adapt_mass_matrix(adapt_mass_matrix)
            .adapt_step_size(adapt_step_size)
            .target_accept_rate(target_accept_rate)
            .max_energy_divergence(max_energy_divergence);

        Ok(Self { inner: config })
    }

    /// Get the step size
    #[getter]
    const fn step_size(&self) -> f64 {
        self.inner.step_size
    }

    /// Set the step size
    #[setter]
    fn set_step_size(&mut self, step_size: f64) -> PyResult<()> {
        if step_size <= 0.0 || !step_size.is_finite() {
            return Err(PyValueError::new_err("Step size must be positive and finite"));
        }
        self.inner.step_size = step_size;
        Ok(())
    }

    /// Get the number of leapfrog steps
    #[getter]
    const fn num_leapfrog_steps(&self) -> usize {
        self.inner.num_leapfrog_steps
    }

    /// Set the number of leapfrog steps
    #[setter]
    fn set_num_leapfrog_steps(&mut self, steps: usize) -> PyResult<()> {
        if steps == 0 {
            return Err(PyValueError::new_err("Number of leapfrog steps must be at least 1"));
        }
        self.inner.num_leapfrog_steps = steps;
        Ok(())
    }

    /// Get whether to adapt mass matrix
    #[getter]
    const fn adapt_mass_matrix(&self) -> bool {
        self.inner.adapt_mass_matrix
    }

    /// Set whether to adapt mass matrix
    #[setter]
    const fn set_adapt_mass_matrix(&mut self, adapt: bool) {
        self.inner.adapt_mass_matrix = adapt;
    }

    /// Get whether to adapt step size
    #[getter]
    const fn adapt_step_size(&self) -> bool {
        self.inner.adapt_step_size
    }

    /// Set whether to adapt step size
    #[setter]
    const fn set_adapt_step_size(&mut self, adapt: bool) {
        self.inner.adapt_step_size = adapt;
    }

    /// Get the target acceptance rate
    #[getter]
    const fn target_accept_rate(&self) -> f64 {
        self.inner.target_accept_rate
    }

    /// Set the target acceptance rate
    #[setter]
    fn set_target_accept_rate(&mut self, rate: f64) -> PyResult<()> {
        if rate <= 0.0 || rate >= 1.0 {
            return Err(PyValueError::new_err("Target acceptance rate must be in (0, 1)"));
        }
        self.inner.target_accept_rate = rate;
        Ok(())
    }

    /// Get the maximum energy divergence
    #[getter]
    const fn max_energy_divergence(&self) -> f64 {
        self.inner.max_energy_divergence
    }

    /// Set the maximum energy divergence
    #[setter]
    fn set_max_energy_divergence(&mut self, max_divergence: f64) -> PyResult<()> {
        if max_divergence <= 0.0 || !max_divergence.is_finite() {
            return Err(PyValueError::new_err(
                "Maximum energy divergence must be positive and finite",
            ));
        }
        self.inner.max_energy_divergence = max_divergence;
        Ok(())
    }

    fn __repr__(&self) -> String {
        format!(
            "HMCConfig(step_size={}, num_leapfrog_steps={}, adapt_mass_matrix={}, \
             adapt_step_size={}, target_accept_rate={}, max_energy_divergence={})",
            self.inner.step_size,
            self.inner.num_leapfrog_steps,
            self.inner.adapt_mass_matrix,
            self.inner.adapt_step_size,
            self.inner.target_accept_rate,
            self.inner.max_energy_divergence
        )
    }
}

// When burn-backend is not available, provide a stub implementation
#[cfg(not(feature = "burn-backend"))]
#[pymethods]
impl PyHMCConfig {
    #[new]
    #[pyo3(signature = (
        step_size=0.1,
        num_leapfrog_steps=10,
        adapt_mass_matrix=true,
        adapt_step_size=true,
        target_accept_rate=0.65,
        max_energy_divergence=1000.0
    ))]
    fn new(
        _step_size: f64,
        _num_leapfrog_steps: usize,
        _adapt_mass_matrix: bool,
        _adapt_step_size: bool,
        _target_accept_rate: f64,
        _max_energy_divergence: f64,
    ) -> PyResult<Self> {
        Err(PyRuntimeError::new_err(
            "HMCConfig requires the burn-backend feature. Install with: pip install aleator[burn]",
        ))
    }
}
