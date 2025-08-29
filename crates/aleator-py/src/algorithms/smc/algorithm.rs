//! SMC algorithm implementation for Python.
//!
//! This module provides the main Sequential Monte Carlo algorithm with
//! support for various resampling strategies and adaptive resampling.

use crate::algorithms::smc::config::PySMCConfig;
use crate::algorithms::smc::functions::{create_observe_function, create_sample_function};
use crate::algorithms::smc::result::PySMCResult;
use aleator::ContextError;
use aleator::smc::SMC as RustSMC;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::sync::{Arc, Mutex};

/// Sequential Monte Carlo (SMC) sampler.
///
/// SMC, also known as particle filtering, is a powerful Monte Carlo method
/// for sequential Bayesian inference. It maintains a population of weighted
/// particles that approximate the posterior distribution.
///
/// # Mathematical Foundation
///
/// SMC approximates the posterior distribution p(x|y) using N weighted particles:
/// ```text
/// p(x|y) ≈ Σᵢ wᵢ δ(x - xᵢ)
/// ```
///
/// where wᵢ are normalized weights and δ is the Dirac delta function.
///
/// # Examples
///
/// ```python
/// import aleator
///
/// # Create SMC sampler
/// smc = aleator.SMC()
///
/// # Define a state-space model
/// def model(ctx, obs, prev_state, idx):
///     # Initial state or transition
///     if prev_state is None:
///         state = ctx.sample("state", aleator.normal(0, 1))
///     else:
///         state = ctx.sample("state", aleator.normal(prev_state, 0.1))
///
///     # Observation model
///     ctx.observe(f"obs_{idx}", aleator.normal(state, 0.1), obs)
///
///     return state
///
/// # Run inference
/// observations = [0.5, 0.8, 1.0, 1.2]
/// config = aleator.SMCConfig(num_particles=1000)
/// result = smc.run(model, observations, config)
///
/// print(f"Posterior mean: {result.mean}")
/// print(f"ESS: {result.ess}")
/// ```
#[pyclass(name = "SMC")]
pub struct PySMC {
    inner: Arc<Mutex<RustSMC>>,
}

#[pymethods]
impl PySMC {
    /// Create a new SMC sampler.
    ///
    /// Returns:
    ///     New SMC sampler instance
    #[new]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(RustSMC::new())),
        }
    }

    /// Run SMC inference.
    ///
    /// This method runs the SMC algorithm with the specified model and configuration.
    /// The algorithm maintains a population of weighted particles that approximate
    /// the posterior distribution.
    ///
    /// Args:
    ///     program: Model function that takes (context, observation, `prev_state`, index) and returns a value
    ///              `prev_state` is None for the first observation, otherwise the previous particle value
    ///     observations: List of observations to process sequentially
    ///     config: SMC configuration with number of particles, resampling options, etc.
    ///
    /// Returns:
    ///     `SMCResult` containing weighted particles and diagnostics
    ///
    /// Raises:
    ///     `RuntimeError`: If SMC execution fails
    ///     `ValueError`: If configuration is invalid
    ///
    /// # Algorithm Steps
    ///
    /// 1. Initialize N particles from the prior
    /// 2. For each observation:
    ///    - Update weights based on likelihood
    ///    - Compute effective sample size (ESS)
    ///    - Resample if ESS falls below threshold
    /// 3. Return final weighted particle population
    #[allow(clippy::needless_pass_by_value)]
    pub fn run(
        &self,
        py: Python<'_>,
        program: PyObject,
        observations: Vec<f64>,
        config: &PySMCConfig,
    ) -> PyResult<PySMCResult> {
        let smc = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Failed to lock SMC sampler"))?;

        let smc_clone = (*smc).clone();
        drop(smc);

        // Run SMC using the callback function pattern
        let result = py.allow_threads(|| {
            smc_clone.run(
                |ctx: &mut aleator::smc::SMCContext,
                 obs: &f64,
                 prev_state: Option<&f64>,
                 idx: usize|
                 -> Result<f64, ContextError> {
                    Python::with_gil(|py| {
                        // Create function closures that capture the context pointer
                        let sample_fn = create_sample_function(py, std::ptr::from_mut(ctx))?;
                        let observe_fn = create_observe_function(py, std::ptr::from_mut(ctx))?;

                        // Convert prev_state to Python object
                        let prev_state_py = match prev_state {
                            Some(s) => (*s).into_pyobject(py).map_or_else(|_| py.None(), Into::into),
                            None => py.None(),
                        };

                        // Call model with functions and additional SMC parameters
                        // For SMC, we pass: (sample, observe, observation, prev_state, index)
                        let result = program.call1(py, (sample_fn, observe_fn, *obs, prev_state_py, idx))?;
                        let value: f64 = result.extract(py)?;

                        Ok(value)
                    })
                    .map_err(|e: PyErr| {
                        Python::with_gil(|py| e.print(py));
                        ContextError::Custom("Python program execution failed".to_string())
                    })
                },
                &observations,
                &config.inner,
            )
        });

        result
            .map(|r| PySMCResult::from_rust_result(&r))
            .map_err(|e| PyRuntimeError::new_err(format!("SMC execution failed: {e}")))
    }

    /// Run SMC inference with multiple independent runs.
    ///
    /// This method runs SMC multiple times with different random seeds to assess
    /// convergence and obtain more robust estimates.
    ///
    /// Args:
    ///     program: Model function that takes (context, observation, `prev_state`, index)
    ///     observations: List of observations to process
    ///     config: SMC configuration
    ///     `num_runs`: Number of independent SMC runs
    ///
    /// Returns:
    ///     List of `SMCResult` objects, one for each run
    ///
    /// # Use Cases
    ///
    /// - Assessing convergence by comparing results across runs
    /// - Obtaining confidence intervals through multiple runs
    /// - Detecting multimodality in the posterior
    #[allow(clippy::needless_pass_by_value)]
    pub fn run_multiple(
        &self,
        py: Python<'_>,
        program: PyObject,
        observations: Vec<f64>,
        config: &PySMCConfig,
        num_runs: usize,
    ) -> PyResult<Vec<PySMCResult>> {
        if num_runs == 0 {
            return Err(PyValueError::new_err("num_runs must be positive"));
        }

        let mut results = Vec::with_capacity(num_runs);

        for run_idx in 0..num_runs {
            // Update seed for each run
            let mut run_config = config.inner.clone();
            if let Some(base_seed) = config.inner.seed {
                run_config = run_config.seed(base_seed.saturating_add(run_idx as u64));
            } else {
                // Use run index as seed if no base seed provided
                run_config = run_config.seed(run_idx as u64);
            }

            let run_py_config = PySMCConfig { inner: run_config };
            results.push(self.run(py, program.clone_ref(py), observations.clone(), &run_py_config)?);
        }

        Ok(results)
    }

    fn __repr__(&self) -> String {
        "SMC()".to_string()
    }
}

impl Default for PySMC {
    fn default() -> Self {
        Self::new()
    }
}
