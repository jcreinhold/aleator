//! NUTS sampler implementation for Python.

use super::config::PyNUTSConfig;
use super::result::PyNUTSResults;
use crate::error::nuts_error_to_pyerr;
use aleator::autodiff::NUTSAutodiffAdapter;
use aleator::linalg::ParameterVector;
use aleator::nuts::{NutsConfig, NutsSampler};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyType;

/// NUTS sampler for Python.
#[pyclass(name = "NUTS")]
pub struct PyNUTS {
    /// Number of parameters
    num_params: usize,
    /// Lazy program for execution
    program: crate::lazy_program::LazyProgram,
    /// Configuration
    config: PyNUTSConfig,
}

#[pymethods]
impl PyNUTS {
    /// Get the number of parameters.
    #[getter]
    fn num_params(&self) -> usize {
        self.num_params
    }

    /// Create a NUTS sampler from a lazy program.
    ///
    /// This is the new approach using lazy distributions that properly
    /// handles dependent parameters.
    ///
    /// Args:
    ///     lazy_program: A PyLazyProgram created from Python model
    ///     config: NUTS configuration (optional)
    ///
    /// Returns:
    ///     NUTS sampler configured with the lazy program
    #[classmethod]
    #[pyo3(signature = (lazy_program, config=None))]
    fn from_lazy_program(
        _cls: &Bound<'_, PyType>,
        lazy_program: &crate::lazy_program::PyLazyProgram,
        config: Option<PyNUTSConfig>,
    ) -> PyResult<Self> {
        // Use provided config or defaults
        let config = config.unwrap_or(PyNUTSConfig {
            target_accept_prob: 0.8,
            max_tree_depth: 10,
            step_size: None,
            adapt_steps: 1000,
            diagonal_mass: true,
        });

        // Get the Rust program
        let program = lazy_program.get_program();
        let num_params = program.num_params();

        if num_params == 0 {
            return Err(PyValueError::new_err("Model has no parameters to sample"));
        }

        Ok(Self {
            num_params,
            program,
            config,
        })
    }

    /// Run NUTS sampling.
    ///
    /// Args:
    ///     warmup: Number of warmup iterations
    ///     samples: Number of samples to draw after warmup
    ///     initial: Initial parameter values (optional)
    ///
    /// Returns:
    ///     NUTSResults with samples and diagnostics
    #[pyo3(signature = (warmup, samples, initial=None))]
    fn sample(
        &self,
        py: Python<'_>,
        warmup: usize,
        samples: usize,
        initial: Option<Vec<f64>>,
    ) -> PyResult<PyNUTSResults> {
        // Convert Python config to Rust config
        let nuts_config = NutsConfig {
            target_accept_prob: self.config.target_accept_prob,
            max_tree_depth: self.config.max_tree_depth,
            ..Default::default()
        };

        // Create NUTS sampler
        let mut sampler = NutsSampler::new(self.num_params, nuts_config).map_err(nuts_error_to_pyerr)?;

        // Initial position
        let initial_position = if let Some(init) = initial {
            if init.len() != self.num_params {
                return Err(PyValueError::new_err(format!(
                    "Initial values length {} doesn't match num_params {}",
                    init.len(),
                    self.num_params
                )));
            }
            ParameterVector::from_slice(&init)
        } else {
            ParameterVector::zeros(self.num_params)
        };

        // Create adapter for the lazy program
        let adapter = NUTSAutodiffAdapter::new(self.program.clone(), self.num_params);

        // Run sampling (release GIL for performance)
        let results = py
            .allow_threads(|| sampler.run(initial_position, warmup, samples, &adapter))
            .map_err(nuts_error_to_pyerr)?;

        // Convert to Python format
        let samples_vec: Vec<Vec<f64>> = results
            .samples
            .iter()
            .map(|param_vec| param_vec.as_slice().to_vec())
            .collect();

        Ok(PyNUTSResults {
            samples: samples_vec,
            num_divergent: results.diagnostics.n_divergent,
            mean_accept_prob: results.diagnostics.mean_accept_stat,
            mean_tree_depth: results.diagnostics.mean_tree_depth,
        })
    }

    fn __repr__(&self) -> String {
        format!("NUTS(num_params={})", self.num_params)
    }
}
