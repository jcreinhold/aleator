//! Python wrapper for HMC sampler
//!
//! This module provides a Python-friendly wrapper around the Rust HMC implementation,
//! handling the conversion between Python callables and Rust programs.

use super::burn_program::PyBurnProgram;
use super::hmc_config::PyHMCConfig;
use crate::error::inference_error_to_pyerr;
use aleator::inference::MCMCConfig as RustMCMCConfig;
use aleator::inference::mcmc::hmc::HMC;
use aleator_core::backend::burn::BurnBackend;
use burn::backend::{Autodiff, NdArray};
use pyo3::prelude::*;
use std::sync::Arc;

/// Python wrapper for Hamiltonian Monte Carlo sampler.
///
/// HMC uses gradient information to propose efficient moves through
/// parameter space by simulating Hamiltonian dynamics.
///
/// Example:
///     >>> def model(ctx):
///     >>>     x = ctx.sample("x", aleator.normal(ctx.backend, 0.0, 1.0))
///     >>>
///     >>> hmc = aleator.HMC(model, config)
///     >>> samples = hmc.sample(num_samples=1000, num_warmup=500)
#[pyclass(name = "HMC")]
pub struct PyHMC {
    /// The underlying Rust HMC sampler
    sampler: HMC<Autodiff<NdArray<f64>>>,
    /// HMC configuration (cached for access)
    config: PyHMCConfig,
    /// The probabilistic program to sample from
    program: Arc<PyBurnProgram>,
}

#[pymethods]
impl PyHMC {
    /// Create a new HMC sampler for a given model.
    ///
    /// Args:
    ///     model: A callable that defines the probabilistic model.
    ///            Must accept a Context as argument.
    ///     config (HMCConfig, optional): Configuration for the sampler.
    ///         If not provided, uses default configuration.
    ///
    /// Example:
    ///     >>> def model(ctx):
    ///     >>>     x = ctx.sample("x", aleator.normal(ctx.backend, 0.0, 1.0))
    ///     >>>
    ///     >>> config = aleator.HMCConfig(step_size=0.05, num_leapfrog_steps=20)
    ///     >>> hmc = aleator.HMC(model, config)
    #[new]
    #[pyo3(signature = (model, config=None))]
    pub fn new(model: PyObject, config: Option<PyHMCConfig>) -> PyResult<Self> {
        let rust_config = config.map(|c| c.inner).unwrap_or_default();

        let sampler = HMC::new(rust_config.clone()).map_err(inference_error_to_pyerr)?;

        let program = Arc::new(PyBurnProgram::new(model));

        Ok(Self {
            sampler,
            config: PyHMCConfig { inner: rust_config },
            program,
        })
    }

    /// Get the HMC configuration.
    #[getter]
    pub fn config(&self) -> PyHMCConfig {
        self.config.clone()
    }

    /// Sample from the model using HMC.
    ///
    /// Args:
    ///     num_samples (int): Number of samples to generate
    ///     num_warmup (int, optional): Number of warmup samples. Default: 0
    ///     chains (int, optional): Number of parallel chains to run. Default: 1
    ///     seed (int, optional): Random seed for reproducibility. Default: None
    ///
    /// Returns:
    ///     dict: When chains=1, returns dict[str, list[float]]
    ///     list: When chains>1, returns list[dict[str, list[float]]] for each chain
    ///
    /// Example:
    ///     >>> def model(ctx):
    ///     ...     theta = ctx.sample("theta", aleator.beta(ctx.backend, 2.0, 5.0))
    ///     ...
    ///     >>> hmc = aleator.HMC(model)
    ///     >>> # Single chain
    ///     >>> samples = hmc.sample(1000, num_warmup=500)
    ///     >>> print(f"Mean theta: {np.mean(samples['theta'])}")
    ///     >>> # Multiple chains
    ///     >>> chains = hmc.sample(1000, num_warmup=500, chains=4)
    ///     >>> print(f"R-hat: {compute_rhat(chains)}")
    #[pyo3(signature = (num_samples, num_warmup=0, chains=1, seed=None))]
    pub fn sample(
        &self,
        num_samples: usize,
        num_warmup: usize,
        chains: usize,
        seed: Option<u64>,
    ) -> PyResult<PyObject> {
        // Validate parameters
        if num_samples == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Number of samples must be positive",
            ));
        }

        if chains == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Number of chains must be positive",
            ));
        }

        if num_warmup > usize::MAX - num_samples {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Number of warmup samples cannot be negative",
            ));
        }

        // Create burn backend
        let backend = BurnBackend::<Autodiff<NdArray<f64>>>::new();

        // Create MCMC config with user-specified chains
        let mcmc_config = RustMCMCConfig::default()
            .chains(chains)
            .warmup(num_warmup)
            .samples(num_samples)
            .seed(seed);

        // Run HMC sampling
        let result = self
            .sampler
            .sample(self.program.as_ref(), &backend, &mcmc_config)
            .map_err(inference_error_to_pyerr)?;

        // Get parameter names from the burn program
        let param_names = super::burn_program::get_parameter_names();

        // Convert results based on number of chains
        Python::with_gil(|py| {
            if chains == 1 {
                // Single chain: return dict[str, list[float]]
                let dict = pyo3::types::PyDict::new(py);

                // Extract samples for each parameter
                for (param_idx, param_name) in param_names.iter().enumerate() {
                    let param_samples: Vec<f64> = result
                        .samples
                        .iter()
                        .filter_map(|v| v.get(param_idx).copied())
                        .collect();

                    // Convert Vec<f64> to Python list
                    let py_list = pyo3::types::PyList::new(py, param_samples)?;
                    dict.set_item(param_name, py_list)?;
                }

                Ok(dict.into())
            } else {
                // Multiple chains: return list[dict[str, list[float]]]
                let chain_list = pyo3::types::PyList::empty(py);

                // TODO: This needs to be updated once parallel chains are implemented
                // For now, we'll simulate multiple chains by running sequentially
                // This is a temporary workaround until the Rust implementation supports parallel chains

                for chain_id in 0..chains {
                    // Create chain-specific config with offset seed
                    let chain_config = RustMCMCConfig::default()
                        .chains(1)
                        .warmup(num_warmup)
                        .samples(num_samples)
                        .seed(seed.map(|s| s + chain_id as u64));

                    // Run sampling for this chain
                    let chain_result = self
                        .sampler
                        .sample(self.program.as_ref(), &backend, &chain_config)
                        .map_err(inference_error_to_pyerr)?;

                    // Convert chain results to dict
                    let chain_dict = pyo3::types::PyDict::new(py);

                    for (param_idx, param_name) in param_names.iter().enumerate() {
                        let param_samples: Vec<f64> = chain_result
                            .samples
                            .iter()
                            .filter_map(|v| v.get(param_idx).copied())
                            .collect();

                        let py_list = pyo3::types::PyList::new(py, param_samples)?;
                        chain_dict.set_item(param_name, py_list)?;
                    }

                    chain_list.append(chain_dict)?;
                }

                Ok(chain_list.into())
            }
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "HMC(step_size={}, num_leapfrog_steps={})",
            self.config.inner.step_size, self.config.inner.num_leapfrog_steps
        )
    }
}
