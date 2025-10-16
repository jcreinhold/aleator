//! NUTS sampler implementation for Python with unified transform system.

#![allow(clippy::arithmetic_side_effects)]

use super::config::PyNUTSConfig;
use super::result::PyNUTSResults;
use crate::core::error::nuts_error_to_pyerr;
use crate::internal::lazy_program;
use aleator::linalg::ParameterVector;
use aleator::nuts::NUTSAutodiffAdapter;
use aleator::nuts::{NutsConfig, NutsSampler, ParallelNutsConfig, run_parallel_nuts};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyType;

/// NUTS sampler for Python.
#[pyclass(name = "NUTS")]
pub struct PyNUTS {
    /// Number of parameters
    num_params: usize,
    /// Lazy program for execution
    program: lazy_program::LazyProgram,
    /// Configuration
    config: PyNUTSConfig,
}

impl PyNUTS {
    /// Create from `LazyProgram` for internal use
    pub fn new_from_lazy_program(lazy_program: &lazy_program::PyLazyProgram, config: PyNUTSConfig) -> PyResult<Self> {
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
}

#[pymethods]
impl PyNUTS {
    /// Get the number of parameters.
    #[getter]
    fn num_params(&self) -> usize {
        self.num_params
    }

    /// Create a NUTS sampler from a lazy program.
    #[classmethod]
    #[pyo3(signature = (lazy_program, config=None))]
    pub fn from_lazy_program(
        _cls: &Bound<'_, PyType>,
        lazy_program: &lazy_program::PyLazyProgram,
        config: Option<PyNUTSConfig>,
    ) -> PyResult<Self> {
        let config = config.unwrap_or(PyNUTSConfig {
            target_accept_prob: 0.8,
            max_tree_depth: 10,
            step_size: None,
            adapt_steps: 1000,
            diagonal_mass: true,
            seed: None,
        });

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

    /// Run NUTS sampling with single chain (backward compatibility).
    #[pyo3(signature = (warmup, samples, initial=None))]
    pub fn sample(
        &self,
        py: Python<'_>,
        warmup: usize,
        samples: usize,
        initial: Option<Vec<f64>>,
    ) -> PyResult<PyNUTSResults> {
        self.sample_chains(py, warmup, samples, 1, initial)
    }

    /// Run NUTS sampling with multiple chains.
    pub fn sample_chains(
        &self,
        py: Python<'_>,
        warmup: usize,
        samples: usize,
        chains: usize,
        initial: Option<Vec<f64>>,
    ) -> PyResult<PyNUTSResults> {
        // Convert Python config to Rust config
        let nuts_config = NutsConfig {
            target_accept_prob: self.config.target_accept_prob,
            max_tree_depth: self.config.max_tree_depth,
            seed: self.config.seed,
            ..Default::default()
        };

        // Create adapter (needed for transforms)
        let adapter = NUTSAutodiffAdapter::new(self.program.clone(), self.num_params)
            .map_err(|e| PyValueError::new_err(format!("Failed to create NUTS adapter: {e}")))?;

        // Prepare initial position
        // Note: NUTS operates in unconstrained space. The autodiff handles transforms internally.
        let initial_position = if let Some(init) = initial {
            if init.len() != self.num_params {
                return Err(PyValueError::new_err(format!(
                    "Initial values length {} doesn't match num_params {}",
                    init.len(),
                    self.num_params
                )));
            }

            // User provides values in unconstrained space
            ParameterVector::from_slice(&init)
        } else {
            // Default initialization - start at zero in unconstrained space
            ParameterVector::zeros(self.num_params)
        };

        // Run single or parallel chains
        if chains == 1 {
            // Single chain - original implementation
            let mut sampler = NutsSampler::new(self.num_params, nuts_config).map_err(nuts_error_to_pyerr)?;

            // Run sampling (release GIL for performance)
            let results = py
                .allow_threads(|| sampler.run(initial_position, warmup, samples, &adapter))
                .map_err(nuts_error_to_pyerr)?;

            // Return the constrained samples for user-facing results
            // The autodiff JIT compiler handles the transform from unconstrained to constrained space
            let samples_vec: Vec<Vec<f64>> = results
                .constrained_samples
                .iter()
                .map(|param_vec| param_vec.as_slice().to_vec())
                .collect();

            Ok(PyNUTSResults {
                samples: samples_vec.clone(),
                chains: vec![samples_vec], // Single chain
                num_divergent: results.diagnostics.n_divergent,
                mean_accept_prob: results.diagnostics.mean_accept_stat,
                mean_tree_depth: results.diagnostics.mean_tree_depth,
                r_hat: None,
                ess: None,
            })
        } else {
            // Multiple chains - use parallel NUTS
            use std::sync::Arc;

            let parallel_config = ParallelNutsConfig {
                num_chains: chains,
                nuts_config,
                num_warmup: warmup,
                num_samples: samples,
                dispersed_initialization: true,
            };

            // Wrap adapter in Arc for thread safety
            let adapter_arc = Arc::new(adapter);

            // Run parallel sampling (release GIL for performance)
            let parallel_results = py
                .allow_threads(|| run_parallel_nuts(adapter_arc, initial_position, parallel_config))
                .map_err(nuts_error_to_pyerr)?;

            // Aggregate samples and diagnostics from all chains
            let mut all_samples = Vec::new();
            let mut chains_samples = Vec::new();
            let mut total_divergent = 0;
            let mut total_accept_prob = 0.0;
            let mut total_tree_depth = 0.0;

            for chain_result in &parallel_results.chain_results {
                let chain_samples: Vec<Vec<f64>> = chain_result
                    .constrained_samples
                    .iter()
                    .map(|param_vec| param_vec.as_slice().to_vec())
                    .collect();

                all_samples.extend(chain_samples.clone());
                chains_samples.push(chain_samples);

                total_divergent += chain_result.diagnostics.n_divergent;
                total_accept_prob += chain_result.diagnostics.mean_accept_stat;
                total_tree_depth += chain_result.diagnostics.mean_tree_depth;
            }

            let num_chains = parallel_results.chain_results.len() as f64;

            Ok(PyNUTSResults {
                samples: all_samples,
                chains: chains_samples,
                num_divergent: total_divergent,
                mean_accept_prob: total_accept_prob / num_chains,
                mean_tree_depth: total_tree_depth / num_chains,
                r_hat: parallel_results.rhat_statistics,
                ess: parallel_results.effective_sample_sizes,
            })
        }
    }

    fn __repr__(&self) -> String {
        format!("NUTS(num_params={})", self.num_params)
    }
}
