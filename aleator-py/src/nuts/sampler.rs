//! NUTS sampler implementation for Python with unified transform system.

use super::config::PyNUTSConfig;
use super::result::PyNUTSResults;
use crate::error::nuts_error_to_pyerr;
use aleator::autodiff::NUTSAutodiffAdapter;
use aleator::linalg::ParameterVector;
use aleator::nuts::{NutsConfig, NutsSampler};
use aleator::transforms::{Constrained, TransformRegistry, Unconstrained};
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
    #[classmethod]
    #[pyo3(signature = (lazy_program, config=None))]
    fn from_lazy_program(
        _cls: &Bound<'_, PyType>,
        lazy_program: &crate::lazy_program::PyLazyProgram,
        config: Option<PyNUTSConfig>,
    ) -> PyResult<Self> {
        let config = config.unwrap_or(PyNUTSConfig {
            target_accept_prob: 0.8,
            max_tree_depth: 10,
            step_size: None,
            adapt_steps: 1000,
            diagonal_mass: true,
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

    /// Run NUTS sampling.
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

        // Get parameter transforms
        let param_transforms = self.program.param_transforms();

        // Prepare initial position in unconstrained space
        let initial_position = if let Some(init) = initial {
            if init.len() != self.num_params {
                return Err(PyValueError::new_err(format!(
                    "Initial values length {} doesn't match num_params {}",
                    init.len(),
                    self.num_params
                )));
            }

            // Transform from constrained to unconstrained space
            let mut unconstrained = Vec::with_capacity(self.num_params);
            for (i, value) in init.iter().enumerate() {
                let unconstrained_value = if let Some(dist_type) = param_transforms.get(i).and_then(|t| t.as_ref()) {
                    let constraint = TransformRegistry::constraint_for_distribution(dist_type);

                    // Validate constraint
                    if !constraint.check(Constrained(*value)) {
                        return Err(PyValueError::new_err(format!(
                            "Initial value {value} at index {i} doesn't satisfy {dist_type} constraint"
                        )));
                    }

                    // Apply inverse transform
                    let transform = TransformRegistry::biject_to(constraint);
                    transform.inverse(Constrained(*value)).value()
                } else {
                    *value // No transform
                };
                unconstrained.push(unconstrained_value);
            }

            ParameterVector::from_slice(&unconstrained)
        } else {
            // Default initialization using feasible values
            let mut init_vals = Vec::with_capacity(self.num_params);

            for transform_opt in param_transforms {
                let unconstrained_value = if let Some(dist_type) = transform_opt {
                    let constraint = TransformRegistry::constraint_for_distribution(dist_type);
                    let feasible = constraint.feasible_value();
                    let transform = TransformRegistry::biject_to(constraint);
                    transform.inverse(feasible).value()
                } else {
                    0.0 // Default for unknown
                };
                init_vals.push(unconstrained_value);
            }

            ParameterVector::from_slice(&init_vals)
        };

        // Create adapter with transforms
        let adapter =
            NUTSAutodiffAdapter::new(self.program.clone(), self.num_params).with_transforms(param_transforms.to_vec());

        // Run sampling (release GIL for performance)
        let results = py
            .allow_threads(|| sampler.run(initial_position, warmup, samples, &adapter))
            .map_err(nuts_error_to_pyerr)?;

        // Convert samples back to constrained space
        let samples_vec: Vec<Vec<f64>> = results
            .samples
            .iter()
            .map(|param_vec| {
                let unconstrained = param_vec.as_slice();
                let mut constrained = Vec::with_capacity(self.num_params);

                for (i, value) in unconstrained.iter().enumerate() {
                    let constrained_value = if let Some(dist_type) = param_transforms.get(i).and_then(|t| t.as_ref()) {
                        let constraint = TransformRegistry::constraint_for_distribution(dist_type);
                        let transform = TransformRegistry::biject_to(constraint);
                        transform.forward(Unconstrained(*value)).value()
                    } else {
                        *value // No transform
                    };
                    constrained.push(constrained_value);
                }

                constrained
            })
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
