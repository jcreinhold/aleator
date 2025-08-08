//! Recording context for capturing Python model structure.
//!
//! This module implements a simple recording approach that captures
//! model operations for JIT compilation with the autodiff system.

use crate::distributions::{PyBernoulli, PyBeta, PyGamma, PyNormal, PyUniform};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

/// A value that tracks whether it's a parameter or constant.
///
/// Returned from sample() to enable tracking parameter dependencies
/// in observe() calls.
#[pyclass(name = "TrackedValue")]
#[derive(Clone)]
pub struct TrackedValue {
    /// The actual value
    #[pyo3(get)]
    pub value: f64,
    /// Parameter index if this is a sampled parameter
    pub param_idx: Option<usize>,
}

#[pymethods]
impl TrackedValue {
    /// Get the float value (for use in arithmetic)
    fn __float__(&self) -> f64 {
        self.value
    }

    /// String representation
    fn __repr__(&self) -> String {
        match self.param_idx {
            Some(idx) => format!("TrackedValue(value={}, param_idx={idx})", self.value),
            None => format!("TrackedValue(value={}, constant)", self.value),
        }
    }

    /// Support addition
    fn __add__(&self, other: &Bound<'_, PyAny>) -> PyResult<f64> {
        if let Ok(val) = other.extract::<f64>() {
            Ok(self.value + val)
        } else if let Ok(tracked) = other.extract::<PyRef<Self>>() {
            Ok(self.value + tracked.value)
        } else {
            Err(PyTypeError::new_err("Cannot add to TrackedValue"))
        }
    }

    /// Support multiplication
    fn __mul__(&self, other: &Bound<'_, PyAny>) -> PyResult<f64> {
        if let Ok(val) = other.extract::<f64>() {
            Ok(self.value * val)
        } else if let Ok(tracked) = other.extract::<PyRef<Self>>() {
            Ok(self.value * tracked.value)
        } else {
            Err(PyTypeError::new_err("Cannot multiply TrackedValue"))
        }
    }
}

/// Reference to a parameter or constant value.
#[derive(Clone, Debug)]
pub enum ParamRef {
    /// Constant value
    Constant(f64),
    /// Reference to a parameter by index
    Parameter(usize),
}

/// A recorded operation from the Python model.
#[derive(Clone, Debug)]
pub enum RecordedOp {
    /// Sample from a distribution
    Sample {
        name: String,
        dist_type: String,
        params: Vec<f64>, // Prior parameters are always constants
        param_idx: usize,
    },
    /// Observe data given a distribution
    Observe {
        name: String,
        dist_type: String,
        params: Vec<ParamRef>, // Can reference parameters
        value: f64,
    },
}

/// Recording context that captures model operations.
#[pyclass(name = "RecordingContext")]
pub struct PyRecordingContext {
    /// Recorded operations
    pub operations: Vec<RecordedOp>,
    /// Current parameter index
    current_param_idx: usize,
}

impl Default for PyRecordingContext {
    fn default() -> Self {
        Self::new()
    }
}

#[pymethods]
impl PyRecordingContext {
    /// Create a new recording context.
    #[new]
    pub fn new() -> Self {
        Self {
            operations: Vec::new(),
            current_param_idx: 0,
        }
    }

    /// Sample from a distribution (recording mode).
    ///
    /// Returns a TrackedValue that knows its parameter index.
    #[pyo3(signature = (name, distribution))]
    #[allow(clippy::arithmetic_side_effects)] // Simple counter increment cannot overflow in practice
    fn sample(&mut self, name: &str, distribution: &Bound<'_, PyAny>) -> PyResult<TrackedValue> {
        // Extract distribution type and parameters
        let (dist_type, params) = if let Ok(dist) = distribution.extract::<PyRef<PyNormal>>() {
            ("Normal".to_string(), vec![dist.mean, dist.std])
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBeta>>() {
            ("Beta".to_string(), vec![dist.alpha, dist.beta])
        } else if let Ok(dist) = distribution.extract::<PyRef<PyGamma>>() {
            ("Gamma".to_string(), vec![dist.shape, dist.rate])
        } else if let Ok(dist) = distribution.extract::<PyRef<PyUniform>>() {
            ("Uniform".to_string(), vec![dist.low, dist.high])
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBernoulli>>() {
            ("Bernoulli".to_string(), vec![dist.p])
        } else {
            return Err(PyTypeError::new_err("Unsupported distribution type"));
        };

        // Record the sample operation
        let param_idx = self.current_param_idx;
        self.operations.push(RecordedOp::Sample {
            name: name.to_string(),
            dist_type,
            params,
            param_idx,
        });

        self.current_param_idx += 1;

        // Return a tracked value with the parameter index
        Ok(TrackedValue {
            value: 0.0, // Placeholder value
            param_idx: Some(param_idx),
        })
    }

    /// Observe data given a distribution (recording mode).
    #[pyo3(signature = (name, distribution, value))]
    fn observe(&mut self, name: &str, distribution: &Bound<'_, PyAny>, value: f64) -> PyResult<()> {
        // Extract distribution type and check if parameters are TrackedValues
        let (dist_type, param_refs) = if let Ok(dist) = distribution.extract::<PyRef<PyNormal>>() {
            // For Normal, we need to check if mean/std are TrackedValues
            // This is tricky - the distribution was already created with concrete values
            // We need a different approach...
            (
                "Normal".to_string(),
                vec![ParamRef::Constant(dist.mean), ParamRef::Constant(dist.std)],
            )
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBeta>>() {
            (
                "Beta".to_string(),
                vec![ParamRef::Constant(dist.alpha), ParamRef::Constant(dist.beta)],
            )
        } else if let Ok(dist) = distribution.extract::<PyRef<PyGamma>>() {
            (
                "Gamma".to_string(),
                vec![ParamRef::Constant(dist.shape), ParamRef::Constant(dist.rate)],
            )
        } else if let Ok(dist) = distribution.extract::<PyRef<PyUniform>>() {
            (
                "Uniform".to_string(),
                vec![ParamRef::Constant(dist.low), ParamRef::Constant(dist.high)],
            )
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBernoulli>>() {
            ("Bernoulli".to_string(), vec![ParamRef::Constant(dist.p)])
        } else {
            return Err(PyTypeError::new_err("Unsupported distribution type"));
        };

        self.operations.push(RecordedOp::Observe {
            name: name.to_string(),
            dist_type,
            params: param_refs,
            value,
        });

        Ok(())
    }

    /// Alternative observe that accepts TrackedValues directly.
    ///
    /// This allows proper parameter tracking when distribution parameters
    /// depend on sampled values.
    #[pyo3(signature = (name, dist_type, params, value))]
    fn observe_with_params(&mut self, name: &str, dist_type: &str, params: Vec<Py<PyAny>>, value: f64) -> PyResult<()> {
        // Convert parameters to ParamRefs
        Python::with_gil(|py| {
            let param_refs: PyResult<Vec<ParamRef>> = params
                .into_iter()
                .map(|p| {
                    let p_bound = p.bind(py);
                    if let Ok(tracked) = p_bound.extract::<PyRef<TrackedValue>>() {
                        if let Some(idx) = tracked.param_idx {
                            Ok(ParamRef::Parameter(idx))
                        } else {
                            Ok(ParamRef::Constant(tracked.value))
                        }
                    } else if let Ok(val) = p_bound.extract::<f64>() {
                        Ok(ParamRef::Constant(val))
                    } else {
                        Err(PyTypeError::new_err("Parameter must be float or TrackedValue"))
                    }
                })
                .collect();

            let param_refs = param_refs?;

            self.operations.push(RecordedOp::Observe {
                name: name.to_string(),
                dist_type: dist_type.to_string(),
                params: param_refs,
                value,
            });

            Ok(())
        })
    }

    /// Get the number of parameters in the model.
    #[getter]
    fn num_params(&self) -> usize {
        self.current_param_idx
    }
}

impl PyRecordingContext {
    /// Build a recorded program from the captured operations.
    pub fn build_program(&self) -> RecordedProgram {
        RecordedProgram {
            operations: self.operations.clone(),
            num_params: self.current_param_idx,
        }
    }
}

/// A recorded program that can be replayed with autodiff.
#[derive(Clone)]
pub struct RecordedProgram {
    pub operations: Vec<RecordedOp>,
    pub num_params: usize,
}
