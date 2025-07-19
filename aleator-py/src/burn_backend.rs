//! Python bindings for Burn autodiff backend
//!
//! This module provides Python access to Aleator's automatic differentiation
//! capabilities through the Burn deep learning framework.

#[cfg(feature = "burn-backend")]
use aleator_core::backend::ComputationBackend;
#[cfg(feature = "burn-backend")]
use aleator_core::backend::burn::{BurnBackend, BurnScalar, GradientBackend};
#[cfg(feature = "burn-backend")]
use burn_autodiff::Autodiff;
#[cfg(feature = "burn-backend")]
use burn_ndarray::NdArray;
use pyo3::PyRef;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use std::collections::HashMap;

/// Backend type for automatic differentiation
#[cfg(feature = "burn-backend")]
pub type AutodiffBackend = BurnBackend<Autodiff<NdArray>>;

/// Python wrapper for BurnScalar with gradient tracking
#[pyclass(name = "AutodiffScalar")]
#[derive(Clone)]
pub struct PyAutodiffScalar {
    #[cfg(feature = "burn-backend")]
    inner: Option<BurnScalar<Autodiff<NdArray>>>,
    #[cfg(not(feature = "burn-backend"))]
    _phantom: std::marker::PhantomData<()>,
}

#[pymethods]
impl PyAutodiffScalar {
    /// Create a new scalar that requires gradients
    #[new]
    #[pyo3(signature = (value, requires_grad=true))]
    fn new(value: f64, requires_grad: bool) -> PyResult<Self> {
        #[cfg(feature = "burn-backend")]
        {
            if requires_grad {
                Ok(Self {
                    inner: Some(AutodiffBackend::requires_grad(value)),
                })
            } else {
                Ok(Self {
                    inner: Some(AutodiffBackend::from_f64(value)),
                })
            }
        }
        #[cfg(not(feature = "burn-backend"))]
        {
            let _ = (value, requires_grad);
            Err(PyRuntimeError::new_err(
                "Burn backend not available. Install with burn-backend feature",
            ))
        }
    }

    /// Get the scalar value as f64
    #[allow(clippy::unused_self)]
    fn value(&self) -> PyResult<f64> {
        #[cfg(feature = "burn-backend")]
        {
            match &self.inner {
                Some(scalar) => Ok(AutodiffBackend::to_f64(scalar)),
                None => Err(PyRuntimeError::new_err("Scalar not initialized")),
            }
        }
        #[cfg(not(feature = "burn-backend"))]
        {
            Err(PyRuntimeError::new_err(
                "Burn backend not available. Install with burn-backend feature",
            ))
        }
    }

    #[allow(clippy::unused_self)]
    fn __repr__(&self) -> PyResult<String> {
        #[cfg(feature = "burn-backend")]
        {
            match &self.inner {
                Some(scalar) => Ok(format!("AutodiffScalar({})", AutodiffBackend::to_f64(scalar))),
                None => Ok("AutodiffScalar(uninitialized)".to_string()),
            }
        }
        #[cfg(not(feature = "burn-backend"))]
        {
            Ok("AutodiffScalar(unavailable - burn backend not enabled)".to_string())
        }
    }

    // Arithmetic operations
    #[allow(clippy::unused_self)]
    fn __add__(&self, other: &Self) -> PyResult<Self> {
        #[cfg(feature = "burn-backend")]
        {
            match (&self.inner, &other.inner) {
                (Some(a), Some(b)) => Ok(Self {
                    inner: Some(AutodiffBackend::add(a, b)),
                }),
                _ => Err(PyRuntimeError::new_err("One or both scalars not initialized")),
            }
        }
        #[cfg(not(feature = "burn-backend"))]
        {
            let _ = other;
            Err(PyRuntimeError::new_err(
                "Burn backend not available. Install with burn-backend feature",
            ))
        }
    }

    #[allow(clippy::unused_self)]
    fn __sub__(&self, other: &Self) -> PyResult<Self> {
        #[cfg(feature = "burn-backend")]
        {
            match (&self.inner, &other.inner) {
                (Some(a), Some(b)) => Ok(Self {
                    inner: Some(AutodiffBackend::sub(a, b)),
                }),
                _ => Err(PyRuntimeError::new_err("One or both scalars not initialized")),
            }
        }
        #[cfg(not(feature = "burn-backend"))]
        {
            let _ = other;
            Err(PyRuntimeError::new_err(
                "Burn backend not available. Install with burn-backend feature",
            ))
        }
    }

    #[allow(clippy::unused_self)]
    fn __mul__(&self, other: &Self) -> PyResult<Self> {
        #[cfg(feature = "burn-backend")]
        {
            match (&self.inner, &other.inner) {
                (Some(a), Some(b)) => Ok(Self {
                    inner: Some(AutodiffBackend::mul(a, b)),
                }),
                _ => Err(PyRuntimeError::new_err("One or both scalars not initialized")),
            }
        }
        #[cfg(not(feature = "burn-backend"))]
        {
            let _ = other;
            Err(PyRuntimeError::new_err(
                "Burn backend not available. Install with burn-backend feature",
            ))
        }
    }

    #[allow(clippy::unused_self)]
    fn __truediv__(&self, other: &Self) -> PyResult<Self> {
        #[cfg(feature = "burn-backend")]
        {
            match (&self.inner, &other.inner) {
                (Some(a), Some(b)) => Ok(Self {
                    inner: Some(AutodiffBackend::div(a, b)),
                }),
                _ => Err(PyRuntimeError::new_err("One or both scalars not initialized")),
            }
        }
        #[cfg(not(feature = "burn-backend"))]
        {
            let _ = other;
            Err(PyRuntimeError::new_err(
                "Burn backend not available. Install with burn-backend feature",
            ))
        }
    }

    #[allow(clippy::unused_self)]
    fn __neg__(&self) -> PyResult<Self> {
        #[cfg(feature = "burn-backend")]
        {
            match &self.inner {
                Some(scalar) => Ok(Self {
                    inner: Some(AutodiffBackend::neg(scalar)),
                }),
                None => Err(PyRuntimeError::new_err("Scalar not initialized")),
            }
        }
        #[cfg(not(feature = "burn-backend"))]
        {
            Err(PyRuntimeError::new_err(
                "Burn backend not available. Install with burn-backend feature",
            ))
        }
    }

    // Mathematical functions
    #[allow(clippy::unused_self)]
    fn exp(&self) -> PyResult<Self> {
        #[cfg(feature = "burn-backend")]
        {
            match &self.inner {
                Some(scalar) => Ok(Self {
                    inner: Some(AutodiffBackend::exp(scalar)),
                }),
                None => Err(PyRuntimeError::new_err("Scalar not initialized")),
            }
        }
        #[cfg(not(feature = "burn-backend"))]
        {
            Err(PyRuntimeError::new_err(
                "Burn backend not available. Install with burn-backend feature",
            ))
        }
    }

    #[allow(clippy::unused_self)]
    fn log(&self) -> PyResult<Self> {
        #[cfg(feature = "burn-backend")]
        {
            match &self.inner {
                Some(scalar) => Ok(Self {
                    inner: Some(AutodiffBackend::log(scalar)),
                }),
                None => Err(PyRuntimeError::new_err("Scalar not initialized")),
            }
        }
        #[cfg(not(feature = "burn-backend"))]
        {
            Err(PyRuntimeError::new_err(
                "Burn backend not available. Install with burn-backend feature",
            ))
        }
    }

    #[allow(clippy::unused_self)]
    fn sqrt(&self) -> PyResult<Self> {
        #[cfg(feature = "burn-backend")]
        {
            match &self.inner {
                Some(scalar) => Ok(Self {
                    inner: Some(AutodiffBackend::sqrt(scalar)),
                }),
                None => Err(PyRuntimeError::new_err("Scalar not initialized")),
            }
        }
        #[cfg(not(feature = "burn-backend"))]
        {
            Err(PyRuntimeError::new_err(
                "Burn backend not available. Install with burn-backend feature",
            ))
        }
    }

    #[allow(clippy::unused_self)]
    fn pow(&self, exponent: &Self) -> PyResult<Self> {
        #[cfg(feature = "burn-backend")]
        {
            match (&self.inner, &exponent.inner) {
                (Some(base), Some(exp)) => Ok(Self {
                    inner: Some(AutodiffBackend::pow(base, exp)),
                }),
                _ => Err(PyRuntimeError::new_err("One or both scalars not initialized")),
            }
        }
        #[cfg(not(feature = "burn-backend"))]
        {
            let _ = exponent;
            Err(PyRuntimeError::new_err(
                "Burn backend not available. Install with burn-backend feature",
            ))
        }
    }

    #[allow(clippy::unused_self)]
    fn sin(&self) -> PyResult<Self> {
        #[cfg(feature = "burn-backend")]
        {
            match &self.inner {
                Some(scalar) => Ok(Self {
                    inner: Some(AutodiffBackend::sin(scalar)),
                }),
                None => Err(PyRuntimeError::new_err("Scalar not initialized")),
            }
        }
        #[cfg(not(feature = "burn-backend"))]
        {
            Err(PyRuntimeError::new_err(
                "Burn backend not available. Install with burn-backend feature",
            ))
        }
    }

    #[allow(clippy::unused_self)]
    fn cos(&self) -> PyResult<Self> {
        #[cfg(feature = "burn-backend")]
        {
            match &self.inner {
                Some(scalar) => Ok(Self {
                    inner: Some(AutodiffBackend::cos(scalar)),
                }),
                None => Err(PyRuntimeError::new_err("Scalar not initialized")),
            }
        }
        #[cfg(not(feature = "burn-backend"))]
        {
            Err(PyRuntimeError::new_err(
                "Burn backend not available. Install with burn-backend feature",
            ))
        }
    }
}

/// Result of backward propagation containing gradients
#[pyclass(name = "Gradients")]
pub struct PyGradients {
    // We don't store the inner Gradients type due to Sync constraints
    // Instead we extract and store only the gradient values we need
    gradient_map: HashMap<String, f64>,
}

#[pymethods]
impl PyGradients {
    /// Get gradient for a specific variable by name
    fn get(&self, name: &str) -> Option<f64> {
        self.gradient_map.get(name).copied()
    }

    /// Get all gradients as a dictionary
    fn all(&self) -> HashMap<String, f64> {
        self.gradient_map.clone()
    }

    fn __repr__(&self) -> String {
        format!("Gradients({:?})", self.gradient_map)
    }
}

/// Compute gradients by backward propagation
#[pyfunction]
#[pyo3(signature = (output, inputs=None))]
pub fn backward(
    output: &PyAutodiffScalar,
    inputs: Option<Vec<(String, PyRef<'_, PyAutodiffScalar>)>>,
) -> PyResult<PyGradients> {
    #[cfg(feature = "burn-backend")]
    {
        match &output.inner {
            Some(scalar) => {
                let gradients = AutodiffBackend::backward(scalar.clone());
                let mut gradient_map = HashMap::new();

                // Extract gradients for specified inputs
                if let Some(input_list) = inputs {
                    for (name, input_scalar) in input_list {
                        if let Some(input_inner) = &input_scalar.inner {
                            if let Some(grad) = AutodiffBackend::grad(&gradients, input_inner) {
                                gradient_map.insert(name, AutodiffBackend::to_f64(&grad));
                            }
                        }
                    }
                }

                Ok(PyGradients { gradient_map })
            }
            None => Err(PyRuntimeError::new_err("Output scalar not initialized")),
        }
    }
    #[cfg(not(feature = "burn-backend"))]
    {
        let _ = (output, inputs);
        Err(PyRuntimeError::new_err(
            "Burn backend not available. Install with burn-backend feature",
        ))
    }
}

/// Check if burn backend is available
#[pyfunction]
pub const fn is_burn_backend_available() -> bool {
    cfg!(feature = "burn-backend")
}
