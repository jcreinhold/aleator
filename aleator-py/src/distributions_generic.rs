//! Generic distribution wrappers that work with either Native or Burn backends
//!
//! This module provides Python wrappers for distributions that can work with
//! either `NativeBackend` or `BurnBackend` for automatic differentiation support.

use crate::backend::PyNativeBackend;
#[cfg(feature = "burn-backend")]
use crate::burn_backend::PyAutodiffScalar;
#[cfg(feature = "burn-backend")]
use crate::burn_backend_wrapper::PyBurnBackend;
#[cfg(feature = "burn-backend")]
use aleator_core::backend::ComputeBackend;
#[cfg(feature = "burn-backend")]
use aleator_core::backend::burn::BurnBackend;
use aleator_core::backend::{NativeBackend, TensorOps};
use aleator_core::distributions::{Distribution, normal};
#[cfg(feature = "burn-backend")]
use burn::backend::{Autodiff, NdArray};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyFloat;
use rand::SeedableRng;
use rand::rngs::StdRng;
use std::sync::Arc;

/// Enum to hold either Native or Burn backend
#[derive(Clone)]
pub enum BackendType {
    Native(Arc<NativeBackend<f64>>),
    #[cfg(feature = "burn-backend")]
    Burn(Arc<BurnBackend<Autodiff<NdArray<f64>>>>),
}

/// Generic Normal distribution that works with either backend
#[pyclass(name = "NormalGeneric")]
pub struct PyNormalGeneric {
    backend_type: BackendType,
    mean: f64,
    std: f64,
}

#[pymethods]
impl PyNormalGeneric {
    #[new]
    pub fn new(backend: &Bound<'_, PyAny>, mean: f64, std: f64) -> PyResult<Self> {
        if std <= 0.0 {
            return Err(PyValueError::new_err("Standard deviation must be positive"));
        }

        // Check if it's a NativeBackend
        if let Ok(native_backend) = backend.downcast::<PyNativeBackend>() {
            let native_backend = native_backend.borrow();
            return Ok(Self {
                backend_type: BackendType::Native(Arc::clone(&native_backend.inner)),
                mean,
                std,
            });
        }

        // Check if it's a BurnBackend
        #[cfg(feature = "burn-backend")]
        {
            if let Ok(burn_backend) = backend.downcast::<PyBurnBackend>() {
                let burn_backend = burn_backend.borrow();
                return Ok(Self {
                    backend_type: BackendType::Burn(Arc::clone(&burn_backend.inner)),
                    mean,
                    std,
                });
            }
        }

        Err(PyTypeError::new_err(
            "Backend must be either NativeBackend or BurnBackend",
        ))
    }

    #[getter]
    pub const fn mean(&self) -> f64 {
        self.mean
    }

    #[getter]
    pub const fn std(&self) -> f64 {
        self.std
    }

    /// Sample from the distribution
    ///
    /// Returns a float for NativeBackend or AutodiffScalar for BurnBackend
    #[pyo3(signature = (seed=None))]
    fn sample(&self, py: Python<'_>, seed: Option<u64>) -> PyResult<PyObject> {
        let mut rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => StdRng::from_os_rng(),
        };

        match &self.backend_type {
            BackendType::Native(backend) => {
                let dist = normal(&**backend, self.mean, self.std);
                let sample = dist.sample(&mut rng).as_scalar();
                Ok(PyFloat::new(py, sample).into())
            }
            #[cfg(feature = "burn-backend")]
            BackendType::Burn(backend) => {
                let dist = normal(&**backend, self.mean, self.std);
                let sample = dist.sample(&mut rng);
                // Return as AutodiffScalar
                let scalar = PyAutodiffScalar { inner: Some(sample) };
                Py::new(py, scalar).map(std::convert::Into::into)
            }
        }
    }

    /// Compute log probability
    ///
    /// Returns a float for NativeBackend or AutodiffScalar for BurnBackend
    fn log_prob(&self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        match &self.backend_type {
            BackendType::Native(backend) => {
                // For native backend, expect a float
                let val: f64 = value.extract()?;
                let tensor = backend.scalar(val);
                let dist = normal(&**backend, self.mean, self.std);
                let log_prob = dist.log_prob(&tensor).as_scalar();
                Ok(PyFloat::new(py, log_prob).into())
            }
            #[cfg(feature = "burn-backend")]
            BackendType::Burn(backend) => {
                // For burn backend, accept either float or AutodiffScalar
                if let Ok(val) = value.extract::<f64>() {
                    // Convert float to tensor
                    let tensor = backend.scalar(val);
                    let dist = normal(&**backend, self.mean, self.std);
                    let log_prob = dist.log_prob(&tensor);
                    let scalar = PyAutodiffScalar { inner: Some(log_prob) };
                    Py::new(py, scalar).map(std::convert::Into::into)
                } else if let Ok(autodiff_scalar) = value.downcast::<PyAutodiffScalar>() {
                    // Use AutodiffScalar directly
                    let autodiff_scalar = autodiff_scalar.borrow();
                    if let Some(ref tensor) = autodiff_scalar.inner {
                        let dist = normal(&**backend, self.mean, self.std);
                        let log_prob = dist.log_prob(tensor);
                        let scalar = PyAutodiffScalar { inner: Some(log_prob) };
                        Py::new(py, scalar).map(std::convert::Into::into)
                    } else {
                        Err(PyValueError::new_err("AutodiffScalar not initialized"))
                    }
                } else {
                    Err(PyTypeError::new_err("Value must be float or AutodiffScalar"))
                }
            }
        }
    }

    fn __repr__(&self) -> String {
        let backend_name = match &self.backend_type {
            BackendType::Native(_) => "Native",
            #[cfg(feature = "burn-backend")]
            BackendType::Burn(_) => "Burn",
        };
        format!(
            "Normal(mean={:.1}, std={:.1}, backend={})",
            self.mean, self.std, backend_name
        )
    }
}

/// Factory function for creating Normal distributions with the specified backend
#[pyfunction(name = "normal_generic")]
#[pyo3(signature = (backend, mean, std))]
pub fn py_normal_generic(backend: &Bound<'_, PyAny>, mean: f64, std: f64) -> PyResult<PyNormalGeneric> {
    PyNormalGeneric::new(backend, mean, std)
}

/// Convenience function that creates a normal distribution with automatic backend detection
/// This is the preferred way to create distributions that work with both backends
#[pyfunction(name = "normal_auto")]
#[pyo3(signature = (backend, mean, std))]
pub fn normal_auto(backend: &Bound<'_, PyAny>, mean: f64, std: f64) -> PyResult<PyObject> {
    let py = backend.py();
    let dist = PyNormalGeneric::new(backend, mean, std)?;
    Py::new(py, dist).map(std::convert::Into::into)
}
