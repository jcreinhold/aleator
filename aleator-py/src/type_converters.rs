//! Type conversion utilities for seamless float ↔ `AutodiffScalar` conversion
//!
//! This module provides utilities to automatically convert between Python types
//! and backend-specific tensor types, enabling distributions that work
//! transparently with both native and burn backends.

#![allow(dead_code)] // This module contains utilities for future use

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyList, PyTuple};

#[cfg(feature = "burn-backend")]
use crate::burn_backend::PyAutodiffScalar;

/// Backend-agnostic value type that can represent either a float or `AutodiffScalar`
#[derive(Clone)]
pub enum BackendValue {
    Float(f64),
    #[cfg(feature = "burn-backend")]
    Autodiff(PyAutodiffScalar),
}

impl BackendValue {
    /// Extract a backend value from a Python object
    pub fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        // Try float first (most common case)
        if let Ok(v) = obj.extract::<f64>() {
            return Ok(Self::Float(v));
        }

        // Try AutodiffScalar
        #[cfg(feature = "burn-backend")]
        if let Ok(scalar) = obj.extract::<PyRef<PyAutodiffScalar>>() {
            return Ok(Self::Autodiff(scalar.clone()));
        }

        Err(PyTypeError::new_err("Expected float or AutodiffScalar"))
    }

    /// Convert to Python object based on backend context
    pub fn to_py(&self, py: Python) -> PyResult<PyObject> {
        match self {
            Self::Float(v) => Ok(PyFloat::new(py, *v).into()),
            #[cfg(feature = "burn-backend")]
            Self::Autodiff(scalar) => Py::new(py, scalar.clone()).map(Into::into),
        }
    }

    /// Get the underlying float value
    pub fn as_float(&self) -> PyResult<f64> {
        match self {
            Self::Float(v) => Ok(*v),
            #[cfg(feature = "burn-backend")]
            Self::Autodiff(scalar) => scalar.value(),
        }
    }
}

/// Convert a list of Python objects to backend values
pub fn list_to_backend_values(list: &Bound<'_, PyList>) -> PyResult<Vec<BackendValue>> {
    list.iter().map(|item| BackendValue::from_py(&item)).collect()
}

/// Convert a tuple of Python objects to backend values
pub fn tuple_to_backend_values(tuple: &Bound<'_, PyTuple>) -> PyResult<Vec<BackendValue>> {
    tuple.iter().map(|item| BackendValue::from_py(&item)).collect()
}

/// Type-preserving return value that maintains the input type
pub struct TypePreservingReturn {
    value: BackendValue,
    preserve_type: bool,
}

impl TypePreservingReturn {
    /// Create a type-preserving return from a float
    pub fn from_float(value: f64) -> Self {
        Self {
            value: BackendValue::Float(value),
            preserve_type: false,
        }
    }

    /// Create a type-preserving return from an autodiff scalar
    #[cfg(feature = "burn-backend")]
    pub fn from_autodiff(scalar: PyAutodiffScalar) -> Self {
        Self {
            value: BackendValue::Autodiff(scalar),
            preserve_type: true,
        }
    }

    /// Create a type-preserving return that matches the input type
    pub fn matching(input: &BackendValue, output_value: f64) -> Self {
        match input {
            BackendValue::Float(_) => Self::from_float(output_value),
            #[cfg(feature = "burn-backend")]
            BackendValue::Autodiff(_) => {
                // Create new autodiff scalar with the output value
                use aleator_core::backend::ComputeBackend;
                use aleator_core::backend::burn::BurnBackend;
                use burn::backend::{Autodiff, NdArray};
                let backend = BurnBackend::<Autodiff<NdArray<f64>>>::new();
                let tensor = backend.scalar(output_value);
                let scalar = PyAutodiffScalar::new_from_tensor(tensor);
                Self::from_autodiff(scalar)
            }
        }
    }

    /// Convert to Python object
    pub fn to_py(&self, py: Python) -> PyResult<PyObject> {
        self.value.to_py(py)
    }
}

/// Batch conversion utilities
pub mod batch {
    use super::*;
    use numpy::{PyArray1, PyArrayMethods};

    /// Convert a numpy array to a vector of floats
    pub fn numpy_to_floats(array: &Bound<'_, PyArray1<f64>>) -> PyResult<Vec<f64>> {
        let readonly = array.readonly();
        Ok(readonly.as_slice()?.to_vec())
    }

    /// Convert a vector of backend values to numpy array (extracts float values)
    pub fn backend_values_to_numpy(py: Python, values: Vec<BackendValue>) -> PyResult<PyObject> {
        let floats: Vec<f64> = values
            .into_iter()
            .map(|v| v.as_float())
            .collect::<PyResult<Vec<f64>>>()?;

        Ok(PyArray1::from_vec(py, floats).into())
    }

    /// Convert a vector of floats to numpy array
    pub fn floats_to_numpy(py: Python, values: Vec<f64>) -> PyObject {
        PyArray1::from_vec(py, values).into()
    }
}

/// Type checking utilities
pub mod checks {
    use super::*;

    /// Check if a Python object is a float-like type
    pub fn is_float_like(obj: &Bound<'_, PyAny>) -> bool {
        obj.extract::<f64>().is_ok()
    }

    /// Check if a Python object is an `AutodiffScalar`
    #[cfg(feature = "burn-backend")]
    pub fn is_autodiff_scalar(obj: &Bound<'_, PyAny>) -> bool {
        obj.extract::<PyRef<PyAutodiffScalar>>().is_ok()
    }

    /// Check if a Python object is any supported numeric type
    pub fn is_numeric(obj: &Bound<'_, PyAny>) -> bool {
        if is_float_like(obj) {
            return true;
        }

        #[cfg(feature = "burn-backend")]
        if is_autodiff_scalar(obj) {
            return true;
        }

        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_backend_value_float() {
        // Note: We use Python::with_gil() which works with PyO3's auto-initialize feature.
        // Do NOT use prepare_freethreaded_python() here unless specifically targeting
        // experimental free-threaded Python 3.13t builds (which we currently don't).
        Python::with_gil(|py| {
            let float_obj = PyFloat::new(py, std::f64::consts::PI);
            let backend_val = BackendValue::from_py(&float_obj.as_borrowed()).unwrap();

            assert!(matches!(backend_val, BackendValue::Float(v) if (v - std::f64::consts::PI).abs() < f64::EPSILON));

            assert!((backend_val.as_float().unwrap() - std::f64::consts::PI).abs() < f64::EPSILON);
        });
    }
}
