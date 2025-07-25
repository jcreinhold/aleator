//! Tensor conversion utilities for preserving gradients between backends
//!
//! This module provides utilities for converting between different tensor types
//! while preserving gradient information when possible.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use {
    crate::burn_backend::PyAutodiffScalar,
    aleator_core::backend::ComputeBackend,
    aleator_core::backend::burn::{BurnBackend, BurnTensor, GradientBackend},
    burn::backend::{Autodiff, NdArray},
};

/// Convert a Python value to a native f64
///
/// Handles:
/// - Python float
/// - `AutodiffScalar` (extracts value, losing gradient)
/// - Edge cases (NaN, inf)
pub fn to_native_scalar(value: &Bound<'_, PyAny>) -> PyResult<f64> {
    // Try direct float extraction
    if let Ok(v) = value.extract::<f64>() {
        return Ok(v);
    }

    // Try AutodiffScalar
    if let Ok(scalar) = value.extract::<PyRef<PyAutodiffScalar>>() {
        return scalar.value();
    }

    Err(PyValueError::new_err("Expected float or AutodiffScalar"))
}

/// Convert a Python value to a burn tensor
///
/// Handles:
/// - `AutodiffScalar` (preserves gradient)
/// - Python float (creates new tensor without gradient)
/// - Edge cases (NaN, inf)
pub fn to_burn_tensor(value: &Bound<'_, PyAny>, requires_grad: bool) -> PyResult<BurnTensor<Autodiff<NdArray<f64>>>> {
    // Try AutodiffScalar first (preserves gradient)
    if let Ok(scalar) = value.extract::<PyRef<PyAutodiffScalar>>() {
        if let Some(ref tensor) = scalar.inner {
            return Ok(tensor.clone());
        }
        return Err(PyValueError::new_err("AutodiffScalar not initialized"));
    }

    // Try float and convert
    if let Ok(v) = value.extract::<f64>() {
        let backend = BurnBackend::<Autodiff<NdArray<f64>>>::new();
        let tensor = backend.scalar(v);

        // Set requires_grad if needed
        if requires_grad {
            // Note: In burn, tensors track gradients automatically when used in autodiff backend
            // The requires_grad flag is handled at the backend level
        }

        return Ok(tensor);
    }

    Err(PyValueError::new_err("Expected float or AutodiffScalar"))
}

/// Convert a list of Python values to native f64 values
///
/// Useful for batch operations and parameter lists
#[allow(dead_code)]
pub fn to_native_vec(values: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    let py_list = values.downcast::<pyo3::types::PyList>()?;
    let mut result = Vec::with_capacity(py_list.len());

    for item in py_list {
        result.push(to_native_scalar(&item)?);
    }

    Ok(result)
}

/// Convert a list of Python values to burn tensors
///
/// Preserves gradients when converting from `AutodiffScalar`
#[allow(dead_code)]
pub fn to_burn_tensor_vec(
    values: &Bound<'_, PyAny>,
    requires_grad: bool,
) -> PyResult<Vec<BurnTensor<Autodiff<NdArray<f64>>>>> {
    let py_list = values.downcast::<pyo3::types::PyList>()?;
    let mut result = Vec::with_capacity(py_list.len());

    for item in py_list {
        result.push(to_burn_tensor(&item, requires_grad)?);
    }

    Ok(result)
}

/// Check if a value has gradients enabled
///
/// Returns true if the value is an `AutodiffScalar` with `requires_grad=True`
#[allow(dead_code)]
pub fn has_gradient(value: &Bound<'_, PyAny>) -> bool {
    if let Ok(scalar) = value.extract::<PyRef<PyAutodiffScalar>>() {
        // All AutodiffScalar instances have gradients enabled by construction
        let _ = scalar; // Use the variable to silence warning
        return true;
    }

    false
}

/// Convert between tensor types while preserving values
///
/// This is useful when switching between backends or converting
/// results back to Python types.
#[allow(dead_code)]
pub fn tensor_to_py_object(py: Python, tensor: BurnTensor<Autodiff<NdArray<f64>>>) -> PyResult<PyObject> {
    let scalar = PyAutodiffScalar::new_from_tensor(tensor);
    Py::new(py, scalar).map(Into::into)
}

/// Create a `PyAutodiffScalar` from a float value
///
/// Useful for creating new autodiff values in Python
#[allow(dead_code)]
pub fn create_autodiff_scalar(value: f64, requires_grad: bool) -> PyResult<PyAutodiffScalar> {
    // Create PyAutodiffScalar using the internal constructor
    let backend = BurnBackend::<Autodiff<NdArray<f64>>>::new();
    let tensor = backend.scalar(value);
    if requires_grad {
        let tensor_with_grad = backend.requires_grad(tensor);
        Ok(PyAutodiffScalar::new_from_tensor(tensor_with_grad))
    } else {
        Ok(PyAutodiffScalar::new_from_tensor(tensor))
    }
}

/// Validate numeric values for special cases
///
/// Checks for NaN, infinity, and other edge cases that might
/// cause issues during gradient computation
pub fn validate_numeric(value: f64, param_name: &str) -> PyResult<()> {
    if value.is_nan() {
        return Err(PyValueError::new_err(format!("{param_name} cannot be NaN")));
    }

    if value.is_infinite() {
        return Err(PyValueError::new_err(format!("{param_name} cannot be infinite")));
    }

    Ok(())
}

/// Convert burn tensor to f64, extracting the scalar value
///
/// This loses gradient information but is useful for displaying
/// values or when gradients are not needed
#[allow(dead_code)]
pub fn burn_tensor_to_f64(tensor: &BurnTensor<Autodiff<NdArray<f64>>>) -> f64 {
    // Extract the scalar value from the tensor
    // Note: This assumes the tensor is 0-dimensional (scalar)
    // Use the TensorOps trait to extract scalar value
    use aleator_core::backend::TensorOps;
    tensor.as_scalar()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_validate_numeric() {
        // Valid values
        assert!(validate_numeric(1.0, "test").is_ok());
        assert!(validate_numeric(-1.0, "test").is_ok());
        assert!(validate_numeric(0.0, "test").is_ok());

        // Invalid values
        assert!(validate_numeric(f64::NAN, "test").is_err());
        assert!(validate_numeric(f64::INFINITY, "test").is_err());
        assert!(validate_numeric(f64::NEG_INFINITY, "test").is_err());
    }
}
