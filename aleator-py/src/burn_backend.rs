//! Python bindings for Burn autodiff backend
//!
//! This module provides Python access to Aleator's automatic differentiation
//! capabilities through the Burn deep learning framework.

#[cfg(feature = "burn-backend")]
use aleator_core::backend::ComputeBackend;
#[cfg(feature = "burn-backend")]
use aleator_core::backend::burn::{BurnBackend, BurnTensor, GradientBackend};
#[cfg(feature = "burn-backend")]
use burn::backend::Autodiff;
#[cfg(feature = "burn-backend")]
use burn::backend::NdArray;
use pyo3::PyRef;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
#[cfg(feature = "burn-backend")]
use std::collections::HashMap;

/// Backend type for automatic differentiation
#[cfg(feature = "burn-backend")]
pub type AutodiffBackend = BurnBackend<Autodiff<NdArray<f64>>>;

/// Python wrapper for BurnTensor with gradient tracking
#[pyclass(name = "AutodiffScalar")]
#[derive(Clone)]
pub struct PyAutodiffScalar {
    #[cfg(feature = "burn-backend")]
    pub(crate) inner: Option<BurnTensor<Autodiff<NdArray<f64>>>>,
    #[cfg(not(feature = "burn-backend"))]
    _phantom: std::marker::PhantomData<()>,
}

impl PyAutodiffScalar {
    /// Create from a burn tensor (internal use)
    #[cfg(feature = "burn-backend")]
    pub fn new_from_tensor(tensor: BurnTensor<Autodiff<NdArray<f64>>>) -> Self {
        Self {
            inner: Some(tensor),
        }
    }
}

#[pymethods]
impl PyAutodiffScalar {
    /// Create a new scalar that requires gradients
    #[new]
    #[pyo3(signature = (value, requires_grad=true))]
    fn new(value: f64, requires_grad: bool) -> PyResult<Self> {
        #[cfg(feature = "burn-backend")]
        {
            let backend = AutodiffBackend::new();
            let tensor = backend.scalar(value);
            if requires_grad {
                let tensor_with_grad = backend.requires_grad(tensor);
                Ok(Self {
                    inner: Some(tensor_with_grad),
                })
            } else {
                Ok(Self { inner: Some(tensor) })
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
    pub fn value(&self) -> PyResult<f64> {
        #[cfg(feature = "burn-backend")]
        {
            match &self.inner {
                Some(tensor) => {
                    // Use as_scalar() method from TensorOps trait
                    use aleator_core::backend::TensorOps;
                    Ok(tensor.as_scalar())
                }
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
                Some(tensor) => {
                    use aleator_core::backend::TensorOps;
                    Ok(format!("AutodiffScalar({:.6})", tensor.as_scalar()))
                }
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
                (Some(a), Some(b)) => {
                    let backend = AutodiffBackend::new();
                    let result = backend.add(a, b);
                    Ok(Self { inner: Some(result) })
                }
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
                (Some(a), Some(b)) => {
                    let backend = AutodiffBackend::new();
                    let result = backend.sub(a, b);
                    Ok(Self { inner: Some(result) })
                }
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
                (Some(a), Some(b)) => {
                    let backend = AutodiffBackend::new();
                    let result = backend.mul(a, b);
                    Ok(Self { inner: Some(result) })
                }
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
                (Some(a), Some(b)) => {
                    let backend = AutodiffBackend::new();
                    let result = backend.div(a, b);
                    Ok(Self { inner: Some(result) })
                }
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
                Some(a) => {
                    let backend = AutodiffBackend::new();
                    let result = backend.neg(a);
                    Ok(Self { inner: Some(result) })
                }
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
                Some(a) => {
                    let backend = AutodiffBackend::new();
                    let result = backend.exp(a);
                    Ok(Self { inner: Some(result) })
                }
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
                Some(a) => {
                    let backend = AutodiffBackend::new();
                    let result = backend.log(a);
                    Ok(Self { inner: Some(result) })
                }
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
                Some(a) => {
                    let backend = AutodiffBackend::new();
                    let result = backend.sqrt(a);
                    Ok(Self { inner: Some(result) })
                }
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
    fn pow(&self, exponent: f64) -> PyResult<Self> {
        #[cfg(feature = "burn-backend")]
        {
            match &self.inner {
                Some(a) => {
                    let backend = AutodiffBackend::new();
                    let exp_tensor = backend.scalar(exponent);
                    let result = backend.pow(a, &exp_tensor);
                    Ok(Self { inner: Some(result) })
                }
                None => Err(PyRuntimeError::new_err("Scalar not initialized")),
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
                Some(a) => {
                    let backend = AutodiffBackend::new();
                    let result = backend.sin(a);
                    Ok(Self { inner: Some(result) })
                }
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
                Some(a) => {
                    let backend = AutodiffBackend::new();
                    let result = backend.cos(a);
                    Ok(Self { inner: Some(result) })
                }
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

/// Container for gradients after backward pass
#[pyclass(name = "Gradients")]
pub struct PyGradients {
    #[cfg(feature = "burn-backend")]
    grads: HashMap<String, f64>,
    #[cfg(not(feature = "burn-backend"))]
    _phantom: std::marker::PhantomData<()>,
}

#[pymethods]
impl PyGradients {
    #[allow(clippy::unused_self)]
    fn get(&self, name: &str) -> PyResult<Option<f64>> {
        #[cfg(feature = "burn-backend")]
        {
            Ok(self.grads.get(name).copied())
        }
        #[cfg(not(feature = "burn-backend"))]
        {
            let _ = name;
            Err(PyRuntimeError::new_err(
                "Burn backend not available. Install with burn-backend feature",
            ))
        }
    }

    #[allow(clippy::unused_self)]
    fn keys(&self) -> PyResult<Vec<String>> {
        #[cfg(feature = "burn-backend")]
        {
            Ok(self.grads.keys().cloned().collect())
        }
        #[cfg(not(feature = "burn-backend"))]
        {
            Err(PyRuntimeError::new_err(
                "Burn backend not available. Install with burn-backend feature",
            ))
        }
    }

    #[allow(clippy::unused_self)]
    fn all(&self) -> PyResult<std::collections::HashMap<String, f64>> {
        #[cfg(feature = "burn-backend")]
        {
            Ok(self.grads.clone())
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
            Ok(format!("Gradients({})", self.grads.len()))
        }
        #[cfg(not(feature = "burn-backend"))]
        {
            Ok("Gradients(unavailable - burn backend not enabled)".to_string())
        }
    }
}

/// Compute gradients with respect to scalar parameters
#[pyfunction]
#[allow(clippy::needless_pass_by_value)]
pub fn backward(
    scalar: PyRef<'_, PyAutodiffScalar>,
    wrt: Vec<(String, PyRef<'_, PyAutodiffScalar>)>,
) -> PyResult<PyGradients> {
    #[cfg(feature = "burn-backend")]
    {
        use aleator_core::backend::TensorOps;

        // Ensure the output is a scalar
        match &scalar.inner {
            Some(output) => {
                if !output.is_scalar() {
                    return Err(PyRuntimeError::new_err("Can only compute gradients of scalar outputs"));
                }

                // Create backend and compute gradients
                let backend = AutodiffBackend::new();
                let gradients = backend.backward(output.clone());

                // Extract gradients for each requested tensor
                let mut grads = HashMap::new();
                for (name, param) in &wrt {
                    if let Some(ref param_tensor) = param.inner {
                        if let Some(grad) = backend.grad(&gradients, param_tensor) {
                            grads.insert(name.clone(), grad.as_scalar());
                        }
                    }
                }

                Ok(PyGradients { grads })
            }
            None => Err(PyRuntimeError::new_err("Output scalar not initialized")),
        }
    }
    #[cfg(not(feature = "burn-backend"))]
    {
        let _ = (scalar, wrt);
        Err(PyRuntimeError::new_err(
            "Burn backend not available. Install with burn-backend feature",
        ))
    }
}

/// Check if the burn backend is available
#[pyfunction]
pub const fn is_burn_backend_available() -> bool {
    cfg!(feature = "burn-backend")
}
