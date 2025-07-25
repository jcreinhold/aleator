//! Burn backend types for automatic differentiation

use aleator_core::backend::{ComputeBackend as ComputeBackendTrait, TensorOps, burn::BurnBackend};
use burn::backend::{Autodiff, NdArray};
use numpy::{IntoPyArray, PyArray1, PyArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::collections::HashMap;

/// Re-export required types
pub use aleator_core::backend::burn::{BurnTensor, GradientBackend};

/// Type alias for the autodiff backend we use
pub type AutodiffBackend = BurnBackend<Autodiff<NdArray<f64>>>;

/// Python wrapper for BurnTensor with gradient tracking
#[pyclass(name = "AutodiffScalar")]
#[derive(Clone)]
pub struct PyAutodiffScalar {
    pub(crate) inner: Option<BurnTensor<Autodiff<NdArray<f64>>>>,
}

impl PyAutodiffScalar {
    /// Create from a burn tensor (internal use)
    pub fn new_from_tensor(tensor: BurnTensor<Autodiff<NdArray<f64>>>) -> Self {
        Self { inner: Some(tensor) }
    }
}

#[pymethods]
impl PyAutodiffScalar {
    /// Create a new scalar that requires gradients
    #[new]
    #[pyo3(signature = (value, requires_grad=true))]
    fn new(value: f64, requires_grad: bool) -> PyResult<Self> {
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

    /// Get the scalar value
    pub fn value(&self) -> PyResult<f64> {
        match &self.inner {
            Some(tensor) => {
                // Use as_scalar() method from TensorOps trait
                use aleator_core::backend::TensorOps;
                Ok(tensor.as_scalar())
            }
            None => Err(PyRuntimeError::new_err("Scalar not initialized")),
        }
    }

    #[allow(clippy::unused_self)]
    fn __repr__(&self) -> PyResult<String> {
        match &self.inner {
            Some(tensor) => {
                use aleator_core::backend::TensorOps;
                Ok(format!("AutodiffScalar({:.6})", tensor.as_scalar()))
            }
            None => Ok("AutodiffScalar(uninitialized)".to_string()),
        }
    }

    // Arithmetic operations
    #[allow(clippy::unused_self)]
    fn __add__(&self, other: &Self) -> PyResult<Self> {
        match (&self.inner, &other.inner) {
            (Some(a), Some(b)) => {
                let backend = AutodiffBackend::new();
                let result = backend.add(a, b);
                Ok(Self::new_from_tensor(result))
            }
            _ => Err(PyRuntimeError::new_err("Cannot operate on uninitialized scalars")),
        }
    }

    #[allow(clippy::unused_self)]
    fn __sub__(&self, other: &Self) -> PyResult<Self> {
        match (&self.inner, &other.inner) {
            (Some(a), Some(b)) => {
                let backend = AutodiffBackend::new();
                let result = backend.sub(a, b);
                Ok(Self::new_from_tensor(result))
            }
            _ => Err(PyRuntimeError::new_err("Cannot operate on uninitialized scalars")),
        }
    }

    #[allow(clippy::unused_self)]
    fn __mul__(&self, other: &Self) -> PyResult<Self> {
        match (&self.inner, &other.inner) {
            (Some(a), Some(b)) => {
                let backend = AutodiffBackend::new();
                let result = backend.mul(a, b);
                Ok(Self::new_from_tensor(result))
            }
            _ => Err(PyRuntimeError::new_err("Cannot operate on uninitialized scalars")),
        }
    }

    #[allow(clippy::unused_self)]
    fn __truediv__(&self, other: &Self) -> PyResult<Self> {
        match (&self.inner, &other.inner) {
            (Some(a), Some(b)) => {
                let backend = AutodiffBackend::new();
                let result = backend.div(a, b);
                Ok(Self::new_from_tensor(result))
            }
            _ => Err(PyRuntimeError::new_err("Cannot operate on uninitialized scalars")),
        }
    }

    #[allow(clippy::unused_self)]
    fn __neg__(&self) -> PyResult<Self> {
        match &self.inner {
            Some(tensor) => {
                let backend = AutodiffBackend::new();
                let result = backend.neg(tensor);
                Ok(Self::new_from_tensor(result))
            }
            None => Err(PyRuntimeError::new_err("Cannot negate uninitialized scalar")),
        }
    }

    // Mathematical functions
    #[allow(clippy::unused_self)]
    fn exp(&self) -> PyResult<Self> {
        match &self.inner {
            Some(tensor) => {
                let backend = AutodiffBackend::new();
                let result = backend.exp(tensor);
                Ok(Self::new_from_tensor(result))
            }
            None => Err(PyRuntimeError::new_err("Cannot compute exp of uninitialized scalar")),
        }
    }

    #[allow(clippy::unused_self)]
    fn log(&self) -> PyResult<Self> {
        match &self.inner {
            Some(tensor) => {
                let backend = AutodiffBackend::new();
                let result = backend.log(tensor);
                Ok(Self::new_from_tensor(result))
            }
            None => Err(PyRuntimeError::new_err("Cannot compute log of uninitialized scalar")),
        }
    }

    #[allow(clippy::unused_self)]
    fn sqrt(&self) -> PyResult<Self> {
        match &self.inner {
            Some(tensor) => {
                let backend = AutodiffBackend::new();
                let result = backend.sqrt(tensor);
                Ok(Self::new_from_tensor(result))
            }
            None => Err(PyRuntimeError::new_err("Cannot compute sqrt of uninitialized scalar")),
        }
    }

    #[allow(clippy::unused_self)]
    fn pow(&self, exponent: f64) -> PyResult<Self> {
        match &self.inner {
            Some(tensor) => {
                let backend = AutodiffBackend::new();
                let exp_tensor = backend.scalar(exponent);
                let result = backend.pow(tensor, &exp_tensor);
                Ok(Self::new_from_tensor(result))
            }
            None => Err(PyRuntimeError::new_err("Cannot compute pow of uninitialized scalar")),
        }
    }

    #[allow(clippy::unused_self)]
    fn sin(&self) -> PyResult<Self> {
        match &self.inner {
            Some(tensor) => {
                let backend = AutodiffBackend::new();
                let result = backend.sin(tensor);
                Ok(Self::new_from_tensor(result))
            }
            None => Err(PyRuntimeError::new_err("Cannot compute sin of uninitialized scalar")),
        }
    }

    #[allow(clippy::unused_self)]
    fn cos(&self) -> PyResult<Self> {
        match &self.inner {
            Some(tensor) => {
                let backend = AutodiffBackend::new();
                let result = backend.cos(tensor);
                Ok(Self::new_from_tensor(result))
            }
            None => Err(PyRuntimeError::new_err("Cannot compute cos of uninitialized scalar")),
        }
    }
}

/// Python wrapper for gradient storage
#[pyclass(name = "Gradients")]
pub struct PyGradients {
    inner: HashMap<String, f64>,
}

#[pymethods]
impl PyGradients {
    /// Get gradient for a specific variable
    fn get(&self, name: &str) -> PyResult<f64> {
        self.inner
            .get(name)
            .copied()
            .ok_or_else(|| PyValueError::new_err(format!("No gradient found for '{name}'")))
    }

    /// Get all gradients as a dictionary
    fn all(&self) -> HashMap<String, f64> {
        self.inner.clone()
    }

    /// Get list of all variable names
    fn keys(&self) -> Vec<String> {
        self.inner.keys().cloned().collect()
    }

    fn __repr__(&self) -> String {
        let items: Vec<String> = self.inner.iter().map(|(k, v)| format!("{k}: {v:.6}")).collect();
        format!("Gradients({{{}}})", items.join(", "))
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __contains__(&self, name: &str) -> bool {
        self.inner.contains_key(name)
    }
}

/// Compute gradients via automatic differentiation
///
/// Args:
///     output: The scalar output to differentiate (must be AutodiffScalar)
///     inputs: List of (name, AutodiffScalar) tuples to compute gradients for
///
/// Returns:
///     Gradients object containing the computed gradients
///
/// Example:
///     >>> x = aleator.AutodiffScalar(2.0)
///     >>> y = aleator.AutodiffScalar(3.0)
///     >>> z = x * y
///     >>> grads = aleator.backward(z, [("x", x), ("y", y)])
///     >>> grads.get("x")  # dz/dx = y = 3.0
#[pyfunction]
#[pyo3(signature = (output, inputs))]
pub fn backward<'py>(
    output: &Bound<'py, PyAutodiffScalar>,
    inputs: &Bound<'py, pyo3::types::PyList>,
) -> PyResult<PyGradients> {
    // Extract the output tensor
    let output_tensor = output
        .borrow()
        .inner
        .as_ref()
        .ok_or_else(|| PyRuntimeError::new_err("Output scalar not initialized"))?
        .clone();

    // Collect input tensors
    let mut input_tensors = Vec::new();
    let mut names = Vec::new();

    // Parse the list of tuples
    for item in inputs.iter() {
        let tuple = item.downcast::<pyo3::types::PyTuple>()?;
        if tuple.len() != 2 {
            return Err(PyValueError::new_err("Each input must be a (name, scalar) tuple"));
        }

        let name_obj = tuple.get_item(0)?;
        let name: String = name_obj.extract()?;
        let scalar = tuple.get_item(1)?;
        let input = scalar.extract::<PyRef<PyAutodiffScalar>>()?;

        let tensor = input
            .inner
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err(format!("Input '{name}' not initialized")))?
            .clone();
        input_tensors.push(tensor);
        names.push(name);
    }

    // Compute gradients
    let backend = AutodiffBackend::new();
    let grads = backend.backward(output_tensor);

    // Extract scalar gradients
    let mut grad_map = HashMap::new();
    for (i, name) in names.into_iter().enumerate() {
        if let Some(grad_tensor) = backend.grad(&grads, &input_tensors[i]) {
            let grad_value = grad_tensor.as_scalar();
            grad_map.insert(name, grad_value);
        }
    }

    Ok(PyGradients { inner: grad_map })
}

/// Convert a Python array to burn tensor
#[allow(dead_code)]
pub fn array_to_burn_tensor<'py>(
    _py: Python<'py>,
    array: &Bound<'py, PyArray1<f64>>,
    requires_grad: bool,
) -> PyResult<BurnTensor<Autodiff<NdArray<f64>>>> {
    let data = array.to_vec()?;
    let backend = AutodiffBackend::new();

    // Create tensor from slice
    let shape = [data.len()];
    let tensor = backend.create_from_slice(&data, &shape);

    if requires_grad {
        Ok(backend.requires_grad(tensor))
    } else {
        Ok(tensor)
    }
}

/// Convert burn tensor to Python array
#[allow(dead_code)]
pub fn burn_tensor_to_array<'py>(
    py: Python<'py>,
    tensor: &BurnTensor<Autodiff<NdArray<f64>>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    // For now, we'll convert to a 1D array
    // In the future, we might want to handle multi-dimensional tensors

    // Get the data as a vec - this is a simplified version
    // Real implementation would need to handle arbitrary shapes
    let value = tensor.as_scalar();
    Ok(vec![value].into_pyarray(py))
}
