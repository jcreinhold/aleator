//! Initialization method types for MCMC

use pyo3::prelude::*;

/// Base class for init methods (not directly instantiable)
#[pyclass(name = "InitMethod", subclass)]
pub struct PyInitMethod;

/// FromPrior initialization
#[pyclass(name = "FromPrior", extends = PyInitMethod)]
pub struct PyFromPrior;

#[pymethods]
impl PyFromPrior {
    #[new]
    pub fn new() -> (Self, PyInitMethod) {
        (PyFromPrior, PyInitMethod)
    }

    fn __repr__(&self) -> String {
        "InitMethod.FromPrior".to_string()
    }
}

/// FromValue initialization
#[pyclass(name = "FromValue", extends = PyInitMethod)]
pub struct PyFromValue {
    pub values: Vec<f64>,
}

#[pymethods]
impl PyFromValue {
    #[new]
    pub fn new(values: Vec<f64>) -> (Self, PyInitMethod) {
        (PyFromValue { values }, PyInitMethod)
    }

    fn __repr__(&self) -> String {
        format!("InitMethod.FromValue(values={:?})", self.values)
    }
}

/// Jittered initialization
#[pyclass(name = "Jittered", extends = PyInitMethod)]
pub struct PyJittered {
    pub scale: f64,
}

#[pymethods]
impl PyJittered {
    #[new]
    pub fn new(scale: f64) -> (Self, PyInitMethod) {
        (PyJittered { scale }, PyInitMethod)
    }

    fn __repr__(&self) -> String {
        format!("InitMethod.Jittered(scale={})", self.scale)
    }
}

/// Create InitMethod.FromPrior
#[pyfunction]
pub fn from_prior(py: Python<'_>) -> PyResult<PyObject> {
    let instance = PyFromPrior::new();
    Py::new(py, instance).map(|obj| obj.into_any()).map(|obj| obj.into())
}

/// Create InitMethod.FromValue
#[pyfunction]
pub fn from_value(py: Python<'_>, values: Vec<f64>) -> PyResult<PyObject> {
    let instance = PyFromValue::new(values);
    Py::new(py, instance).map(|obj| obj.into_any()).map(|obj| obj.into())
}

/// Create InitMethod.Jittered
#[pyfunction]
pub fn jittered(py: Python<'_>, scale: f64) -> PyResult<PyObject> {
    let instance = PyJittered::new(scale);
    Py::new(py, instance).map(|obj| obj.into_any()).map(|obj| obj.into())
}
