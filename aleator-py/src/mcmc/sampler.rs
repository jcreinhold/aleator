//! Metropolis-Hastings sampler implementation

use crate::error::inference_error_to_pyerr;
use crate::mcmc::config::PyMCMCConfig;
use crate::mcmc::context::PyMCMCContext;
use crate::mcmc::result::PyMCMCResult;
use aleator::context::{Context as RustContext, ContextError};
use aleator::inference::mcmc::{MCMCSampler, MetropolisHastings as RustMH};
use aleator_core::backend::SimpleBackend;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::sync::{Arc, Mutex};

/// Metropolis-Hastings sampler
#[pyclass(name = "MetropolisHastings")]
pub struct PyMetropolisHastings {
    pub inner: Arc<Mutex<RustMH>>,
}

#[pymethods]
impl PyMetropolisHastings {
    #[new]
    pub fn new(step_size: f64) -> PyResult<Self> {
        if step_size <= 0.0 || !step_size.is_finite() {
            return Err(PyValueError::new_err("Step size must be positive and finite"));
        }
        Ok(Self {
            inner: Arc::new(Mutex::new(RustMH::new(step_size).map_err(inference_error_to_pyerr)?)),
        })
    }

    /// Get the step size
    #[getter]
    fn step_size(&self) -> PyResult<f64> {
        let mh = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Failed to lock sampler"))?;
        Ok(mh.step_size())
    }

    /// Set the step size
    #[setter]
    fn set_step_size(&self, step_size: f64) -> PyResult<()> {
        if step_size <= 0.0 || !step_size.is_finite() {
            return Err(PyValueError::new_err("Step size must be positive and finite"));
        }
        let _ = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Failed to lock sampler"))?
            .set_step_size(step_size);
        Ok(())
    }

    /// Run MCMC sampling
    #[allow(clippy::needless_pass_by_value)]
    pub fn sample(&self, py: Python<'_>, program: PyObject, config: &PyMCMCConfig) -> PyResult<PyMCMCResult> {
        let mh = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Failed to lock sampler"))?;

        let mh_clone = (*mh).clone();
        drop(mh);

        // Create a thread-safe wrapper for the Python program
        let program_wrapper = Arc::new(program);

        // Run sampling using the standard Rust implementation
        // The key fix is to ensure we release the GIL during computation
        let result = py.allow_threads(|| {
            mh_clone.sample(
                |ctx: &mut RustContext<SimpleBackend>| -> Result<f64, ContextError> {
                    // Acquire GIL only when calling Python
                    Python::with_gil(|py| {
                        // Create a temporary Python context wrapper
                        let py_ctx = PyMCMCContext {
                            ctx_ptr: std::ptr::from_mut(ctx),
                        };

                        // Create Python object
                        let py_ctx_ref = Py::new(py, py_ctx)?;

                        // Call the Python program function
                        let result = program_wrapper.call1(py, (py_ctx_ref.clone_ref(py),))?;
                        let value: f64 = result.extract(py)?;

                        // Explicitly drop the Python object while we still have the GIL
                        // This ensures it's dropped on the same thread that created it
                        drop(py_ctx_ref);

                        Ok(value)
                    })
                    .map_err(|e: PyErr| {
                        Python::with_gil(|py| {
                            e.print(py);
                        });
                        ContextError::InvalidLogProb(f64::NAN)
                    })
                },
                config.inner.clone(),
            )
        });

        result
            .map(|r| PyMCMCResult { inner: r })
            .map_err(inference_error_to_pyerr)
    }

    fn __repr__(&self) -> String {
        match self.inner.lock() {
            Ok(mh) => format!("MetropolisHastings(step_size={})", mh.step_size()),
            Err(_) => "MetropolisHastings(<locked>)".to_string(),
        }
    }
}
