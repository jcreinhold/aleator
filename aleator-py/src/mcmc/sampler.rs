//! Metropolis-Hastings sampler implementation

use crate::error::inference_error_to_pyerr;
use crate::mcmc::config::PyMCMCConfig;
use crate::mcmc::context::PyMCMCContext;
use crate::mcmc::result::PyMCMCResult;
use aleator::context::{ContextError, MCMCContext as RustMCMCContext};
use aleator::inference::mcmc::{MCMCSampler, MetropolisHastings as RustMH};
use aleator_core::backend::NativeBackend;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::sync::{Arc, Mutex};

/// Metropolis-Hastings sampler
#[pyclass(name = "MetropolisHastings")]
pub struct PyMetropolisHastings {
    pub inner: Arc<Mutex<RustMH>>,
    step_size: f64,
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
            step_size,
        })
    }

    /// Get the step size
    #[getter]
    #[allow(clippy::missing_const_for_fn)]
    fn step_size(&self) -> PyResult<f64> {
        Ok(self.step_size)
    }

    /// Set the step size
    #[setter]
    fn set_step_size(&mut self, step_size: f64) -> PyResult<()> {
        if step_size <= 0.0 || !step_size.is_finite() {
            return Err(PyValueError::new_err("Step size must be positive and finite"));
        }
        // Recreate the MH sampler with new step size
        {
            let mut mh = self
                .inner
                .lock()
                .map_err(|_| PyRuntimeError::new_err("Failed to lock sampler"))?;
            *mh = RustMH::new(step_size).map_err(inference_error_to_pyerr)?;
        }
        self.step_size = step_size;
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
                |ctx: &mut RustMCMCContext<NativeBackend>| -> Result<f64, ContextError> {
                    // Acquire GIL only when calling Python
                    Python::with_gil(|py| {
                        // Create a temporary Python context wrapper using the unified API
                        let py_ctx = PyMCMCContext::from_native_mcmc_context(
                            std::ptr::from_mut(ctx),
                            std::ptr::from_ref::<NativeBackend<f64>>(ctx.backend()),
                        );

                        // Create Python object
                        let py_ctx_ref = Py::new(py, py_ctx)?;

                        // Call the Python program function
                        let result = program_wrapper.call1(py, (py_ctx_ref.clone_ref(py),))?;
                        let value: f64 = result.extract(py)?;

                        // Invalidate the context to prevent use after this scope
                        py_ctx_ref.borrow_mut(py).invalidate();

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
        format!("MetropolisHastings(step_size={})", self.step_size)
    }
}
