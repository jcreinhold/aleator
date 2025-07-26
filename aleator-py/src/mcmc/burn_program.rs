//! Python program wrapper for burn backend
//!
//! This module provides a way to wrap Python callables as Rust Programs
//! that can be used with HMC and other gradient-based inference methods.

use crate::mcmc::context::PyMCMCContext;
use aleator::context::{Context, ContextError};
use aleator::inference::Program;
use aleator_core::backend::burn::BurnBackend;
use burn::backend::{Autodiff, NdArray};
use pyo3::prelude::*;
use std::cell::RefCell;
use std::sync::Arc;

thread_local! {
    static PARAMETER_NAMES: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

/// Python program wrapper for burn backend
///
/// This struct wraps a Python callable to implement the Rust Program trait,
/// allowing Python functions to be used with gradient-based inference methods.
///
/// The callable must accept a single `MCMCContext` argument and define a
/// probabilistic model using `sample()` and `observe()` calls.
#[derive(Clone)]
pub struct PyBurnProgram {
    pub callable: Arc<PyObject>,
}

impl PyBurnProgram {
    pub fn new(callable: PyObject) -> Self {
        Self {
            callable: Arc::new(callable),
        }
    }
}

impl Program<BurnBackend<Autodiff<NdArray<f64>>>> for PyBurnProgram {
    type Output = ();

    #[allow(clippy::significant_drop_tightening)] // Need to hold the guard while iterating
    fn call(&self, ctx: &mut Context<BurnBackend<Autodiff<NdArray<f64>>>>) -> Result<Self::Output, ContextError> {
        // Clear parameter names at the start
        PARAMETER_NAMES.with(|names| names.borrow_mut().clear());

        // Execute the Python callable with the unified context
        Python::with_gil(|py| -> Result<(), ContextError> {
            // Create PyMCMCContext wrapping the Rust context
            // Safety: The context pointer is valid for the duration of this call
            let py_ctx = PyMCMCContext::from_burn_context(
                std::ptr::from_mut(ctx),
                std::ptr::from_ref::<BurnBackend<Autodiff<NdArray<f64>>>>(ctx.backend()),
            );

            // Create Python object
            let py_ctx_obj = Py::new(py, py_ctx)
                .map_err(|e| ContextError::NumericalInstability(format!("Failed to create Python context: {e}")))?;

            // Call the Python function
            let result = self.callable.call1(py, (py_ctx_obj.clone_ref(py),));

            // Invalidate the context immediately after use
            py_ctx_obj.borrow_mut(py).invalidate();

            // Handle Python errors
            match result {
                Ok(_) => Ok(()),
                Err(e) => {
                    // Convert Python exception to ContextError
                    let error_msg = e.to_string();
                    Err(ContextError::NumericalInstability(format!(
                        "Python model error: {error_msg}"
                    )))
                }
            }
        })?;

        // Extract parameter names from the trace for HMC result processing
        {
            let trace = ctx.trace();
            let trace_guard = trace.read().unwrap();
            let sites = trace_guard.sites();

            PARAMETER_NAMES.with(|names| {
                let mut names_mut = names.borrow_mut();
                for (addr, site) in sites {
                    if !site.as_ref().is_observed {
                        names_mut.push(addr.to_string());
                    }
                }
            });
        } // Drop trace_guard here to release the read lock early

        Ok(())
    }
}

/// Create a burn program from a Python callable
///
/// This is a helper function that creates a `PyBurnProgram` wrapper.
/// Currently not exposed to Python as HMC handles this internally.
#[allow(dead_code)]
pub fn create_burn_program(callable: PyObject) -> PyBurnProgram {
    PyBurnProgram::new(callable)
}

/// Get the current parameter names (temporary helper for HMC)
pub fn get_parameter_names() -> Vec<String> {
    PARAMETER_NAMES.with(|names| names.borrow().clone())
}
