//! Metropolis-Hastings sampler implementation with adaptive capabilities.
//!
//! Design rationale:
//! - **No Arc<Mutex<>>**: The sampler is immutable during sampling, eliminating lock overhead
//! - **Clear API**: Matches user expectations from PyMC3/Stan with adaptive variants
//! - **Performance**: Zero-copy where possible, minimal Python/Rust boundary crossings
//! - **Safety**: Proper context lifetime management prevents use-after-free

use crate::error::inference_error_to_pyerr;
use crate::mcmc::config::PyMCMCConfig;
use crate::mcmc::context::PyMCMCContext;
use crate::mcmc::result::PyMCMCResult;
use aleator::ContextError;
use aleator::metropolis_hastings::{MCMCContext as RustContext, MCMCSampler, MetropolisHastings as RustMH};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyType;

/// Metropolis-Hastings sampler with optional adaptive multivariate proposals.
///
/// Why frozen=true: Samplers are configured once and used many times.
/// Mutation after creation would be surprising and thread-unsafe.
#[pyclass(name = "MetropolisHastings", frozen)]
pub struct PyMetropolisHastings {
    /// The Rust sampler - owned, not wrapped in Arc<Mutex<>>
    /// Why: Immutable after creation, no need for synchronization overhead
    inner: RustMH,
    /// Cached for property access without reaching into inner
    step_size: f64,
    /// Whether adaptive mode is enabled
    use_adaptive: bool,
}

#[pymethods]
impl PyMetropolisHastings {
    /// Create a new Metropolis-Hastings sampler.
    ///
    /// Why keyword-only adaptive parameter:
    /// - Prevents accidental MetropolisHastings(0.1, True) confusion
    /// - Makes intent explicit in user code
    /// - Follows Python conventions (see sklearn, torch APIs)
    #[new]
    #[pyo3(signature = (step_size, *, adaptive=false))]
    pub fn new(step_size: f64, adaptive: bool) -> PyResult<Self> {
        // Early validation with clear error message
        if step_size <= 0.0 || !step_size.is_finite() {
            return Err(PyValueError::new_err(format!(
                "step_size must be positive and finite (got {step_size})"
            )));
        }

        // Build sampler using Rust's builder pattern
        let mut sampler = RustMH::new(step_size).map_err(inference_error_to_pyerr)?;

        if adaptive {
            sampler = sampler.with_adaptive(true);
        }

        Ok(Self {
            inner: sampler,
            step_size,
            use_adaptive: adaptive,
        })
    }

    /// Create an adaptive sampler with automatic tuning.
    ///
    /// Why a classmethod:
    /// - Clear intent: "I want full automation"
    /// - No ambiguous parameters (what would `step_size=None` mean?)
    /// - Matches pattern from other libraries (`torch.zeros`, `np.arange`)
    ///
    /// What it does:
    /// 1. Runs pilot chains to find optimal step size
    /// 2. Enables multivariate proposals (RAM algorithm)
    /// 3. Adapts during warmup using Robbins-Monro
    ///
    /// When to use:
    /// - Unknown model complexity
    /// - Correlated parameters suspected
    /// - Development/exploration phase
    #[classmethod]
    pub fn adaptive(_cls: &Bound<'_, PyType>) -> PyResult<Self> {
        let sampler = RustMH::adaptive().map_err(inference_error_to_pyerr)?;

        Ok(Self {
            inner: sampler,
            step_size: 0.0, // Sentinel for auto-tuned
            use_adaptive: true,
        })
    }

    /// Get the step size.
    ///
    /// Returns 0.0 for auto-tuned samplers to indicate "automatic".
    /// Why not None: Avoids Option<f64> complexity in Python API.
    #[getter]
    fn step_size(&self) -> f64 {
        self.step_size
    }

    /// Whether adaptive multivariate proposals are enabled.
    #[getter]
    fn is_adaptive(&self) -> bool {
        self.use_adaptive
    }

    /// Run MCMC sampling.
    ///
    /// Why we release the GIL:
    /// - MCMC is CPU-intensive, benefits from true parallelism
    /// - Multiple chains can run on different cores
    /// - Python threads can continue during sampling
    ///
    /// Context lifetime management:
    /// - Create temporary Python context for each program call
    /// - Invalidate immediately after use
    /// - Prevents segfaults from retained references
    #[allow(clippy::needless_pass_by_value)] // PyObject is moved into closure
    pub fn sample(&self, py: Python<'_>, program: PyObject, config: &PyMCMCConfig) -> PyResult<PyMCMCResult> {
        // Clone cheaply - RustMH is designed for this pattern
        let sampler = self.inner.clone();
        let config = config.inner.clone();

        // Release GIL for the main computation
        let result = py.allow_threads(|| {
            sampler.sample(
                |ctx: &mut RustContext| -> Result<f64, ContextError> {
                    // Only hold GIL during Python callback
                    Python::with_gil(|py| {
                        // Safety: Create context with limited lifetime
                        let py_ctx = PyMCMCContext::from_native_context(std::ptr::from_mut(ctx));
                        let py_ctx_obj = Py::new(py, py_ctx)?;

                        // Call model function
                        let result = program.call1(py, (py_ctx_obj.clone_ref(py),))?;
                        let value: f64 = result.extract(py)?;

                        // Critical: Invalidate before scope exit
                        py_ctx_obj.borrow_mut(py).invalidate();
                        drop(py_ctx_obj);

                        Ok(value)
                    })
                    .map_err(|e: PyErr| {
                        Python::with_gil(|py| e.print(py));
                        ContextError::Custom("Python program execution failed".to_string())
                    })
                },
                config,
            )
        });

        result
            .map(|r| PyMCMCResult { inner: r })
            .map_err(inference_error_to_pyerr)
    }

    /// Human-readable representation.
    ///
    /// Examples:
    /// - `MetropolisHastings(step_size=0.1)`
    /// - `MetropolisHastings(step_size=0.1`, adaptive=True)
    /// - `MetropolisHastings.adaptive()`
    fn __repr__(&self) -> String {
        match (self.use_adaptive, self.step_size) {
            (true, 0.0) => "MetropolisHastings.adaptive()".to_string(),
            (true, s) => format!("MetropolisHastings(step_size={s}, adaptive=True)"),
            (false, s) => format!("MetropolisHastings(step_size={s})"),
        }
    }
}
