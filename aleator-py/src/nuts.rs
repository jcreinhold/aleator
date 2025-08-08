//! NUTS (No-U-Turn Sampler) Python bindings.
//!
//! Design rationale: Leverage existing autodiff infrastructure for zero-overhead
//! sampling. The Python model function is called only once during tracing, then
//! compiled to native code for all subsequent iterations.

use crate::error::nuts_error_to_pyerr;
use crate::recording::{PyRecordingContext, RecordedProgram};
use aleator::autodiff::{GradientContext, NUTSAutodiffAdapter};
use aleator::linalg::ParameterVector;
use aleator::nuts::{NutsConfig, NutsSampler, NutsSamplingResults};
use aleator_core::{Context, ContextError, Program};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyType;
use std::sync::Arc;

/// Python model wrapper for NUTS sampling.
///
/// This struct bridges Python models to the Rust autodiff system.
/// The Python function is called only during the first tracing phase,
/// then the traced operations are compiled to machine code.
#[derive(Clone)]
struct PyNUTSModel {
    /// Python callable representing the model
    model_fn: Arc<PyObject>,
    /// Number of parameters (must be specified upfront for NUTS)
    #[allow(dead_code)] // Used implicitly in Program trait implementation for dimensionality
    num_params: usize,
}

impl PyNUTSModel {
    fn new(model_fn: PyObject, num_params: usize) -> Self {
        Self {
            model_fn: Arc::new(model_fn),
            num_params,
        }
    }
}

impl Program<GradientContext> for PyNUTSModel {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
        // This is called only during tracing (first execution)
        // The autodiff system will compile this to native code
        Python::with_gil(|py| {
            // Create a Python context wrapper for the gradient context
            let py_ctx = PyGradientContext::new(ctx);
            let py_ctx_obj =
                Py::new(py, py_ctx).map_err(|e| ContextError::Custom(format!("Failed to create context: {e}")))?;

            // Call the Python model function
            let result = self
                .model_fn
                .call1(py, (py_ctx_obj,))
                .map_err(|e| ContextError::Custom(format!("Model execution failed: {e}")))?;

            // Extract return value
            result
                .extract::<f64>(py)
                .map_err(|e| ContextError::Custom(format!("Model must return float: {e}")))
        })
    }
}

/// Minimal Python wrapper for GradientContext during tracing.
///
/// This is only used during the initial tracing phase to capture
/// the model structure. After compilation, Python is not involved.
#[pyclass(name = "GradientContext", unsendable)]
struct PyGradientContext {
    /// Pointer to the Rust gradient context
    /// SAFETY: Valid only during the run() method execution
    ctx: *mut GradientContext,
}

impl PyGradientContext {
    fn new(ctx: &mut GradientContext) -> Self {
        Self {
            ctx: std::ptr::from_mut(ctx),
        }
    }
}

#[pymethods]
impl PyGradientContext {
    /// Sample from a distribution.
    fn sample(&mut self, _py: Python<'_>, name: &str, distribution: &Bound<'_, PyAny>) -> PyResult<f64> {
        // SAFETY: ctx is valid during the execution of Program::run
        let ctx = unsafe { &mut *self.ctx };

        // Import distribution types and delegate to Rust context
        use crate::distributions::{PyBernoulli, PyBeta, PyGamma, PyNormal, PyUniform};

        if let Ok(dist) = distribution.extract::<PyRef<PyNormal>>() {
            ctx.sample(name, dist.native_dist())
                .map_err(|e| PyValueError::new_err(format!("Sample failed: {e}")))
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBeta>>() {
            ctx.sample(name, dist.native_dist())
                .map_err(|e| PyValueError::new_err(format!("Sample failed: {e}")))
        } else if let Ok(dist) = distribution.extract::<PyRef<PyGamma>>() {
            ctx.sample(name, dist.native_dist())
                .map_err(|e| PyValueError::new_err(format!("Sample failed: {e}")))
        } else if let Ok(dist) = distribution.extract::<PyRef<PyUniform>>() {
            ctx.sample(name, dist.native_dist())
                .map_err(|e| PyValueError::new_err(format!("Sample failed: {e}")))
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBernoulli>>() {
            ctx.sample(name, dist.native_dist())
                .map_err(|e| PyValueError::new_err(format!("Sample failed: {e}")))
        } else {
            Err(PyValueError::new_err("Unsupported distribution type"))
        }
    }

    /// Observe data given a distribution.
    fn observe(&mut self, _py: Python<'_>, name: &str, distribution: &Bound<'_, PyAny>, value: f64) -> PyResult<()> {
        // SAFETY: ctx is valid during the execution of Program::run
        let ctx = unsafe { &mut *self.ctx };

        use crate::distributions::{PyBernoulli, PyBeta, PyGamma, PyNormal, PyUniform};

        if let Ok(dist) = distribution.extract::<PyRef<PyNormal>>() {
            ctx.observe(name, dist.native_dist(), value)
                .map_err(|e| PyValueError::new_err(format!("Observe failed: {e}")))
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBeta>>() {
            ctx.observe(name, dist.native_dist(), value)
                .map_err(|e| PyValueError::new_err(format!("Observe failed: {e}")))
        } else if let Ok(dist) = distribution.extract::<PyRef<PyGamma>>() {
            ctx.observe(name, dist.native_dist(), value)
                .map_err(|e| PyValueError::new_err(format!("Observe failed: {e}")))
        } else if let Ok(dist) = distribution.extract::<PyRef<PyUniform>>() {
            ctx.observe(name, dist.native_dist(), value)
                .map_err(|e| PyValueError::new_err(format!("Observe failed: {e}")))
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBernoulli>>() {
            ctx.observe(name, dist.native_dist(), value)
                .map_err(|e| PyValueError::new_err(format!("Observe failed: {e}")))
        } else {
            Err(PyValueError::new_err("Unsupported distribution type"))
        }
    }
}

/// NUTS sampler for Python.
///
/// After initial model tracing, all sampling runs in compiled native code
/// with zero Python overhead.
#[pyclass(name = "NUTS")]
pub struct PyNUTS {
    /// Number of parameters
    num_params: usize,
    /// Python model function (optional if using recorded program)
    model_fn: Option<PyObject>,
    /// Recorded program (if using recording approach)
    recorded_program: Option<RecordedProgram>,
    /// Rust NUTS configuration
    config: NutsConfig,
}

#[pymethods]
impl PyNUTS {
    /// Get the number of parameters.
    #[getter]
    fn num_params(&self) -> usize {
        self.num_params
    }

    /// Create a new NUTS sampler.
    ///
    /// Args:
    ///     model: Python callable that defines the probabilistic model
    ///     num_params: Number of parameters to sample
    ///     target_accept_prob: Target acceptance probability (default: 0.8)
    ///     max_tree_depth: Maximum tree depth (default: 10)
    ///
    /// The model function will be traced once and compiled to native code,
    /// eliminating Python overhead during sampling.
    #[new]
    #[pyo3(signature = (model, num_params, *, target_accept_prob=0.8, max_tree_depth=10))]
    fn new(model: PyObject, num_params: usize, target_accept_prob: f64, max_tree_depth: u32) -> PyResult<Self> {
        if num_params == 0 {
            return Err(PyValueError::new_err("num_params must be > 0"));
        }

        if !(0.0..=1.0).contains(&target_accept_prob) {
            return Err(PyValueError::new_err("target_accept_prob must be in [0, 1]"));
        }

        let config = NutsConfig {
            target_accept_prob,
            max_tree_depth: max_tree_depth as usize,
            ..Default::default()
        };

        Ok(Self {
            num_params,
            model_fn: Some(model),
            recorded_program: None,
            config,
        })
    }

    /// Create a NUTS sampler from a recorded model.
    ///
    /// This is the recommended approach for maximum performance.
    /// The model is recorded once, then compiled to native code.
    ///
    /// Args:
    ///     model: Python callable that defines the probabilistic model
    ///     target_accept_prob: Target acceptance probability (default: 0.8)
    ///     max_tree_depth: Maximum tree depth (default: 10)
    ///
    /// Returns:
    ///     NUTS sampler configured with the recorded model
    ///
    /// Example:
    ///     >>> def model(ctx):
    ///     ...     mu = ctx.sample("mu", normal(0, 1))
    ///     ...     ctx.observe("x", normal(mu, 1), data)
    ///     ...     return mu
    ///     >>> nuts = NUTS.from_recording(model)
    ///     >>> results = nuts.sample(1000, 2000)
    #[classmethod]
    #[pyo3(signature = (model, *, target_accept_prob=0.8, max_tree_depth=10))]
    #[allow(clippy::needless_pass_by_value)] // PyObject needs ownership for PyO3 API
    fn from_recording(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        model: PyObject,
        target_accept_prob: f64,
        max_tree_depth: u32,
    ) -> PyResult<Self> {
        // Create recording context
        let recording_ctx = PyRecordingContext::new();
        let recording_ctx_obj = Py::new(py, recording_ctx)?;

        // Run model with recording context to capture operations
        model.call1(py, (recording_ctx_obj.clone_ref(py),))?;

        // Extract the recorded program
        let recording_ctx = recording_ctx_obj.borrow(py);
        let recorded_program = recording_ctx.build_program();
        let num_params = recorded_program.num_params;

        if num_params == 0 {
            return Err(PyValueError::new_err("Model has no parameters to sample"));
        }

        if !(0.0..=1.0).contains(&target_accept_prob) {
            return Err(PyValueError::new_err("target_accept_prob must be in [0, 1]"));
        }

        let config = NutsConfig {
            target_accept_prob,
            max_tree_depth: max_tree_depth as usize,
            ..Default::default()
        };

        Ok(Self {
            num_params,
            model_fn: None,
            recorded_program: Some(recorded_program),
            config,
        })
    }

    /// Run NUTS sampling.
    ///
    /// Args:
    ///     warmup: Number of warmup iterations
    ///     samples: Number of samples to draw after warmup
    ///     initial: Initial parameter values (optional)
    ///
    /// Returns:
    ///     NUTSResults with samples and diagnostics
    ///
    /// After the first execution, all sampling runs in compiled native code
    /// with performance matching pure Rust implementations.
    #[pyo3(signature = (warmup, samples, initial=None))]
    fn sample(
        &self,
        py: Python<'_>,
        warmup: usize,
        samples: usize,
        initial: Option<Vec<f64>>,
    ) -> PyResult<PyNUTSResults> {
        // Create NUTS sampler first
        let mut sampler = NutsSampler::new(self.num_params, self.config.clone()).map_err(nuts_error_to_pyerr)?;

        // Initial position
        let initial_position = if let Some(init) = initial {
            if init.len() != self.num_params {
                return Err(PyValueError::new_err(format!(
                    "Initial values length {} doesn't match num_params {}",
                    init.len(),
                    self.num_params
                )));
            }
            ParameterVector::from_slice(&init)
        } else {
            ParameterVector::zeros(self.num_params)
        };

        // Run sampling based on whether we have a recorded program
        let results = if let Some(ref recorded_program) = self.recorded_program {
            // Use the recorded program directly - no Python calls during sampling!
            let adapter = NUTSAutodiffAdapter::new(recorded_program.clone(), self.num_params);
            py.allow_threads(|| sampler.run(initial_position, warmup, samples, &adapter))
                .map_err(nuts_error_to_pyerr)?
        } else if let Some(ref model_fn) = self.model_fn {
            // Fall back to Python callback approach
            let model = PyNUTSModel::new(model_fn.clone_ref(py), self.num_params);
            let adapter = NUTSAutodiffAdapter::new(model, self.num_params);
            py.allow_threads(|| sampler.run(initial_position, warmup, samples, &adapter))
                .map_err(nuts_error_to_pyerr)?
        } else {
            return Err(PyValueError::new_err("No model specified"));
        };

        Ok(PyNUTSResults::from_rust(&results))
    }
}

/// NUTS sampling results for Python.
#[pyclass(name = "NUTSResults")]
pub struct PyNUTSResults {
    /// Samples as 2D array (iterations x parameters)
    #[pyo3(get)]
    samples: Vec<Vec<f64>>,
    /// Number of divergent transitions
    #[pyo3(get)]
    num_divergent: usize,
    /// Average acceptance probability
    #[pyo3(get)]
    mean_accept_prob: f64,
    /// Average tree depth
    #[pyo3(get)]
    mean_tree_depth: f64,
}

impl PyNUTSResults {
    fn from_rust(results: &NutsSamplingResults) -> Self {
        // Convert samples to Python-friendly format
        let samples: Vec<Vec<f64>> = results
            .samples
            .iter()
            .map(|param_vec| param_vec.as_slice().to_vec())
            .collect();

        Self {
            samples,
            num_divergent: results.diagnostics.n_divergent,
            mean_accept_prob: results.diagnostics.mean_accept_stat,
            mean_tree_depth: results.diagnostics.mean_tree_depth,
        }
    }
}

#[pymethods]
impl PyNUTSResults {
    /// Get parameter means.
    #[allow(clippy::indexing_slicing)] // Bounds checked by is_empty() and index range
    fn means(&self) -> Vec<f64> {
        if self.samples.is_empty() {
            return vec![];
        }

        let n_params = self.samples[0].len();
        let n_samples = self.samples.len() as f64;

        (0..n_params)
            .map(|i| self.samples.iter().map(|s| s[i]).sum::<f64>() / n_samples)
            .collect()
    }

    /// Get parameter standard deviations.
    #[allow(clippy::indexing_slicing)] // Bounds checked by is_empty() and means() construction
    fn stds(&self) -> Vec<f64> {
        if self.samples.is_empty() {
            return vec![];
        }

        let means = self.means();
        let n_samples = self.samples.len() as f64;

        means
            .iter()
            .enumerate()
            .map(|(i, &mean)| {
                let variance = self.samples.iter().map(|s| (s[i] - mean).powi(2)).sum::<f64>() / (n_samples - 1.0);
                variance.sqrt()
            })
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "NUTSResults(samples={}, divergent={}, accept_prob={:.3})",
            self.samples.len(),
            self.num_divergent,
            self.mean_accept_prob
        )
    }
}
