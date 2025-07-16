//! MCMC types for Python bindings

use crate::context::PyContext;
use crate::error::inference_error_to_pyerr;
use crate::init_method::{PyFromPrior, PyFromValue, PyJittered};
use aleator::context::{Context as RustContext, ContextError};
use aleator::inference::mcmc::MetropolisHastings as RustMH;
use aleator::inference::{
    ChainDiagnostics as RustDiagnostics, InitMethod, MCMCConfig as RustConfig, MCMCResult as RustMCMCResult,
};
use aleator::scalar::SimpleScalar;
use numpy::PyArray1;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::sync::{Arc, Mutex};

/// MCMC configuration
#[pyclass(name = "MCMCConfig")]
pub struct PyMCMCConfig {
    pub inner: RustConfig,
}

#[pymethods]
impl PyMCMCConfig {
    #[new]
    pub fn new(chains: Option<usize>, warmup: Option<usize>, samples: Option<usize>) -> Self {
        let mut config = RustConfig::default();
        if let Some(c) = chains {
            config = config.chains(c);
        }
        if let Some(w) = warmup {
            config = config.warmup(w);
        }
        if let Some(s) = samples {
            config = config.samples(s);
        }
        PyMCMCConfig { inner: config }
    }

    /// Set number of chains
    pub fn chains(mut slf: PyRefMut<'_, Self>, chains: usize) -> PyRefMut<'_, Self> {
        slf.inner = slf.inner.clone().chains(chains);
        slf
    }

    /// Set warmup iterations
    pub fn warmup(mut slf: PyRefMut<'_, Self>, warmup: usize) -> PyRefMut<'_, Self> {
        slf.inner = slf.inner.clone().warmup(warmup);
        slf
    }

    /// Set number of samples
    pub fn samples(mut slf: PyRefMut<'_, Self>, samples: usize) -> PyRefMut<'_, Self> {
        slf.inner = slf.inner.clone().samples(samples);
        slf
    }

    /// Set thinning interval
    pub fn thin(mut slf: PyRefMut<'_, Self>, thin: usize) -> PyRefMut<'_, Self> {
        slf.inner = slf.inner.clone().thin(thin);
        slf
    }

    /// Set random seed
    pub fn seed(mut slf: PyRefMut<'_, Self>, seed: u64) -> PyRefMut<'_, Self> {
        slf.inner = slf.inner.clone().seed(seed);
        slf
    }

    /// Set initialization method
    pub fn init_method<'py>(mut slf: PyRefMut<'py, Self>, method: &Bound<'_, PyAny>) -> PyResult<PyRefMut<'py, Self>> {
        if method.is_instance_of::<PyFromPrior>() {
            slf.inner = slf.inner.clone().init_method(InitMethod::FromPrior);
        } else if let Ok(from_value) = method.extract::<PyRef<PyFromValue>>() {
            slf.inner = slf
                .inner
                .clone()
                .init_method(InitMethod::FromValue(from_value.values.clone()));
        } else if let Ok(jittered) = method.extract::<PyRef<PyJittered>>() {
            slf.inner = slf.inner.clone().init_method(InitMethod::Jittered(jittered.scale));
        } else {
            return Err(PyValueError::new_err("Invalid init method"));
        }
        Ok(slf)
    }

    /// Create a default configuration
    #[staticmethod]
    pub fn default() -> Self {
        PyMCMCConfig {
            inner: RustConfig::default(),
        }
    }

    #[getter]
    fn chains(&self) -> usize {
        self.inner.chains
    }

    #[getter]
    fn warmup(&self) -> usize {
        self.inner.warmup
    }

    #[getter]
    fn samples(&self) -> usize {
        self.inner.samples
    }

    #[getter]
    fn thin(&self) -> usize {
        self.inner.thin
    }

    #[getter]
    fn seed(&self) -> Option<u64> {
        self.inner.seed
    }

    fn __repr__(&self) -> String {
        format!(
            "MCMCConfig(chains={}, warmup={}, samples={}, thin={}, seed={:?})",
            self.inner.chains, self.inner.warmup, self.inner.samples, self.inner.thin, self.inner.seed
        )
    }
}

/// Python wrapper for chain diagnostics
#[pyclass(name = "ChainDiagnostics")]
pub struct PyChainDiagnostics {
    pub inner: RustDiagnostics,
}

#[pymethods]
impl PyChainDiagnostics {
    #[getter]
    fn chain_id(&self) -> usize {
        self.inner.chain_id
    }

    #[getter]
    fn samples_generated(&self) -> usize {
        self.inner.samples_generated
    }

    #[getter]
    fn samples_accepted(&self) -> usize {
        self.inner.samples_accepted
    }

    #[getter]
    fn acceptance_rate(&self) -> f64 {
        self.inner.acceptance_rate
    }

    #[getter]
    fn mean(&self) -> f64 {
        self.inner.mean
    }

    #[getter]
    fn std(&self) -> f64 {
        self.inner.std
    }

    fn __repr__(&self) -> String {
        format!(
            "ChainDiagnostics(chain_id={}, acceptance_rate={:.4}, mean={:.4}, std={:.4})",
            self.inner.chain_id, self.inner.acceptance_rate, self.inner.mean, self.inner.std
        )
    }
}

/// Python wrapper for MCMC results
#[pyclass(name = "MCMCResult")]
pub struct PyMCMCResult {
    pub inner: RustMCMCResult<f64>,
}

#[pymethods]
impl PyMCMCResult {
    /// Get all samples as numpy array
    pub fn samples<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.samples.clone().into_pyarray_bound(py)
    }

    /// Get samples for a specific chain
    pub fn chain_samples<'py>(&self, py: Python<'py>, chain_id: usize) -> PyResult<Bound<'py, PyArray1<f64>>> {
        if chain_id >= self.inner.chain_diagnostics.len() {
            return Err(PyValueError::new_err(format!(
                "Chain {} not found (have {} chains)",
                chain_id,
                self.inner.chain_diagnostics.len()
            )));
        }

        let samples = self
            .inner
            .samples_by_chain
            .get(chain_id)
            .ok_or_else(|| PyValueError::new_err(format!("Samples for chain {} not found", chain_id)))?;

        Ok(samples.clone().into_pyarray_bound(py))
    }

    /// Get chain diagnostics
    #[getter]
    fn diagnostics(&self) -> Vec<PyChainDiagnostics> {
        self.inner
            .chain_diagnostics
            .iter()
            .map(|d| PyChainDiagnostics { inner: d.clone() })
            .collect()
    }

    /// Get specific chain diagnostics
    pub fn chain_diagnostics(&self, chain_id: usize) -> PyResult<PyChainDiagnostics> {
        self.inner
            .chain_diagnostics
            .get(chain_id)
            .map(|d| PyChainDiagnostics { inner: d.clone() })
            .ok_or_else(|| {
                PyValueError::new_err(format!(
                    "Chain {} not found (have {} chains)",
                    chain_id,
                    self.inner.chain_diagnostics.len()
                ))
            })
    }

    /// Overall mean across all chains
    pub fn mean(&self) -> f64 {
        self.inner.mean()
    }

    /// Overall standard deviation
    pub fn std(&self) -> f64 {
        self.inner.std()
    }

    /// R-hat convergence diagnostic (requires multiple chains)
    pub fn r_hat(&self) -> PyResult<f64> {
        self.inner.r_hat().map_err(inference_error_to_pyerr)
    }

    /// Effective sample size
    pub fn effective_sample_size(&self) -> PyResult<f64> {
        self.inner.effective_sample_size().map_err(inference_error_to_pyerr)
    }

    /// Number of chains
    pub fn num_chains(&self) -> usize {
        self.inner.chain_diagnostics.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "MCMCResult(chains={}, samples={}, mean={:.4}, std={:.4})",
            self.inner.chain_diagnostics.len(),
            self.inner.samples.len(),
            self.inner.mean(),
            self.inner.std()
        )
    }
}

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
        Ok(PyMetropolisHastings {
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
    fn set_step_size(&mut self, step_size: f64) -> PyResult<()> {
        if step_size <= 0.0 || !step_size.is_finite() {
            return Err(PyValueError::new_err("Step size must be positive and finite"));
        }
        let mut mh = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Failed to lock sampler"))?;
        mh.set_step_size(step_size);
        Ok(())
    }

    /// Run MCMC sampling
    pub fn sample(&self, _py: Python<'_>, program: PyObject, config: &PyMCMCConfig) -> PyResult<PyMCMCResult> {
        use aleator::inference::mcmc::MCMCSampler;

        let mh = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Failed to lock sampler"))?;

        let mh_clone = (*mh).clone();
        drop(mh);

        // Run sampling
        let result = mh_clone
            .sample(
                |ctx: &mut RustContext<SimpleScalar>| -> Result<f64, ContextError> {
                    // Acquire GIL to call Python function
                    Python::with_gil(|py| {
                        // Create Python context wrapper
                        let py_ctx = PyContext {
                            inner: Arc::new(Mutex::new(std::mem::replace(ctx, RustContext::new()))),
                        };

                        // Add the context to the module to make it accessible
                        let py_ctx_ref = Py::new(py, py_ctx)?;

                        // Call the Python program function
                        let result = program.call1(py, (py_ctx_ref.clone_ref(py),))?;
                        let value: f64 = result.extract(py)?;

                        // Restore the Rust context by swapping it back
                        let py_ctx_bound = py_ctx_ref.bind(py);
                        let py_ctx_borrowed = py_ctx_bound.borrow();
                        let mut locked = py_ctx_borrowed
                            .inner
                            .lock()
                            .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?;
                        std::mem::swap(ctx, &mut *locked);
                        drop(locked);

                        Ok(value)
                    })
                    .map_err(|_: PyErr| ContextError::InvalidLogProb(f64::NAN))
                },
                config.inner.clone(),
            )
            .map_err(inference_error_to_pyerr)?;

        Ok(PyMCMCResult { inner: result })
    }

    fn __repr__(&self) -> String {
        match self.inner.lock() {
            Ok(mh) => format!("MetropolisHastings(step_size={})", mh.step_size()),
            Err(_) => "MetropolisHastings(<locked>)".to_string(),
        }
    }
}
