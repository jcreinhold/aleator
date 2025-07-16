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
use numpy::{IntoPyArray, PyArray1};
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
    #[pyo3(signature = (chains=None, warmup=None, samples=None, thin=None, seed=None, init_method=None))]
    pub fn new(
        chains: Option<usize>,
        warmup: Option<usize>,
        samples: Option<usize>,
        thin: Option<usize>,
        seed: Option<u64>,
        init_method: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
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
        if let Some(t) = thin {
            config = config.thin(t);
        }
        if let Some(seed_val) = seed {
            config = config.seed(Some(seed_val));
        }
        if let Some(method) = init_method {
            use crate::init_method::{PyFromPrior, PyFromValue, PyJittered};
            use aleator::inference::InitMethod;

            if method.is_instance_of::<PyFromPrior>() {
                config = config.init_method(InitMethod::FromPrior);
            } else if let Ok(from_value) = method.extract::<PyRef<PyFromValue>>() {
                config = config.init_method(InitMethod::FromValue(from_value.values.clone()));
            } else if let Ok(jittered) = method.extract::<PyRef<PyJittered>>() {
                config = config.init_method(InitMethod::Jittered(jittered.scale));
            } else {
                return Err(PyValueError::new_err("Invalid init method"));
            }
        }
        Ok(Self { inner: config })
    }

    /// Set number of chains
    pub fn set_chains(mut slf: PyRefMut<'_, Self>, chains: usize) -> PyRefMut<'_, Self> {
        slf.inner = slf.inner.clone().chains(chains);
        slf
    }

    /// Set warmup iterations
    pub fn set_warmup(mut slf: PyRefMut<'_, Self>, warmup: usize) -> PyRefMut<'_, Self> {
        slf.inner = slf.inner.clone().warmup(warmup);
        slf
    }

    /// Set number of samples
    pub fn set_samples(mut slf: PyRefMut<'_, Self>, samples: usize) -> PyRefMut<'_, Self> {
        slf.inner = slf.inner.clone().samples(samples);
        slf
    }

    /// Set thinning interval
    pub fn set_thin(mut slf: PyRefMut<'_, Self>, thin: usize) -> PyRefMut<'_, Self> {
        slf.inner = slf.inner.clone().thin(thin);
        slf
    }

    /// Set random seed
    pub fn set_seed(mut slf: PyRefMut<'_, Self>, seed: u64) -> PyRefMut<'_, Self> {
        slf.inner = slf.inner.clone().seed(Some(seed));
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
        Self {
            inner: RustConfig::default(),
        }
    }

    #[getter]
    const fn chains(&self) -> usize {
        self.inner.chains
    }

    #[getter]
    const fn warmup(&self) -> usize {
        self.inner.warmup
    }

    #[getter]
    const fn samples(&self) -> usize {
        self.inner.samples
    }

    #[getter]
    const fn thin(&self) -> usize {
        self.inner.thin
    }

    #[getter]
    const fn seed(&self) -> Option<u64> {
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
    const fn r_hat(&self) -> f64 {
        self.inner.r_hat
    }

    #[getter]
    const fn ess(&self) -> f64 {
        self.inner.ess
    }

    #[getter]
    const fn ess_per_second(&self) -> f64 {
        self.inner.ess_per_second
    }

    #[getter]
    const fn acceptance_rate(&self) -> f64 {
        self.inner.acceptance_rate
    }

    #[getter]
    const fn divergences(&self) -> usize {
        self.inner.divergences
    }

    fn __repr__(&self) -> String {
        format!(
            "ChainDiagnostics(r_hat={:.4}, ess={:.1}, acceptance_rate={:.4}, divergences={})",
            self.inner.r_hat, self.inner.ess, self.inner.acceptance_rate, self.inner.divergences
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
        self.inner.samples.clone().into_pyarray(py)
    }

    /// Get samples for a specific chain
    pub fn chain_samples<'py>(&self, py: Python<'py>, chain_id: usize) -> PyResult<Bound<'py, PyArray1<f64>>> {
        if chain_id >= self.inner.chains.len() {
            return Err(PyValueError::new_err(format!(
                "Chain {} not found (have {} chains)",
                chain_id,
                self.inner.chains.len()
            )));
        }

        let samples = self
            .inner
            .chains
            .get(chain_id)
            .ok_or_else(|| PyValueError::new_err(format!("Samples for chain {chain_id} not found")))?;

        Ok(samples.clone().into_pyarray(py))
    }

    /// Get chain diagnostics
    #[getter]
    fn diagnostics(&self) -> PyChainDiagnostics {
        PyChainDiagnostics {
            inner: self.inner.diagnostics.clone(),
        }
    }

    /// Overall mean across all chains
    pub fn mean(&self) -> f64 {
        if self.inner.samples.is_empty() {
            0.0
        } else {
            let n = self.inner.samples.len();
            #[allow(clippy::cast_precision_loss)]
            let divisor = n as f64;
            self.inner.samples.iter().sum::<f64>() / divisor
        }
    }

    /// Overall standard deviation
    pub fn std(&self) -> f64 {
        let n = self.inner.samples.len();
        if n < 2 {
            0.0
        } else {
            let mean = self.mean();
            #[allow(clippy::cast_precision_loss)]
            let divisor = (n.saturating_sub(1)) as f64;
            let variance = self.inner.samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / divisor;
            variance.sqrt()
        }
    }

    /// R-hat convergence diagnostic (requires multiple chains)
    pub const fn r_hat(&self) -> f64 {
        self.inner.diagnostics.r_hat
    }

    /// Effective sample size
    pub const fn effective_sample_size(&self) -> f64 {
        self.inner.diagnostics.ess
    }

    /// Number of chains
    pub const fn num_chains(&self) -> usize {
        self.inner.chains.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "MCMCResult(chains={}, samples={}, mean={:.4}, std={:.4})",
            self.inner.chains.len(),
            self.inner.samples.len(),
            self.mean(),
            self.std()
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
