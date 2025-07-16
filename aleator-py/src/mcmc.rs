//! MCMC types for Python bindings

use crate::distributions::{PyBernoulli, PyBeta, PyCategorical, PyGamma, PyNormal, PyUniform};
use crate::error::{context_error_to_pyerr, inference_error_to_pyerr};
use crate::init_method::{PyFromPrior, PyFromValue, PyJittered};
use aleator::context::{Context as RustContext, ContextError};
use aleator::inference::mcmc::MetropolisHastings as RustMH;
use aleator::inference::{
    ChainDiagnostics as RustDiagnostics, InitMethod, MCMCConfig as RustConfig, MCMCResult as RustMCMCResult,
};
use aleator::scalar::{Scalar, SimpleScalar};
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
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

    /// Check if chains have converged
    pub fn is_converged(&self) -> bool {
        self.inner.is_converged()
    }

    /// Get diagnostic warnings
    pub fn warnings(&self) -> Vec<&'static str> {
        self.inner.warnings()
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
    #[getter]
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

    /// Get all chains
    #[getter]
    fn chains(&self) -> Vec<Vec<f64>> {
        self.inner.chains.clone()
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

    /// Compute quantiles
    #[allow(clippy::cast_possible_truncation)]
    #[allow(clippy::cast_sign_loss)]
    #[allow(clippy::cast_precision_loss)]
    pub fn quantiles(&self, probs: Vec<f64>) -> PyResult<Vec<f64>> {
        let mut sorted_samples = self.inner.samples.clone();
        sorted_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());

        let n = sorted_samples.len();
        if n == 0 {
            return Err(PyValueError::new_err("No samples to compute quantiles"));
        }

        let mut quantiles = Vec::new();
        for prob in probs {
            if !(0.0..=1.0).contains(&prob) {
                return Err(PyValueError::new_err(format!("Probability {prob} must be in [0, 1]")));
            }

            let index = ((n.saturating_sub(1)) as f64 * prob) as usize;
            if let Some(&value) = sorted_samples.get(index) {
                quantiles.push(value);
            } else {
                return Err(PyValueError::new_err("Index out of bounds"));
            }
        }

        Ok(quantiles)
    }

    /// Compute highest density interval (HDI)
    #[allow(clippy::cast_possible_truncation)]
    #[allow(clippy::cast_sign_loss)]
    #[allow(clippy::cast_precision_loss)]
    pub fn hdi(&self, prob: f64) -> PyResult<(f64, f64)> {
        if !(0.0..1.0).contains(&prob) {
            return Err(PyValueError::new_err(format!(
                "Probability must be in (0, 1), got {prob}"
            )));
        }

        let mut sorted_samples = self.inner.samples.clone();
        sorted_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());

        let n = sorted_samples.len();
        if n == 0 {
            return Err(PyValueError::new_err("No samples to compute HDI"));
        }

        // Simple HDI implementation: find narrowest interval containing prob mass
        let n_included = ((n as f64) * prob).ceil() as usize;
        if n_included >= n {
            let first = sorted_samples.first().copied().unwrap_or(0.0);
            let last = sorted_samples.last().copied().unwrap_or(0.0);
            return Ok((first, last));
        }

        let mut min_width = f64::INFINITY;
        let mut best_low = 0;

        for i in 0..=(n.saturating_sub(n_included)) {
            let low_idx = i;
            let high_idx = i.saturating_add(n_included).saturating_sub(1);

            if let (Some(&low), Some(&high)) = (sorted_samples.get(low_idx), sorted_samples.get(high_idx)) {
                let width = high - low;
                if width < min_width {
                    min_width = width;
                    best_low = i;
                }
            }
        }

        let low_idx = best_low;
        let high_idx = best_low.saturating_add(n_included).saturating_sub(1);

        match (sorted_samples.get(low_idx), sorted_samples.get(high_idx)) {
            (Some(&low), Some(&high)) => Ok((low, high)),
            _ => Err(PyValueError::new_err("Failed to compute HDI")),
        }
    }

    /// Get total number of samples across all chains
    const fn __len__(&self) -> usize {
        self.inner.samples.len()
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

/// MCMC context wrapper that borrows from the Rust context
/// This is used internally during MCMC sampling to bridge Python and Rust
///
/// We use Send+Sync here because the context is only used temporarily
/// within the GIL-protected scope and the raw pointer is valid for
/// the duration of the MCMC sampling
#[pyclass(name = "MCMCContext")]
struct PyMCMCContext {
    ctx_ptr: *mut RustContext<SimpleScalar>,
}

// Safety: The context pointer is only valid during MCMC sampling
// and we ensure all access happens within GIL-protected sections
unsafe impl Send for PyMCMCContext {}
unsafe impl Sync for PyMCMCContext {}

#[pymethods]
impl PyMCMCContext {
    /// Sample from a distribution
    pub fn sample(&mut self, name: &str, distribution: &Bound<'_, PyAny>) -> PyResult<f64> {
        // Safety: The context pointer is valid for the duration of the MCMC sampling
        let ctx = unsafe { &mut *self.ctx_ptr };

        // Try each distribution type
        let result = if let Ok(dist) = distribution.extract::<PyRef<PyNormal>>() {
            ctx.sample(name, &dist.inner).map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBeta>>() {
            ctx.sample(name, &dist.inner).map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyUniform>>() {
            ctx.sample(name, &dist.inner).map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyGamma>>() {
            ctx.sample(name, &dist.inner).map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBernoulli>>() {
            ctx.sample(name, &dist.inner).map_err(context_error_to_pyerr)?
        } else if let Ok(dist) = distribution.extract::<PyRef<PyCategorical>>() {
            ctx.sample(name, &dist.inner).map_err(context_error_to_pyerr)?
        } else {
            return Err(PyTypeError::new_err("Unsupported distribution type"));
        };

        Ok(result.to_f64())
    }

    /// Observe a value from a distribution
    pub fn observe(&mut self, name: &str, distribution: &Bound<'_, PyAny>, value: f64) -> PyResult<()> {
        // Safety: The context pointer is valid for the duration of the MCMC sampling
        let ctx = unsafe { &mut *self.ctx_ptr };
        let scalar_value = SimpleScalar::from_f64(value);

        // Try each distribution type
        if let Ok(dist) = distribution.extract::<PyRef<PyNormal>>() {
            ctx.observe(name, &dist.inner, scalar_value.to_f64())
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBeta>>() {
            ctx.observe(name, &dist.inner, scalar_value.to_f64())
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyUniform>>() {
            ctx.observe(name, &dist.inner, scalar_value.to_f64())
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyGamma>>() {
            ctx.observe(name, &dist.inner, scalar_value.to_f64())
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBernoulli>>() {
            ctx.observe(name, &dist.inner, scalar_value.to_f64())
                .map_err(context_error_to_pyerr)
        } else if let Ok(dist) = distribution.extract::<PyRef<PyCategorical>>() {
            ctx.observe(name, &dist.inner, scalar_value.to_f64())
                .map_err(context_error_to_pyerr)
        } else {
            return Err(PyTypeError::new_err("Unsupported distribution type"));
        }
    }

    fn __repr__(&self) -> String {
        let _ = self; // Silence unused warning
        "MCMCContext()".to_string()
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
    pub fn sample(&self, py: Python<'_>, program: PyObject, config: &PyMCMCConfig) -> PyResult<PyMCMCResult> {
        use aleator::inference::mcmc::MCMCSampler;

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
                |ctx: &mut RustContext<SimpleScalar>| -> Result<f64, ContextError> {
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
