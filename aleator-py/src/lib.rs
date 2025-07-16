//! Python bindings for Aleator probabilistic programming library

use aleator::context::{Context as RustContext, ContextError, ExecutionTrace as RustTrace};
use aleator::inference::mcmc::MetropolisHastings as RustMH;
use aleator::inference::{
    ChainDiagnostics as RustDiagnostics, InitMethod, MCMCConfig as RustConfig, MCMCResult as RustMCMCResult,
};
use aleator::scalar::SimpleScalar;
use aleator_core::distributions::{
    Bernoulli, Beta, Categorical, Distribution, Gamma, Normal, Uniform, bernoulli, categorical, gamma, normal, uniform,
};
use numpy::{IntoPyArray, PyArray1, PyArrayMethods};
use pyo3::exceptions::{PyFloatingPointError, PyKeyError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::wrap_pyfunction;
use rand::SeedableRng;
use rand::rngs::StdRng;
use std::sync::{Arc, Mutex};

/// Convert Aleator errors to Python exceptions
fn context_error_to_pyerr(err: ContextError) -> PyErr {
    match err {
        ContextError::AddressNotFound(_) => PyKeyError::new_err(format!("{}", err)),
        ContextError::InvalidLogProb(_) => PyFloatingPointError::new_err(format!("{}", err)),
    }
}

fn inference_error_to_pyerr(err: aleator::inference::InferenceError) -> PyErr {
    use aleator::inference::InferenceError;
    match err {
        InferenceError::Context(e) => context_error_to_pyerr(e),
        InferenceError::InvalidStepSize(s) => PyValueError::new_err(format!("Invalid step size: {}", s)),
        InferenceError::NumericalInstability(msg) => {
            PyFloatingPointError::new_err(format!("Numerical instability: {}", msg))
        }
        InferenceError::Configuration(msg) => PyValueError::new_err(format!("Configuration error: {}", msg)),
        InferenceError::Algorithm(msg) => PyRuntimeError::new_err(format!("Algorithm error: {}", msg)),
        InferenceError::Diagnostics(msg) => PyRuntimeError::new_err(format!("Diagnostics error: {}", msg)),
        InferenceError::InvalidChains(n) => PyValueError::new_err(format!("Invalid number of chains: {}", n)),
        InferenceError::InvalidSampleCount => PyValueError::new_err("Invalid sample count"),
        InferenceError::InvalidThin(n) => PyValueError::new_err(format!("Invalid thinning interval: {}", n)),
    }
}

/// Python wrapper for execution context
#[pyclass(name = "Context")]
pub struct PyContext {
    inner: Arc<Mutex<RustContext<SimpleScalar>>>,
}

#[pymethods]
impl PyContext {
    #[new]
    #[pyo3(signature = (seed=None))]
    fn new(seed: Option<u64>) -> Self {
        let context = match seed {
            Some(s) => RustContext::with_seed(s),
            None => RustContext::new(),
        };
        Self {
            inner: Arc::new(Mutex::new(context)),
        }
    }

    /// Sample from a distribution and record it in the trace
    #[pyo3(signature = (name, distribution))]
    fn sample(&self, name: &str, distribution: &Bound<'_, PyAny>) -> PyResult<f64> {
        let mut ctx = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?;

        // Try each distribution type
        if let Ok(dist) = distribution.extract::<PyRef<PyNormal>>() {
            let value = ctx.sample(name, &dist.inner).map_err(context_error_to_pyerr)?;
            Ok(value.to_f64())
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBeta>>() {
            let value = ctx.sample(name, &dist.inner).map_err(context_error_to_pyerr)?;
            Ok(value.to_f64())
        } else if let Ok(dist) = distribution.extract::<PyRef<PyUniform>>() {
            let value = ctx.sample(name, &dist.inner).map_err(context_error_to_pyerr)?;
            Ok(value.to_f64())
        } else if let Ok(dist) = distribution.extract::<PyRef<PyGamma>>() {
            let value = ctx.sample(name, &dist.inner).map_err(context_error_to_pyerr)?;
            Ok(value.to_f64())
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBernoulli>>() {
            let value = ctx.sample(name, &dist.inner).map_err(context_error_to_pyerr)?;
            Ok(value.to_f64())
        } else if let Ok(dist) = distribution.extract::<PyRef<PyCategorical>>() {
            let value = ctx.sample(name, &dist.inner).map_err(context_error_to_pyerr)?;
            Ok(value.to_f64())
        } else {
            Err(PyTypeError::new_err("Unsupported distribution type"))
        }
    }

    /// Observe a value from a distribution
    #[pyo3(signature = (name, distribution, value))]
    fn observe(&self, name: &str, distribution: &Bound<'_, PyAny>, value: f64) -> PyResult<()> {
        let mut ctx = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?;
        let scalar_value = SimpleScalar::from_f64(value);

        // Try each distribution type
        if let Ok(dist) = distribution.extract::<PyRef<PyNormal>>() {
            ctx.observe(name, &dist.inner, scalar_value)
                .map_err(context_error_to_pyerr)?;
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBeta>>() {
            ctx.observe(name, &dist.inner, scalar_value)
                .map_err(context_error_to_pyerr)?;
        } else if let Ok(dist) = distribution.extract::<PyRef<PyUniform>>() {
            ctx.observe(name, &dist.inner, scalar_value)
                .map_err(context_error_to_pyerr)?;
        } else if let Ok(dist) = distribution.extract::<PyRef<PyGamma>>() {
            ctx.observe(name, &dist.inner, scalar_value)
                .map_err(context_error_to_pyerr)?;
        } else if let Ok(dist) = distribution.extract::<PyRef<PyBernoulli>>() {
            ctx.observe(name, &dist.inner, scalar_value)
                .map_err(context_error_to_pyerr)?;
        } else if let Ok(dist) = distribution.extract::<PyRef<PyCategorical>>() {
            ctx.observe(name, &dist.inner, scalar_value)
                .map_err(context_error_to_pyerr)?;
        } else {
            return Err(PyTypeError::new_err("Unsupported distribution type"));
        }
        Ok(())
    }

    /// Sample multiple values from a distribution (batch operation)
    #[pyo3(signature = (names, distribution))]
    fn sample_batch(
        &self,
        py: Python<'_>,
        names: Vec<String>,
        distribution: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyArray1<f64>>> {
        let mut ctx = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?;
        let mut samples = Vec::with_capacity(names.len());

        for name in names {
            // Reuse the same logic as single sample
            if let Ok(dist) = distribution.extract::<PyRef<PyNormal>>() {
                let value = ctx.sample(&name, &dist.inner).map_err(context_error_to_pyerr)?;
                samples.push(value.to_f64());
            } else if let Ok(dist) = distribution.extract::<PyRef<PyBeta>>() {
                let value = ctx.sample(&name, &dist.inner).map_err(context_error_to_pyerr)?;
                samples.push(value.to_f64());
            } else {
                return Err(PyTypeError::new_err("Unsupported distribution type"));
            }
        }

        Ok(samples.into_pyarray(py).into())
    }

    /// Observe multiple values from a distribution (batch operation)
    #[pyo3(signature = (names, distribution, values))]
    fn observe_batch(
        &self,
        names: Vec<String>,
        distribution: &Bound<'_, PyAny>,
        values: &Bound<'_, PyArray1<f64>>,
    ) -> PyResult<()> {
        let mut ctx = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?;
        let values_readonly = values.try_readonly()?;
        let values_slice = values_readonly.as_slice()?;

        if names.len() != values_slice.len() {
            return Err(PyValueError::new_err("Names and values must have the same length"));
        }

        for (name, &value) in names.iter().zip(values_slice.iter()) {
            let scalar_value = SimpleScalar::from_f64(value);

            if let Ok(dist) = distribution.extract::<PyRef<PyNormal>>() {
                ctx.observe(name, &dist.inner, scalar_value)
                    .map_err(context_error_to_pyerr)?;
            } else if let Ok(dist) = distribution.extract::<PyRef<PyBeta>>() {
                ctx.observe(name, &dist.inner, scalar_value)
                    .map_err(context_error_to_pyerr)?;
            } else {
                return Err(PyTypeError::new_err("Unsupported distribution type"));
            }
        }

        Ok(())
    }

    /// Get the execution trace
    fn trace(&self) -> PyResult<PyExecutionTrace> {
        let ctx = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?;
        let trace = ctx.trace().map_err(context_error_to_pyerr)?;
        Ok(PyExecutionTrace { inner: trace })
    }

    fn __repr__(&self) -> String {
        "Context()"
    }
}

/// Python wrapper for execution trace
#[pyclass(name = "ExecutionTrace")]
pub struct PyExecutionTrace {
    inner: RustTrace<SimpleScalar>,
}

#[pymethods]
impl PyExecutionTrace {
    /// Get total log probability
    fn total_log_prob(&self) -> f64 {
        self.inner.total_log_prob().to_f64()
    }

    /// Get all trace sites
    fn sites(&self) -> Vec<PyTraceSite> {
        self.inner
            .iter()
            .map(|site| PyTraceSite {
                address: site.address.clone(),
                value: site.value.to_f64(),
                log_prob: site.log_prob.to_f64(),
                is_observed: site.is_observed,
            })
            .collect()
    }

    /// Get a specific site by address
    fn get_site(&self, address: &str) -> Option<PyTraceSite> {
        self.inner.get_site(address).map(|site| PyTraceSite {
            address: site.address.clone(),
            value: site.value.to_f64(),
            log_prob: site.log_prob.to_f64(),
            is_observed: site.is_observed,
        })
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "ExecutionTrace(sites={}, total_log_prob={:.4})",
            self.inner.len(),
            self.total_log_prob()
        )
    }
}

/// Python wrapper for trace site
#[pyclass(name = "TraceSite")]
pub struct PyTraceSite {
    #[pyo3(get)]
    address: String,
    #[pyo3(get)]
    value: f64,
    #[pyo3(get)]
    log_prob: f64,
    #[pyo3(get)]
    is_observed: bool,
}

#[pymethods]
impl PyTraceSite {
    fn __repr__(&self) -> String {
        format!(
            "TraceSite(address='{}', value={:.4}, log_prob={:.4}, observed={})",
            self.address, self.value, self.log_prob, self.is_observed
        )
    }
}

/// Normal distribution with Python bindings
#[pyclass(name = "Normal")]
#[derive(Clone)]
struct PyNormal {
    inner: Normal,
    mean: f64,
    std: f64,
}

#[pymethods]
impl PyNormal {
    #[new]
    #[pyo3(signature = (mean, std))]
    fn new(mean: f64, std: f64) -> PyResult<Self> {
        if std <= 0.0 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Standard deviation must be positive",
            ));
        }
        Ok(Self {
            inner: normal(mean, std),
            mean,
            std,
        })
    }

    /// Sample a single value from the distribution
    fn sample(&self) -> f64 {
        let mut rng = rand::rng();
        self.inner.sample(&mut rng)
    }

    /// Sample multiple values from the distribution
    #[pyo3(signature = (size, seed=None))]
    fn sample_n(&self, py: Python<'_>, size: usize, seed: Option<u64>) -> Py<PyArray1<f64>> {
        py.allow_threads(|| {
            let mut samples = Vec::with_capacity(size);

            match seed {
                Some(s) => {
                    let mut rng = StdRng::seed_from_u64(s);
                    for _ in 0..size {
                        samples.push(self.inner.sample(&mut rng));
                    }
                }
                None => {
                    let mut rng = rand::rng();
                    for _ in 0..size {
                        samples.push(self.inner.sample(&mut rng));
                    }
                }
            }
            samples
        })
        .into_pyarray(py)
        .into()
    }

    /// Compute log probability of a value
    fn log_prob(&self, value: f64) -> f64 {
        self.inner.log_prob(value)
    }

    /// Compute log probabilities for multiple values
    fn log_prob_batch(&self, py: Python<'_>, values: &Bound<'_, PyArray1<f64>>) -> PyResult<Py<PyArray1<f64>>> {
        let values_readonly = values.try_readonly()?;
        let values_slice = values_readonly.as_slice()?;

        let log_probs = py.allow_threads(|| values_slice.iter().map(|&v| self.inner.log_prob(v)).collect::<Vec<_>>());

        Ok(log_probs.into_pyarray(py).into())
    }

    fn __repr__(&self) -> String {
        format!("Normal(mean={}, std={})", self.mean, self.std)
    }

    #[getter]
    fn mean(&self) -> f64 {
        self.mean
    }

    #[getter]
    fn std(&self) -> f64 {
        self.std
    }
}

/// Beta distribution with Python bindings
#[pyclass(name = "Beta")]
#[derive(Clone)]
struct PyBeta {
    inner: Beta,
    alpha: f64,
    beta: f64,
}

#[pymethods]
impl PyBeta {
    #[new]
    #[pyo3(signature = (alpha, beta))]
    fn new(alpha: f64, beta: f64) -> PyResult<Self> {
        if alpha <= 0.0 || beta <= 0.0 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Alpha and beta must be positive",
            ));
        }
        Ok(Self {
            inner: aleator_core::distributions::beta(alpha, beta),
            alpha,
            beta,
        })
    }

    fn sample(&self) -> f64 {
        let mut rng = rand::rng();
        self.inner.sample(&mut rng)
    }

    #[pyo3(signature = (size, seed=None))]
    fn sample_n(&self, py: Python<'_>, size: usize, seed: Option<u64>) -> Py<PyArray1<f64>> {
        py.allow_threads(|| {
            let mut samples = Vec::with_capacity(size);

            match seed {
                Some(s) => {
                    let mut rng = StdRng::seed_from_u64(s);
                    for _ in 0..size {
                        samples.push(self.inner.sample(&mut rng));
                    }
                }
                None => {
                    let mut rng = rand::rng();
                    for _ in 0..size {
                        samples.push(self.inner.sample(&mut rng));
                    }
                }
            }
            samples
        })
        .into_pyarray(py)
        .into()
    }

    fn log_prob(&self, value: f64) -> PyResult<f64> {
        if !(0.0..=1.0).contains(&value) {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Value must be in [0, 1] for Beta distribution",
            ));
        }
        Ok(self.inner.log_prob(value))
    }

    fn log_prob_batch(&self, py: Python<'_>, values: &Bound<'_, PyArray1<f64>>) -> PyResult<Py<PyArray1<f64>>> {
        let values_readonly = values.try_readonly()?;
        let values_slice = values_readonly.as_slice()?;

        // Validate all values are in [0, 1]
        for &v in values_slice {
            if !(0.0..=1.0).contains(&v) {
                return Err(PyValueError::new_err(
                    "All values must be in [0, 1] for Beta distribution",
                ));
            }
        }

        let log_probs = py.allow_threads(|| values_slice.iter().map(|&v| self.inner.log_prob(v)).collect::<Vec<_>>());

        Ok(log_probs.into_pyarray(py).into())
    }

    fn __repr__(&self) -> String {
        format!("Beta(alpha={}, beta={})", self.alpha, self.beta)
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.alpha
    }

    #[getter]
    fn beta(&self) -> f64 {
        self.beta
    }
}

/// Uniform distribution with Python bindings
#[pyclass(name = "Uniform")]
#[derive(Clone)]
struct PyUniform {
    inner: Uniform,
    low: f64,
    high: f64,
}

#[pymethods]
impl PyUniform {
    #[new]
    #[pyo3(signature = (low, high))]
    fn new(low: f64, high: f64) -> PyResult<Self> {
        if low >= high {
            return Err(PyValueError::new_err("low must be less than high"));
        }
        Ok(Self {
            inner: uniform(low, high),
            low,
            high,
        })
    }

    fn sample(&self) -> f64 {
        let mut rng = rand::rng();
        self.inner.sample(&mut rng)
    }

    #[pyo3(signature = (size, seed=None))]
    fn sample_n(&self, py: Python<'_>, size: usize, seed: Option<u64>) -> Py<PyArray1<f64>> {
        py.allow_threads(|| {
            let mut samples = Vec::with_capacity(size);

            match seed {
                Some(s) => {
                    let mut rng = StdRng::seed_from_u64(s);
                    for _ in 0..size {
                        samples.push(self.inner.sample(&mut rng));
                    }
                }
                None => {
                    let mut rng = rand::rng();
                    for _ in 0..size {
                        samples.push(self.inner.sample(&mut rng));
                    }
                }
            }
            samples
        })
        .into_pyarray(py)
        .into()
    }

    fn log_prob(&self, value: f64) -> PyResult<f64> {
        if value < self.low || value > self.high {
            return Ok(f64::NEG_INFINITY);
        }
        Ok(self.inner.log_prob(value))
    }

    fn log_prob_batch(&self, py: Python<'_>, values: &Bound<'_, PyArray1<f64>>) -> PyResult<Py<PyArray1<f64>>> {
        let values_readonly = values.try_readonly()?;
        let values_slice = values_readonly.as_slice()?;

        let log_probs = py.allow_threads(|| values_slice.iter().map(|&v| self.inner.log_prob(v)).collect::<Vec<_>>());

        Ok(log_probs.into_pyarray(py).into())
    }

    fn __repr__(&self) -> String {
        format!("Uniform(low={}, high={})", self.low, self.high)
    }

    #[getter]
    fn low(&self) -> f64 {
        self.low
    }

    #[getter]
    fn high(&self) -> f64 {
        self.high
    }
}

/// Gamma distribution with Python bindings
#[pyclass(name = "Gamma")]
#[derive(Clone)]
struct PyGamma {
    inner: Gamma,
    shape: f64,
    rate: f64,
}

#[pymethods]
impl PyGamma {
    #[new]
    #[pyo3(signature = (shape, rate))]
    fn new(shape: f64, rate: f64) -> PyResult<Self> {
        if shape <= 0.0 || rate <= 0.0 {
            return Err(PyValueError::new_err("Shape and rate must be positive"));
        }
        Ok(Self {
            inner: gamma(shape, rate),
            shape,
            rate,
        })
    }

    fn sample(&self) -> f64 {
        let mut rng = rand::rng();
        self.inner.sample(&mut rng)
    }

    #[pyo3(signature = (size, seed=None))]
    fn sample_n(&self, py: Python<'_>, size: usize, seed: Option<u64>) -> Py<PyArray1<f64>> {
        py.allow_threads(|| {
            let mut samples = Vec::with_capacity(size);

            match seed {
                Some(s) => {
                    let mut rng = StdRng::seed_from_u64(s);
                    for _ in 0..size {
                        samples.push(self.inner.sample(&mut rng));
                    }
                }
                None => {
                    let mut rng = rand::rng();
                    for _ in 0..size {
                        samples.push(self.inner.sample(&mut rng));
                    }
                }
            }
            samples
        })
        .into_pyarray(py)
        .into()
    }

    fn log_prob(&self, value: f64) -> PyResult<f64> {
        if value < 0.0 {
            return Ok(f64::NEG_INFINITY);
        }
        Ok(self.inner.log_prob(value))
    }

    fn log_prob_batch(&self, py: Python<'_>, values: &Bound<'_, PyArray1<f64>>) -> PyResult<Py<PyArray1<f64>>> {
        let values_readonly = values.try_readonly()?;
        let values_slice = values_readonly.as_slice()?;

        let log_probs = py.allow_threads(|| values_slice.iter().map(|&v| self.inner.log_prob(v)).collect::<Vec<_>>());

        Ok(log_probs.into_pyarray(py).into())
    }

    fn __repr__(&self) -> String {
        format!("Gamma(shape={}, rate={})", self.shape, self.rate)
    }

    #[getter]
    fn shape(&self) -> f64 {
        self.shape
    }

    #[getter]
    fn rate(&self) -> f64 {
        self.rate
    }
}

/// Bernoulli distribution with Python bindings
#[pyclass(name = "Bernoulli")]
#[derive(Clone)]
struct PyBernoulli {
    inner: Bernoulli,
    p: f64,
}

#[pymethods]
impl PyBernoulli {
    #[new]
    #[pyo3(signature = (p))]
    fn new(p: f64) -> PyResult<Self> {
        if !(0.0..=1.0).contains(&p) {
            return Err(PyValueError::new_err("Probability must be in [0, 1]"));
        }
        Ok(Self { inner: bernoulli(p), p })
    }

    fn sample(&self) -> f64 {
        let mut rng = rand::rng();
        self.inner.sample(&mut rng)
    }

    #[pyo3(signature = (size, seed=None))]
    fn sample_n(&self, py: Python<'_>, size: usize, seed: Option<u64>) -> Py<PyArray1<f64>> {
        py.allow_threads(|| {
            let mut samples = Vec::with_capacity(size);

            match seed {
                Some(s) => {
                    let mut rng = StdRng::seed_from_u64(s);
                    for _ in 0..size {
                        samples.push(self.inner.sample(&mut rng));
                    }
                }
                None => {
                    let mut rng = rand::rng();
                    for _ in 0..size {
                        samples.push(self.inner.sample(&mut rng));
                    }
                }
            }
            samples
        })
        .into_pyarray(py)
        .into()
    }

    fn log_prob(&self, value: f64) -> PyResult<f64> {
        if value != 0.0 && value != 1.0 {
            return Err(PyValueError::new_err("Value must be 0 or 1 for Bernoulli"));
        }
        Ok(self.inner.log_prob(value))
    }

    fn log_prob_batch(&self, py: Python<'_>, values: &Bound<'_, PyArray1<f64>>) -> PyResult<Py<PyArray1<f64>>> {
        let values_readonly = values.try_readonly()?;
        let values_slice = values_readonly.as_slice()?;

        // Validate all values are 0 or 1
        for &v in values_slice {
            if v != 0.0 && v != 1.0 {
                return Err(PyValueError::new_err("All values must be 0 or 1 for Bernoulli"));
            }
        }

        let log_probs = py.allow_threads(|| values_slice.iter().map(|&v| self.inner.log_prob(v)).collect::<Vec<_>>());

        Ok(log_probs.into_pyarray(py).into())
    }

    fn __repr__(&self) -> String {
        format!("Bernoulli(p={})", self.p)
    }

    #[getter]
    fn p(&self) -> f64 {
        self.p
    }
}

/// Categorical distribution with Python bindings
#[pyclass(name = "Categorical")]
#[derive(Clone)]
struct PyCategorical {
    inner: Categorical,
    probs: Vec<f64>,
}

#[pymethods]
impl PyCategorical {
    #[new]
    #[pyo3(signature = (probs))]
    fn new(probs: Vec<f64>) -> PyResult<Self> {
        // Validate probabilities
        if probs.is_empty() {
            return Err(PyValueError::new_err("Probabilities cannot be empty"));
        }

        for &p in &probs {
            if p < 0.0 || !p.is_finite() {
                return Err(PyValueError::new_err(
                    "All probabilities must be non-negative and finite",
                ));
            }
        }

        let sum: f64 = probs.iter().sum();
        if (sum - 1.0).abs() > 1e-6 {
            return Err(PyValueError::new_err("Probabilities must sum to 1"));
        }

        Ok(Self {
            inner: categorical(probs.clone()),
            probs,
        })
    }

    fn sample(&self) -> f64 {
        let mut rng = rand::rng();
        self.inner.sample(&mut rng)
    }

    #[pyo3(signature = (size, seed=None))]
    fn sample_n(&self, py: Python<'_>, size: usize, seed: Option<u64>) -> Py<PyArray1<f64>> {
        py.allow_threads(|| {
            let mut samples = Vec::with_capacity(size);

            match seed {
                Some(s) => {
                    let mut rng = StdRng::seed_from_u64(s);
                    for _ in 0..size {
                        samples.push(self.inner.sample(&mut rng));
                    }
                }
                None => {
                    let mut rng = rand::rng();
                    for _ in 0..size {
                        samples.push(self.inner.sample(&mut rng));
                    }
                }
            }
            samples
        })
        .into_pyarray(py)
        .into()
    }

    fn log_prob(&self, value: f64) -> PyResult<f64> {
        let index = value as usize;
        if value < 0.0 || index >= self.probs.len() || (value - index as f64).abs() > 1e-9 {
            return Err(PyValueError::new_err(format!(
                "Value must be a valid category index (0 to {})",
                self.probs.len() - 1
            )));
        }
        Ok(self.inner.log_prob(value))
    }

    fn log_prob_batch(&self, py: Python<'_>, values: &Bound<'_, PyArray1<f64>>) -> PyResult<Py<PyArray1<f64>>> {
        let values_readonly = values.try_readonly()?;
        let values_slice = values_readonly.as_slice()?;

        // Validate all values
        for &v in values_slice {
            let index = v as usize;
            if v < 0.0 || index >= self.probs.len() || (v - index as f64).abs() > 1e-9 {
                return Err(PyValueError::new_err(format!(
                    "All values must be valid category indices (0 to {})",
                    self.probs.len() - 1
                )));
            }
        }

        let log_probs = py.allow_threads(|| values_slice.iter().map(|&v| self.inner.log_prob(v)).collect::<Vec<_>>());

        Ok(log_probs.into_pyarray(py).into())
    }

    fn __repr__(&self) -> String {
        format!("Categorical(probs={:?})", self.probs)
    }

    #[getter]
    fn probs(&self) -> Vec<f64> {
        self.probs.clone()
    }
}

/// MCMC configuration
#[pyclass(name = "MCMCConfig")]
#[derive(Clone)]
struct PyMCMCConfig {
    inner: RustConfig,
}

#[pymethods]
impl PyMCMCConfig {
    #[new]
    #[pyo3(signature = (chains=4, warmup=1000, samples=1000, thin=1, seed=None, init_method=None))]
    fn new(
        chains: usize,
        warmup: usize,
        samples: usize,
        thin: usize,
        seed: Option<u64>,
        init_method: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut config = RustConfig::new()
            .chains(chains)
            .warmup(warmup)
            .samples(samples)
            .thin(thin);

        if let Some(s) = seed {
            config = config.seed(Some(s));
        }

        if let Some(init) = init_method {
            let init_rust = if init.is_instance_of::<PyFromPrior>() {
                InitMethod::FromPrior
            } else if let Ok(from_value) = init.extract::<PyRef<PyFromValue>>() {
                InitMethod::FromValue(from_value.values.clone())
            } else if let Ok(jittered) = init.extract::<PyRef<PyJittered>>() {
                InitMethod::Jittered(jittered.scale)
            } else {
                return Err(PyTypeError::new_err("Invalid init method"));
            };
            config = config.init_method(init_rust);
        }

        Ok(Self { inner: config })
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

/// Base class for init methods (not directly instantiable)
#[pyclass(name = "InitMethod", subclass)]
struct PyInitMethod;

/// FromPrior initialization
#[pyclass(name = "FromPrior", extends = PyInitMethod)]
struct PyFromPrior;

#[pymethods]
impl PyFromPrior {
    fn __repr__(&self) -> String {
        "InitMethod.FromPrior".to_string()
    }
}

/// FromValue initialization
#[pyclass(name = "FromValue", extends = PyInitMethod)]
struct PyFromValue {
    values: Vec<f64>,
}

#[pymethods]
impl PyFromValue {
    fn __repr__(&self) -> String {
        format!("InitMethod.FromValue(values={:?})", self.values)
    }
}

/// Jittered initialization
#[pyclass(name = "Jittered", extends = PyInitMethod)]
struct PyJittered {
    scale: f64,
}

#[pymethods]
impl PyJittered {
    fn __repr__(&self) -> String {
        format!("InitMethod.Jittered(scale={})", self.scale)
    }
}

/// Metropolis-Hastings sampler
#[pyclass(name = "MetropolisHastings")]
struct PyMetropolisHastings {
    inner: Arc<Mutex<RustMH>>,
}

#[pymethods]
impl PyMetropolisHastings {
    #[new]
    fn new(step_size: f64) -> PyResult<Self> {
        let mh = RustMH::new(step_size).map_err(inference_error_to_pyerr)?;
        Ok(Self {
            inner: Arc::new(Mutex::new(mh)),
        })
    }

    #[getter]
    fn step_size(&self) -> PyResult<f64> {
        let mh = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Failed to lock MetropolisHastings"))?;
        Ok(mh.step_size())
    }

    #[setter]
    fn set_step_size(&self, step_size: f64) -> PyResult<()> {
        let mut mh = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Failed to lock MetropolisHastings"))?;
        mh.set_step_size(step_size).map_err(inference_error_to_pyerr)?;
        Ok(())
    }

    /// Run MCMC sampling
    fn sample(&self, py: Python<'_>, program: PyObject, config: &PyMCMCConfig) -> PyResult<PyMCMCResult> {
        use aleator::inference::mcmc::MCMCSampler;

        let mh = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Failed to lock MetropolisHastings"))?;

        // Clone the sampler so we can release the lock
        let mh_clone = mh.clone();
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
                        let result = program.call1(py, (py_ctx_ref.clone(),))?;
                        let value: f64 = result.extract(py)?;

                        // Restore the Rust context
                        let py_ctx_bound = py_ctx_ref.bind(py);
                        let locked = py_ctx_bound
                            .borrow()
                            .inner
                            .lock()
                            .map_err(|_| PyRuntimeError::new_err("Failed to lock context"))?;
                        *ctx = locked.clone();
                        drop(locked);

                        Ok(value)
                    })
                    .map_err(|_: PyErr| ContextError::InvalidLogProb("Python error in model".to_string()))
                },
                config.inner.clone(),
            )
            .map_err(inference_error_to_pyerr)?;

        Ok(PyMCMCResult { inner: result })
    }

    fn __repr__(&self) -> PyResult<String> {
        let mh = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Failed to lock MetropolisHastings"))?;
        Ok(format!("MetropolisHastings(step_size={})", mh.step_size()))
    }
}

/// MCMC result with samples and diagnostics
#[pyclass(name = "MCMCResult")]
struct PyMCMCResult {
    inner: RustMCMCResult<f64>,
}

#[pymethods]
impl PyMCMCResult {
    /// Combined samples from all chains
    #[getter]
    fn samples(&self, py: Python<'_>) -> Py<PyArray1<f64>> {
        self.inner.samples.clone().into_pyarray(py).into()
    }

    /// Individual chain samples
    #[getter]
    fn chains(&self, py: Python<'_>) -> Vec<Py<PyArray1<f64>>> {
        self.inner
            .chains
            .iter()
            .map(|chain| chain.clone().into_pyarray(py).into())
            .collect()
    }

    /// Convergence diagnostics
    #[getter]
    fn diagnostics(&self) -> PyChainDiagnostics {
        PyChainDiagnostics {
            inner: self.inner.diagnostics.clone(),
        }
    }

    /// Compute mean of samples
    fn mean(&self) -> f64 {
        let sum: f64 = self.inner.samples.iter().sum();
        sum / self.inner.samples.len() as f64
    }

    /// Compute standard deviation of samples
    fn std(&self) -> f64 {
        let mean = self.mean();
        let variance =
            self.inner.samples.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / self.inner.samples.len() as f64;
        variance.sqrt()
    }

    /// Compute quantiles
    fn quantiles(&self, py: Python<'_>, q: Vec<f64>) -> PyResult<Py<PyArray1<f64>>> {
        let mut sorted = self.inner.samples.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());

        let quantiles: Vec<f64> = q
            .iter()
            .map(|&q_val| {
                if q_val < 0.0 || q_val > 1.0 {
                    f64::NAN
                } else {
                    let idx = (q_val * (sorted.len() - 1) as f64) as usize;
                    sorted[idx]
                }
            })
            .collect();

        Ok(quantiles.into_pyarray(py).into())
    }

    /// Compute highest density interval
    #[pyo3(signature = (prob=0.94))]
    fn hdi(&self, prob: f64) -> PyResult<(f64, f64)> {
        if prob <= 0.0 || prob >= 1.0 {
            return Err(PyValueError::new_err("Probability must be in (0, 1)"));
        }

        let mut sorted = self.inner.samples.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());

        let n = sorted.len();
        let interval_size = (n as f64 * prob) as usize;

        let mut min_width = f64::INFINITY;
        let mut best_start = 0;

        for i in 0..=(n - interval_size) {
            let width = sorted[i + interval_size - 1] - sorted[i];
            if width < min_width {
                min_width = width;
                best_start = i;
            }
        }

        Ok((sorted[best_start], sorted[best_start + interval_size - 1]))
    }

    fn __len__(&self) -> usize {
        self.inner.samples.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "MCMCResult(samples={}, chains={}, converged={})",
            self.inner.samples.len(),
            self.inner.chains.len(),
            self.inner.diagnostics.is_converged()
        )
    }
}

/// Chain diagnostics
#[pyclass(name = "ChainDiagnostics")]
struct PyChainDiagnostics {
    inner: RustDiagnostics,
}

#[pymethods]
impl PyChainDiagnostics {
    #[getter]
    fn r_hat(&self) -> f64 {
        self.inner.r_hat
    }

    #[getter]
    fn ess(&self) -> f64 {
        self.inner.ess
    }

    #[getter]
    fn ess_per_second(&self) -> f64 {
        self.inner.ess_per_second
    }

    #[getter]
    fn acceptance_rate(&self) -> f64 {
        self.inner.acceptance_rate
    }

    #[getter]
    fn divergences(&self) -> usize {
        self.inner.divergences
    }

    fn is_converged(&self) -> bool {
        self.inner.is_converged()
    }

    fn warnings(&self) -> Vec<&'static str> {
        self.inner.warnings()
    }

    fn __repr__(&self) -> String {
        format!(
            "ChainDiagnostics(r_hat={:.3}, ess={:.1}, acceptance_rate={:.3}, converged={})",
            self.inner.r_hat,
            self.inner.ess,
            self.inner.acceptance_rate,
            self.inner.is_converged()
        )
    }
}

/// Simple forward sampling for benchmarking
#[pyfunction]
#[pyo3(signature = (dist, size, seed=None))]
fn forward_sample(
    py: Python<'_>,
    dist: &Bound<'_, PyAny>,
    size: usize,
    seed: Option<u64>,
) -> PyResult<Py<PyArray1<f64>>> {
    // Check distribution type and delegate to its sample_n method
    if let Ok(normal) = dist.extract::<PyRef<PyNormal>>() {
        return Ok(normal.sample_n(py, size, seed));
    }
    if let Ok(beta) = dist.extract::<PyRef<PyBeta>>() {
        return Ok(beta.sample_n(py, size, seed));
    }
    if let Ok(uniform) = dist.extract::<PyRef<PyUniform>>() {
        return Ok(uniform.sample_n(py, size, seed));
    }
    if let Ok(gamma) = dist.extract::<PyRef<PyGamma>>() {
        return Ok(gamma.sample_n(py, size, seed));
    }
    if let Ok(bernoulli) = dist.extract::<PyRef<PyBernoulli>>() {
        return Ok(bernoulli.sample_n(py, size, seed));
    }
    if let Ok(categorical) = dist.extract::<PyRef<PyCategorical>>() {
        return Ok(categorical.sample_n(py, size, seed));
    }

    Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
        "Unsupported distribution type",
    ))
}

/// Factory function for Normal distribution
#[pyfunction]
#[pyo3(name = "normal")]
fn py_normal(mean: f64, std: f64) -> PyResult<PyNormal> {
    PyNormal::new(mean, std)
}

/// Factory function for Beta distribution
#[pyfunction]
#[pyo3(name = "beta")]
fn py_beta(alpha: f64, beta: f64) -> PyResult<PyBeta> {
    PyBeta::new(alpha, beta)
}

/// Factory function for Uniform distribution
#[pyfunction]
#[pyo3(name = "uniform")]
fn py_uniform(low: f64, high: f64) -> PyResult<PyUniform> {
    PyUniform::new(low, high)
}

/// Factory function for Gamma distribution
#[pyfunction]
#[pyo3(name = "gamma")]
fn py_gamma(shape: f64, rate: f64) -> PyResult<PyGamma> {
    PyGamma::new(shape, rate)
}

/// Factory function for Bernoulli distribution
#[pyfunction]
#[pyo3(name = "bernoulli")]
fn py_bernoulli(p: f64) -> PyResult<PyBernoulli> {
    PyBernoulli::new(p)
}

/// Factory function for Categorical distribution
#[pyfunction]
#[pyo3(name = "categorical")]
fn py_categorical(probs: Vec<f64>) -> PyResult<PyCategorical> {
    PyCategorical::new(probs)
}

/// Create InitMethod.FromPrior
#[pyfunction]
fn from_prior(py: Python<'_>) -> PyResult<PyObject> {
    Py::new(py, PyFromPrior).map(|obj| obj.into_any()).map(|obj| obj.into())
}

/// Create InitMethod.FromValue
#[pyfunction]
fn from_value(py: Python<'_>, values: Vec<f64>) -> PyResult<PyObject> {
    Py::new(py, PyFromValue { values })
        .map(|obj| obj.into_any())
        .map(|obj| obj.into())
}

/// Create InitMethod.Jittered
#[pyfunction]
fn jittered(py: Python<'_>, scale: f64) -> PyResult<PyObject> {
    Py::new(py, PyJittered { scale })
        .map(|obj| obj.into_any())
        .map(|obj| obj.into())
}

/// Aleator Python module
#[pymodule]
fn _aleator_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Core classes
    m.add_class::<PyContext>()?;
    m.add_class::<PyExecutionTrace>()?;
    m.add_class::<PyTraceSite>()?;

    // Distributions
    m.add_class::<PyNormal>()?;
    m.add_class::<PyBeta>()?;
    m.add_class::<PyUniform>()?;
    m.add_class::<PyGamma>()?;
    m.add_class::<PyBernoulli>()?;
    m.add_class::<PyCategorical>()?;

    // MCMC
    m.add_class::<PyMCMCConfig>()?;
    m.add_class::<PyInitMethod>()?;
    m.add_class::<PyFromPrior>()?;
    m.add_class::<PyFromValue>()?;
    m.add_class::<PyJittered>()?;
    m.add_class::<PyMetropolisHastings>()?;
    m.add_class::<PyMCMCResult>()?;
    m.add_class::<PyChainDiagnostics>()?;

    // Functions
    m.add_function(wrap_pyfunction!(forward_sample, m)?)?;
    m.add_function(wrap_pyfunction!(py_normal, m)?)?;
    m.add_function(wrap_pyfunction!(py_beta, m)?)?;
    m.add_function(wrap_pyfunction!(py_uniform, m)?)?;
    m.add_function(wrap_pyfunction!(py_gamma, m)?)?;
    m.add_function(wrap_pyfunction!(py_bernoulli, m)?)?;
    m.add_function(wrap_pyfunction!(py_categorical, m)?)?;
    m.add_function(wrap_pyfunction!(from_prior, m)?)?;
    m.add_function(wrap_pyfunction!(from_value, m)?)?;
    m.add_function(wrap_pyfunction!(jittered, m)?)?;

    // Version
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;

    Ok(())
}
