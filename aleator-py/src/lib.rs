//! Python bindings for Aleator probabilistic programming library
//!
//! This module provides Python bindings for Aleator's MCMC algorithms,
//! enabling seamless integration with Python-based benchmarking suites.

use aleator::context::{Context, ExecutionTrace, SampleSite};
use aleator::inference::{ChainDiagnostics, InferenceConfig, InferenceError, InferenceResult, MCMCConfig, MCMCResult};
use aleator::scalar::{Scalar, SimpleScalar};
use aleator_core::distributions::{Distribution, Normal};
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::collections::HashMap;

/// Python wrapper for Aleator's SimpleScalar
#[pyclass(name = "SimpleScalar")]
#[derive(Clone, Debug)]
struct PySimpleScalar(SimpleScalar);

#[pymethods]
impl PySimpleScalar {
    #[new]
    fn new(value: f64) -> Self {
        Self(SimpleScalar::from_f64(value))
    }

    fn to_f64(&self) -> f64 {
        self.0.to_f64()
    }

    fn __repr__(&self) -> String {
        format!("SimpleScalar({})", self.0.to_f64())
    }

    fn __add__(&self, other: &Self) -> Self {
        Self(self.0 + other.0)
    }

    fn __sub__(&self, other: &Self) -> Self {
        Self(self.0 - other.0)
    }

    fn __mul__(&self, other: &Self) -> Self {
        Self(self.0 * other.0)
    }

    fn __truediv__(&self, other: &Self) -> Self {
        Self(self.0 / other.0)
    }
}

/// Python wrapper for Aleator's Normal distribution
#[pyclass(name = "Normal")]
struct PyNormal {
    inner: Normal,
}

#[pymethods]
impl PyNormal {
    #[new]
    fn new(mean: f64, std: f64) -> PyResult<Self> {
        Ok(Self {
            inner: aleator_core::distributions::normal(mean, std),
        })
    }

    fn sample(&self, py: Python<'_>) -> PyResult<f64> {
        let mut rng = rand::thread_rng();
        let value = self.inner.sample(&mut rng);
        Ok(value.to_f64())
    }

    fn log_prob(&self, value: f64) -> f64 {
        let scalar_value = SimpleScalar::from_f64(value);
        self.inner.log_prob(scalar_value).to_f64()
    }
}

/// Python wrapper for Aleator's ExecutionTrace
#[pyclass(name = "ExecutionTrace")]
struct PyExecutionTrace {
    inner: ExecutionTrace<SimpleScalar>,
}

#[pymethods]
impl PyExecutionTrace {
    #[new]
    fn new() -> Self {
        Self {
            inner: ExecutionTrace::new(),
        }
    }

    fn total_log_prob(&self) -> f64 {
        self.inner.total_log_prob().to_f64()
    }

    fn len(&self) -> usize {
        self.inner.len()
    }

    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    fn get_sites(&self, py: Python<'_>) -> PyResult<PyObject> {
        let dict = PyDict::new_bound(py);

        for (address, site) in self.inner.iter_sites() {
            let site_dict = PyDict::new_bound(py);
            site_dict.set_item("address", address)?;
            site_dict.set_item("value", site.value.to_f64())?;
            site_dict.set_item("log_prob", site.log_prob.to_f64())?;
            site_dict.set_item("is_observed", site.is_observed)?;
            site_dict.set_item("dist_type", &site.dist_info.type_name)?;
            site_dict.set_item("dist_params", &site.dist_info.parameters)?;

            dict.set_item(address, site_dict)?;
        }

        Ok(dict.into())
    }
}

/// Python wrapper for Aleator's Context
#[pyclass(name = "Context")]
struct PyContext {
    inner: Context<SimpleScalar>,
}

#[pymethods]
impl PyContext {
    #[new]
    fn new() -> Self {
        Self { inner: Context::new() }
    }

    fn sample(&mut self, name: &str, distribution: &PyNormal) -> PyResult<f64> {
        let result = self
            .inner
            .sample(name, &distribution.inner)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{e}")))?;
        Ok(result.to_f64())
    }

    fn observe(&mut self, name: &str, distribution: &PyNormal, observed: f64) -> PyResult<()> {
        self.inner
            .observe(name, &distribution.inner, observed)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{e}")))?;
        Ok(())
    }

    fn get_trace(&self) -> PyResult<PyExecutionTrace> {
        let trace = self
            .inner
            .trace()
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{e}")))?;
        Ok(PyExecutionTrace { inner: trace })
    }
}

/// Python wrapper for MCMC configuration
#[pyclass(name = "MCMCConfig")]
#[derive(Clone)]
struct PyMCMCConfig {
    inner: MCMCConfig,
}

#[pymethods]
impl PyMCMCConfig {
    #[new]
    #[pyo3(signature = (chains=4, warmup=1000, samples=1000, thin=1, seed=None))]
    fn new(chains: usize, warmup: usize, samples: usize, thin: usize, seed: Option<u64>) -> Self {
        let mut config = MCMCConfig::new()
            .chains(chains)
            .warmup(warmup)
            .samples(samples)
            .thin(thin);

        if let Some(s) = seed {
            config = config.seed(Some(s));
        }

        Self { inner: config }
    }

    fn validate(&self) -> PyResult<()> {
        self.inner
            .validate()
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(format!("{e}")))?;
        Ok(())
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
}

/// Python wrapper for Chain Diagnostics
#[pyclass(name = "ChainDiagnostics")]
struct PyChainDiagnostics {
    inner: ChainDiagnostics,
}

#[pymethods]
impl PyChainDiagnostics {
    #[staticmethod]
    fn compute(py: Python<'_>, chains: &PyList) -> PyResult<Self> {
        let mut chain_data = Vec::new();

        for chain in chains {
            let chain_array: PyReadonlyArray1<f64> = chain.extract()?;
            let chain_vec = chain_array.as_slice()?.to_vec();
            chain_data.push(chain_vec);
        }

        let diagnostics = ChainDiagnostics::compute(&chain_data)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{e}")))?;

        Ok(Self { inner: diagnostics })
    }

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

    fn warnings(&self) -> Vec<String> {
        self.inner.warnings().iter().map(|s| s.to_string()).collect()
    }
}

/// Python wrapper for MCMC Results
#[pyclass(name = "MCMCResult")]
struct PyMCMCResult {
    samples: Vec<f64>,
    chains: Vec<Vec<f64>>,
    diagnostics: ChainDiagnostics,
}

#[pymethods]
impl PyMCMCResult {
    #[getter]
    fn samples(&self, py: Python<'_>) -> PyResult<Py<PyArray1<f64>>> {
        Ok(PyArray1::from_slice_bound(py, &self.samples).unbind())
    }

    #[getter]
    fn chains(&self, py: Python<'_>) -> PyResult<PyObject> {
        let list = PyList::empty_bound(py);
        for chain in &self.chains {
            let array = PyArray1::from_slice_bound(py, chain);
            list.append(array)?;
        }
        Ok(list.into())
    }

    #[getter]
    fn diagnostics(&self) -> PyChainDiagnostics {
        PyChainDiagnostics {
            inner: self.diagnostics.clone(),
        }
    }

    fn len(&self) -> usize {
        self.samples.len()
    }
}

/// High-level MCMC sampling function
#[pyfunction]
#[pyo3(signature = (model_fn, config, **kwargs))]
fn run_mcmc(
    py: Python<'_>,
    model_fn: PyObject,
    config: &PyMCMCConfig,
    kwargs: Option<&PyDict>,
) -> PyResult<PyMCMCResult> {
    // This is a simplified version - in practice, we'd need to handle
    // more complex model execution with proper trace replay
    py.allow_threads(|| {
        Err(PyErr::new::<pyo3::exceptions::PyNotImplementedError, _>(
            "Full MCMC implementation coming soon",
        ))
    })
}

/// Forward sampling function for benchmarking
#[pyfunction]
fn forward_sample(py: Python<'_>, model_fn: PyObject, num_samples: usize, seed: Option<u64>) -> PyResult<Vec<f64>> {
    // Simplified forward sampling implementation
    py.allow_threads(|| {
        let mut samples = Vec::with_capacity(num_samples);

        // This would integrate with the actual Aleator forward sampling
        // For now, we return dummy data to establish the interface
        for i in 0..num_samples {
            samples.push(i as f64 * 0.1);
        }

        Ok(samples)
    })
}

/// Performance benchmarking utilities
#[pymodule]
fn _aleator_py(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySimpleScalar>()?;
    m.add_class::<PyNormal>()?;
    m.add_class::<PyExecutionTrace>()?;
    m.add_class::<PyContext>()?;
    m.add_class::<PyMCMCConfig>()?;
    m.add_class::<PyChainDiagnostics>()?;
    m.add_class::<PyMCMCResult>()?;
    m.add_function(wrap_pyfunction!(run_mcmc, m)?)?;
    m.add_function(wrap_pyfunction!(forward_sample, m)?)?;

    // Add version info
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;

    Ok(())
}
