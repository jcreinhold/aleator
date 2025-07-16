//! Python bindings for Aleator probabilistic programming library

use aleator_core::distributions::{Distribution, Normal};
use numpy::{PyArray1, PyArrayMethods};
use pyo3::prelude::*;
use rand::SeedableRng;

/// Normal distribution with Python bindings
#[pyclass(name = "Normal")]
#[derive(Clone)]
struct PyNormal {
    inner: Normal,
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
            inner: aleator_core::distributions::normal(mean, std),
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
        let mut samples = Vec::with_capacity(size);

        match seed {
            Some(s) => {
                let mut rng = rand::rngs::StdRng::seed_from_u64(s);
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

        PyArray1::from_vec(py, samples).into()
    }

    /// Compute log probability of a value
    fn log_prob(&self, value: f64) -> f64 {
        self.inner.log_prob(value)
    }

    /// Compute log probabilities for multiple values
    fn log_prob_batch(&self, py: Python<'_>, values: &Bound<'_, PyArray1<f64>>) -> PyResult<Py<PyArray1<f64>>> {
        let values_readonly = values.try_readonly()?;
        let values_slice = values_readonly.as_slice()?;

        let log_probs: Vec<f64> = values_slice.iter().map(|&v| self.inner.log_prob(v)).collect();

        Ok(PyArray1::from_vec(py, log_probs).into())
    }

    fn __repr__(&self) -> String {
        format!("Normal(mean={}, std={})", self.mean(), self.std())
    }

    #[getter]
    fn mean(&self) -> f64 {
        // This would ideally come from the distribution itself
        // For now, we'll need to parse it from the debug representation
        0.0 // Placeholder
    }

    #[getter]
    fn std(&self) -> f64 {
        // This would ideally come from the distribution itself
        // For now, we'll need to parse it from the debug representation
        1.0 // Placeholder
    }
}

/// Beta distribution with Python bindings
#[pyclass(name = "Beta")]
#[derive(Clone)]
struct PyBeta {
    inner: aleator_core::distributions::Beta,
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
        })
    }

    fn sample(&self) -> f64 {
        let mut rng = rand::rng();
        self.inner.sample(&mut rng)
    }

    #[pyo3(signature = (size, seed=None))]
    fn sample_n(&self, py: Python<'_>, size: usize, seed: Option<u64>) -> Py<PyArray1<f64>> {
        let mut samples = Vec::with_capacity(size);

        match seed {
            Some(s) => {
                let mut rng = rand::rngs::StdRng::seed_from_u64(s);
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

        PyArray1::from_vec(py, samples).into()
    }

    fn log_prob(&self, value: f64) -> PyResult<f64> {
        if !(0.0..=1.0).contains(&value) {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Value must be in [0, 1] for Beta distribution",
            ));
        }
        Ok(self.inner.log_prob(value))
    }

    fn __repr__(&self) -> String {
        format!("Beta(alpha={}, beta={})", self.alpha(), self.beta())
    }

    #[getter]
    fn alpha(&self) -> f64 {
        1.0 // Placeholder
    }

    #[getter]
    fn beta(&self) -> f64 {
        1.0 // Placeholder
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
    // Check if it's a Normal distribution
    if let Ok(normal) = dist.extract::<PyRef<PyNormal>>() {
        return Ok(normal.sample_n(py, size, seed));
    }

    // Check if it's a Beta distribution
    if let Ok(beta) = dist.extract::<PyRef<PyBeta>>() {
        return Ok(beta.sample_n(py, size, seed));
    }

    Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
        "Unsupported distribution type",
    ))
}

/// Aleator Python module
#[pymodule]
fn _aleator_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyNormal>()?;
    m.add_class::<PyBeta>()?;
    m.add_function(pyo3::wrap_pyfunction!(forward_sample, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
