//! Python wrappers for probability distributions

use aleator_core::distributions::{
    Bernoulli, Beta, Categorical, Distribution, Gamma, Normal, Uniform, bernoulli, categorical, gamma, normal, uniform,
};
use numpy::{IntoPyArray, PyArray1, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rand::SeedableRng;
use rand::rngs::StdRng;

/// Normal (Gaussian) distribution
#[pyclass(name = "Normal")]
pub struct PyNormal {
    pub inner: Normal,
    mean: f64,
    std: f64,
}

#[pymethods]
impl PyNormal {
    #[new]
    pub fn new(mean: f64, std: f64) -> PyResult<Self> {
        if std <= 0.0 {
            return Err(PyValueError::new_err("Standard deviation must be positive"));
        }
        Ok(Self {
            inner: normal(mean, std),
            mean,
            std,
        })
    }

    #[getter]
    const fn mean(&self) -> f64 {
        self.mean
    }

    #[getter]
    const fn std(&self) -> f64 {
        self.std
    }

    fn sample(&self, seed: Option<u64>) -> f64 {
        let mut rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => {
                let mut rng = rand::rng();
                StdRng::from_rng(&mut rng)
            }
        };
        self.inner.sample(&mut rng)
    }

    fn sample_n<'py>(&self, py: Python<'py>, n: usize, seed: Option<u64>) -> Bound<'py, PyArray1<f64>> {
        let mut rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => {
                let mut rng = rand::rng();
                StdRng::from_rng(&mut rng)
            }
        };
        let samples: Vec<f64> = (0..n).map(|_| self.inner.sample(&mut rng)).collect();
        samples.into_pyarray(py)
    }

    fn log_prob(&self, value: f64) -> f64 {
        self.inner.log_prob(value)
    }

    fn log_prob_batch<'py>(
        &self,
        py: Python<'py>,
        values: &Bound<'py, PyArray1<f64>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let values_readonly = values.readonly();
        let values_slice = values_readonly.as_slice()?;
        let log_probs: Vec<f64> = values_slice.iter().map(|&v| self.inner.log_prob(v)).collect();
        Ok(log_probs.into_pyarray(py))
    }

    fn __repr__(&self) -> String {
        format!("Normal(mean={}, std={})", self.mean, self.std)
    }
}

/// Beta distribution
#[pyclass(name = "Beta")]
pub struct PyBeta {
    pub inner: Beta,
    alpha: f64,
    beta: f64,
}

#[pymethods]
impl PyBeta {
    #[new]
    pub fn new(alpha: f64, beta_val: f64) -> PyResult<Self> {
        if alpha <= 0.0 || beta_val <= 0.0 {
            return Err(PyValueError::new_err("Alpha and beta must be positive"));
        }
        Ok(Self {
            inner: aleator_core::distributions::beta(alpha, beta_val),
            alpha,
            beta: beta_val,
        })
    }

    #[getter]
    const fn alpha(&self) -> f64 {
        self.alpha
    }

    #[getter]
    const fn beta(&self) -> f64 {
        self.beta
    }

    fn sample(&self, seed: Option<u64>) -> f64 {
        let mut rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => {
                let mut rng = rand::rng();
                StdRng::from_rng(&mut rng)
            }
        };
        self.inner.sample(&mut rng)
    }

    fn sample_n<'py>(&self, py: Python<'py>, n: usize, seed: Option<u64>) -> Bound<'py, PyArray1<f64>> {
        let mut rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => {
                let mut rng = rand::rng();
                StdRng::from_rng(&mut rng)
            }
        };
        let samples: Vec<f64> = (0..n).map(|_| self.inner.sample(&mut rng)).collect();
        samples.into_pyarray(py)
    }

    fn log_prob(&self, value: f64) -> f64 {
        self.inner.log_prob(value)
    }

    fn log_prob_batch<'py>(
        &self,
        py: Python<'py>,
        values: &Bound<'py, PyArray1<f64>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let values_readonly = values.readonly();
        let values_slice = values_readonly.as_slice()?;
        let log_probs: Vec<f64> = values_slice.iter().map(|&v| self.inner.log_prob(v)).collect();
        Ok(log_probs.into_pyarray(py))
    }

    fn __repr__(&self) -> String {
        format!("Beta(alpha={}, beta={})", self.alpha, self.beta)
    }
}

/// Uniform distribution
#[pyclass(name = "Uniform")]
pub struct PyUniform {
    pub inner: Uniform,
    low: f64,
    high: f64,
}

#[pymethods]
impl PyUniform {
    #[new]
    pub fn new(low: f64, high: f64) -> PyResult<Self> {
        if low >= high {
            return Err(PyValueError::new_err("Low must be less than high"));
        }
        Ok(Self {
            inner: uniform(low, high),
            low,
            high,
        })
    }

    #[getter]
    const fn low(&self) -> f64 {
        self.low
    }

    #[getter]
    const fn high(&self) -> f64 {
        self.high
    }

    fn sample(&self, seed: Option<u64>) -> f64 {
        let mut rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => {
                let mut rng = rand::rng();
                StdRng::from_rng(&mut rng)
            }
        };
        self.inner.sample(&mut rng)
    }

    fn sample_n<'py>(&self, py: Python<'py>, n: usize, seed: Option<u64>) -> Bound<'py, PyArray1<f64>> {
        let mut rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => {
                let mut rng = rand::rng();
                StdRng::from_rng(&mut rng)
            }
        };
        let samples: Vec<f64> = (0..n).map(|_| self.inner.sample(&mut rng)).collect();
        samples.into_pyarray(py)
    }

    fn log_prob(&self, value: f64) -> f64 {
        self.inner.log_prob(value)
    }

    fn log_prob_batch<'py>(
        &self,
        py: Python<'py>,
        values: &Bound<'py, PyArray1<f64>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let values_readonly = values.readonly();
        let values_slice = values_readonly.as_slice()?;
        let log_probs: Vec<f64> = values_slice.iter().map(|&v| self.inner.log_prob(v)).collect();
        Ok(log_probs.into_pyarray(py))
    }

    fn __repr__(&self) -> String {
        format!("Uniform(low={}, high={})", self.low, self.high)
    }
}

/// Gamma distribution
#[pyclass(name = "Gamma")]
pub struct PyGamma {
    pub inner: Gamma,
    shape: f64,
    rate: f64,
}

#[pymethods]
impl PyGamma {
    #[new]
    pub fn new(shape: f64, rate: f64) -> PyResult<Self> {
        if shape <= 0.0 || rate <= 0.0 {
            return Err(PyValueError::new_err("Shape and rate must be positive"));
        }
        Ok(Self {
            inner: gamma(shape, rate),
            shape,
            rate,
        })
    }

    #[getter]
    const fn shape(&self) -> f64 {
        self.shape
    }

    #[getter]
    const fn rate(&self) -> f64 {
        self.rate
    }

    fn sample(&self, seed: Option<u64>) -> f64 {
        let mut rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => {
                let mut rng = rand::rng();
                StdRng::from_rng(&mut rng)
            }
        };
        self.inner.sample(&mut rng)
    }

    fn sample_n<'py>(&self, py: Python<'py>, n: usize, seed: Option<u64>) -> Bound<'py, PyArray1<f64>> {
        let mut rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => {
                let mut rng = rand::rng();
                StdRng::from_rng(&mut rng)
            }
        };
        let samples: Vec<f64> = (0..n).map(|_| self.inner.sample(&mut rng)).collect();
        samples.into_pyarray(py)
    }

    fn log_prob(&self, value: f64) -> f64 {
        self.inner.log_prob(value)
    }

    fn log_prob_batch<'py>(
        &self,
        py: Python<'py>,
        values: &Bound<'py, PyArray1<f64>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let values_readonly = values.readonly();
        let values_slice = values_readonly.as_slice()?;
        let log_probs: Vec<f64> = values_slice.iter().map(|&v| self.inner.log_prob(v)).collect();
        Ok(log_probs.into_pyarray(py))
    }

    fn __repr__(&self) -> String {
        format!("Gamma(shape={}, rate={})", self.shape, self.rate)
    }
}

/// Bernoulli distribution
#[pyclass(name = "Bernoulli")]
pub struct PyBernoulli {
    pub inner: Bernoulli,
    p: f64,
}

#[pymethods]
impl PyBernoulli {
    #[new]
    pub fn new(p: f64) -> PyResult<Self> {
        if !(0.0..=1.0).contains(&p) {
            return Err(PyValueError::new_err("Probability must be between 0 and 1"));
        }
        Ok(Self { inner: bernoulli(p), p })
    }

    #[getter]
    const fn p(&self) -> f64 {
        self.p
    }

    fn sample(&self, seed: Option<u64>) -> f64 {
        let mut rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => {
                let mut rng = rand::rng();
                StdRng::from_rng(&mut rng)
            }
        };
        self.inner.sample(&mut rng)
    }

    fn sample_n<'py>(&self, py: Python<'py>, n: usize, seed: Option<u64>) -> Bound<'py, PyArray1<f64>> {
        let mut rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => {
                let mut rng = rand::rng();
                StdRng::from_rng(&mut rng)
            }
        };
        let samples: Vec<f64> = (0..n).map(|_| self.inner.sample(&mut rng)).collect();
        samples.into_pyarray(py)
    }

    fn log_prob(&self, value: f64) -> f64 {
        self.inner.log_prob(value)
    }

    fn log_prob_batch<'py>(
        &self,
        py: Python<'py>,
        values: &Bound<'py, PyArray1<f64>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let values_readonly = values.readonly();
        let values_slice = values_readonly.as_slice()?;
        let log_probs: Vec<f64> = values_slice.iter().map(|&v| self.inner.log_prob(v)).collect();
        Ok(log_probs.into_pyarray(py))
    }

    fn __repr__(&self) -> String {
        format!("Bernoulli(p={})", self.p)
    }
}

/// Categorical distribution
#[pyclass(name = "Categorical")]
pub struct PyCategorical {
    pub inner: Categorical,
    probs: Vec<f64>,
}

#[pymethods]
impl PyCategorical {
    #[new]
    pub fn new(probs: Vec<f64>) -> PyResult<Self> {
        // Validate probabilities
        if probs.is_empty() {
            return Err(PyValueError::new_err("Probabilities cannot be empty"));
        }
        if probs.iter().any(|&p| p < 0.0 || !p.is_finite()) {
            return Err(PyValueError::new_err("Probabilities must be non-negative and finite"));
        }
        let sum: f64 = probs.iter().sum();
        if (sum - 1.0).abs() > 1e-6 {
            return Err(PyValueError::new_err("Probabilities must sum to 1"));
        }
        Ok(Self {
            inner: categorical(&probs),
            probs,
        })
    }

    #[getter]
    fn probs(&self, py: Python<'_>) -> PyResult<PyObject> {
        Ok(self.probs.clone().into_pyobject(py)?.into_any().into())
    }

    fn sample(&self, seed: Option<u64>) -> f64 {
        let mut rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => {
                let mut rng = rand::rng();
                StdRng::from_rng(&mut rng)
            }
        };
        self.inner.sample(&mut rng)
    }

    fn sample_n<'py>(&self, py: Python<'py>, n: usize, seed: Option<u64>) -> Bound<'py, PyArray1<f64>> {
        let mut rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => {
                let mut rng = rand::rng();
                StdRng::from_rng(&mut rng)
            }
        };
        let samples: Vec<f64> = (0..n).map(|_| self.inner.sample(&mut rng)).collect();
        samples.into_pyarray(py)
    }

    fn log_prob(&self, value: f64) -> f64 {
        self.inner.log_prob(value)
    }

    fn log_prob_batch<'py>(
        &self,
        py: Python<'py>,
        values: &Bound<'py, PyArray1<f64>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let values_readonly = values.readonly();
        let values_slice = values_readonly.as_slice()?;
        let log_probs: Vec<f64> = values_slice.iter().map(|&v| self.inner.log_prob(v)).collect();
        Ok(log_probs.into_pyarray(py))
    }

    fn __repr__(&self) -> String {
        format!("Categorical(probs={:?})", self.probs)
    }
}

/// Factory function for Normal distribution
#[pyfunction]
#[pyo3(name = "normal")]
pub fn py_normal(mean: f64, std: f64) -> PyResult<PyNormal> {
    PyNormal::new(mean, std)
}

/// Factory function for Beta distribution
#[pyfunction]
#[pyo3(name = "beta")]
pub fn py_beta(alpha: f64, beta_val: f64) -> PyResult<PyBeta> {
    PyBeta::new(alpha, beta_val)
}

/// Factory function for Uniform distribution
#[pyfunction]
#[pyo3(name = "uniform")]
pub fn py_uniform(low: f64, high: f64) -> PyResult<PyUniform> {
    PyUniform::new(low, high)
}

/// Factory function for Gamma distribution
#[pyfunction]
#[pyo3(name = "gamma")]
pub fn py_gamma(shape: f64, rate: f64) -> PyResult<PyGamma> {
    PyGamma::new(shape, rate)
}

/// Factory function for Bernoulli distribution
#[pyfunction]
#[pyo3(name = "bernoulli")]
pub fn py_bernoulli(p: f64) -> PyResult<PyBernoulli> {
    PyBernoulli::new(p)
}

/// Factory function for Categorical distribution
#[pyfunction]
#[pyo3(name = "categorical")]
pub fn py_categorical(probs: Vec<f64>) -> PyResult<PyCategorical> {
    PyCategorical::new(probs)
}
