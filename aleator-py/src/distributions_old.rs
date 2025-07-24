//! Python wrappers for probability distributions

use crate::backend::PyNativeBackend;
use aleator_core::backend::{NativeBackend, TensorOps};
use aleator_core::distributions::{
    Bernoulli, Beta, Categorical, Distribution, Gamma, Normal, Uniform, bernoulli, beta, categorical, gamma, normal,
    uniform,
};
use numpy::{IntoPyArray, PyArray1, PyArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use rand::SeedableRng;
use rand::rngs::StdRng;
use std::sync::Arc;

/// Normal (Gaussian) distribution (old implementation)
#[pyclass(name = "NormalOld")]
pub struct PyNormalOld {
    pub inner: Normal<NativeBackend<f64>>,
    backend: Arc<NativeBackend<f64>>,
    mean: f64,
    std: f64,
}

#[pymethods]
impl PyNormalOld {
    #[new]
    pub fn new(backend: &PyNativeBackend, mean: f64, std: f64) -> PyResult<Self> {
        if std <= 0.0 {
            return Err(PyValueError::new_err("Standard deviation must be positive"));
        }
        Ok(Self {
            inner: normal(&*backend.inner, mean, std),
            backend: Arc::clone(&backend.inner),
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

    #[pyo3(signature = (seed=None))]
    fn sample(&self, seed: Option<u64>) -> f64 {
        let mut rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => StdRng::from_os_rng(),
        };
        self.inner.sample(&mut rng).as_scalar()
    }

    #[pyo3(signature = (n, seed=None))]
    fn sample_n<'py>(&self, py: Python<'py>, n: usize, seed: Option<u64>) -> Bound<'py, PyArray1<f64>> {
        let mut rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => StdRng::from_os_rng(),
        };
        let samples: Vec<f64> = (0..n).map(|_| self.inner.sample(&mut rng).as_scalar()).collect();
        samples.into_pyarray(py)
    }

    fn log_prob(&self, value: f64) -> f64 {
        let tensor = self.backend.scalar(value);
        self.inner.log_prob(&tensor).as_scalar()
    }

    fn log_prob_batch<'py>(
        &self,
        py: Python<'py>,
        values: &Bound<'py, PyArray1<f64>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let values_readonly = values.readonly();
        let values_slice = values_readonly.as_slice()?;
        let log_probs: Vec<f64> = values_slice
            .iter()
            .map(|&v| {
                let tensor = self.backend.scalar(v);
                self.inner.log_prob(&tensor).as_scalar()
            })
            .collect();
        Ok(log_probs.into_pyarray(py))
    }

    fn __repr__(&self) -> String {
        format!("Normal(mean={:.1}, std={:.1})", self.mean, self.std)
    }
}

/// Beta distribution (old implementation)
#[pyclass(name = "BetaOld")]
pub struct PyBeta {
    pub inner: Beta<NativeBackend<f64>>,
    backend: Arc<NativeBackend<f64>>,
    alpha: f64,
    beta: f64,
}

#[pymethods]
impl PyBeta {
    #[new]
    pub fn new(backend: &PyNativeBackend, alpha: f64, beta_val: f64) -> PyResult<Self> {
        if alpha <= 0.0 || beta_val <= 0.0 {
            return Err(PyValueError::new_err("Alpha and beta must be positive"));
        }
        Ok(Self {
            inner: beta(&*backend.inner, alpha, beta_val),
            backend: Arc::clone(&backend.inner),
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

    #[pyo3(signature = (seed=None))]
    fn sample(&self, seed: Option<u64>) -> f64 {
        let mut rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => StdRng::from_os_rng(),
        };
        self.inner.sample(&mut rng).as_scalar()
    }

    #[pyo3(signature = (n, seed=None))]
    fn sample_n<'py>(&self, py: Python<'py>, n: usize, seed: Option<u64>) -> Bound<'py, PyArray1<f64>> {
        let mut rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => StdRng::from_os_rng(),
        };
        let samples: Vec<f64> = (0..n).map(|_| self.inner.sample(&mut rng).as_scalar()).collect();
        samples.into_pyarray(py)
    }

    fn log_prob(&self, value: f64) -> PyResult<f64> {
        // Return -inf for out-of-bounds values instead of error
        if !(0.0..=1.0).contains(&value) {
            return Ok(f64::NEG_INFINITY);
        }
        let tensor = self.backend.scalar(value);
        Ok(self.inner.log_prob(&tensor).as_scalar())
    }

    fn log_prob_batch<'py>(
        &self,
        py: Python<'py>,
        values: &Bound<'py, PyArray1<f64>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let values_readonly = values.readonly();
        let values_slice = values_readonly.as_slice()?;

        // Don't validate - handle out-of-bounds values in the map below

        let log_probs: Vec<f64> = values_slice
            .iter()
            .map(|&v| {
                if (0.0..=1.0).contains(&v) {
                    let tensor = self.backend.scalar(v);
                    self.inner.log_prob(&tensor).as_scalar()
                } else {
                    f64::NEG_INFINITY
                }
            })
            .collect();
        Ok(log_probs.into_pyarray(py))
    }

    fn __repr__(&self) -> String {
        format!("Beta(alpha={:.1}, beta={:.1})", self.alpha, self.beta)
    }
}

/// Uniform distribution
#[pyclass(name = "Uniform")]
pub struct PyUniform {
    pub inner: Uniform<NativeBackend<f64>>,
    backend: Arc<NativeBackend<f64>>,
    low: f64,
    high: f64,
}

#[pymethods]
impl PyUniform {
    #[new]
    pub fn new(backend: &PyNativeBackend, low: f64, high: f64) -> PyResult<Self> {
        if low >= high {
            return Err(PyValueError::new_err("Low must be less than high"));
        }
        Ok(Self {
            inner: uniform(&*backend.inner, low, high),
            backend: Arc::clone(&backend.inner),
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

    #[pyo3(signature = (seed=None))]
    fn sample(&self, seed: Option<u64>) -> f64 {
        let mut rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => StdRng::from_os_rng(),
        };
        self.inner.sample(&mut rng).as_scalar()
    }

    #[pyo3(signature = (n, seed=None))]
    fn sample_n<'py>(&self, py: Python<'py>, n: usize, seed: Option<u64>) -> Bound<'py, PyArray1<f64>> {
        let mut rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => StdRng::from_os_rng(),
        };
        let samples: Vec<f64> = (0..n).map(|_| self.inner.sample(&mut rng).as_scalar()).collect();
        samples.into_pyarray(py)
    }

    fn log_prob(&self, value: f64) -> PyResult<f64> {
        // Return -inf for out-of-bounds values instead of error
        if !(self.low..=self.high).contains(&value) {
            return Ok(f64::NEG_INFINITY);
        }
        let tensor = self.backend.scalar(value);
        Ok(self.inner.log_prob(&tensor).as_scalar())
    }

    fn log_prob_batch<'py>(
        &self,
        py: Python<'py>,
        values: &Bound<'py, PyArray1<f64>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let values_readonly = values.readonly();
        let values_slice = values_readonly.as_slice()?;

        // Don't validate - just return -inf for out-of-bounds values

        let log_probs: Vec<f64> = values_slice
            .iter()
            .map(|&v| {
                if (self.low..=self.high).contains(&v) {
                    let tensor = self.backend.scalar(v);
                    self.inner.log_prob(&tensor).as_scalar()
                } else {
                    f64::NEG_INFINITY
                }
            })
            .collect();
        Ok(log_probs.into_pyarray(py))
    }

    fn __repr__(&self) -> String {
        format!("Uniform(low={:.1}, high={:.1})", self.low, self.high)
    }
}

/// Gamma distribution
#[pyclass(name = "Gamma")]
pub struct PyGamma {
    pub inner: Gamma<NativeBackend<f64>>,
    backend: Arc<NativeBackend<f64>>,
    shape: f64,
    rate: f64,
}

#[pymethods]
impl PyGamma {
    #[new]
    pub fn new(backend: &PyNativeBackend, shape: f64, rate: f64) -> PyResult<Self> {
        if shape <= 0.0 || rate <= 0.0 {
            return Err(PyValueError::new_err("Shape and rate must be positive"));
        }
        Ok(Self {
            inner: gamma(&*backend.inner, shape, rate),
            backend: Arc::clone(&backend.inner),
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

    #[pyo3(signature = (seed=None))]
    fn sample(&self, seed: Option<u64>) -> f64 {
        let mut rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => StdRng::from_os_rng(),
        };
        self.inner.sample(&mut rng).as_scalar()
    }

    #[pyo3(signature = (n, seed=None))]
    fn sample_n<'py>(&self, py: Python<'py>, n: usize, seed: Option<u64>) -> Bound<'py, PyArray1<f64>> {
        let mut rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => StdRng::from_os_rng(),
        };
        let samples: Vec<f64> = (0..n).map(|_| self.inner.sample(&mut rng).as_scalar()).collect();
        samples.into_pyarray(py)
    }

    fn log_prob(&self, value: f64) -> PyResult<f64> {
        if value <= 0.0 {
            return Err(PyValueError::new_err("Value must be positive"));
        }
        let tensor = self.backend.scalar(value);
        Ok(self.inner.log_prob(&tensor).as_scalar())
    }

    fn log_prob_batch<'py>(
        &self,
        py: Python<'py>,
        values: &Bound<'py, PyArray1<f64>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let values_readonly = values.readonly();
        let values_slice = values_readonly.as_slice()?;

        // Validate all values are positive
        for &v in values_slice {
            if v <= 0.0 {
                return Err(PyValueError::new_err("All values must be positive"));
            }
        }

        let log_probs: Vec<f64> = values_slice
            .iter()
            .map(|&v| {
                let tensor = self.backend.scalar(v);
                self.inner.log_prob(&tensor).as_scalar()
            })
            .collect();
        Ok(log_probs.into_pyarray(py))
    }

    fn __repr__(&self) -> String {
        format!("Gamma(shape={:.1}, rate={:.1})", self.shape, self.rate)
    }
}

/// Bernoulli distribution
#[pyclass(name = "Bernoulli")]
pub struct PyBernoulli {
    pub inner: Bernoulli<NativeBackend<f64>>,
    backend: Arc<NativeBackend<f64>>,
    p: f64,
}

#[pymethods]
impl PyBernoulli {
    #[new]
    pub fn new(backend: &PyNativeBackend, p: f64) -> PyResult<Self> {
        if !(0.0..=1.0).contains(&p) {
            return Err(PyValueError::new_err("Probability must be in [0, 1]"));
        }
        Ok(Self {
            inner: bernoulli(&*backend.inner, p),
            backend: Arc::clone(&backend.inner),
            p,
        })
    }

    #[getter]
    const fn p(&self) -> f64 {
        self.p
    }

    #[pyo3(signature = (seed=None))]
    fn sample(&self, seed: Option<u64>) -> f64 {
        let mut rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => StdRng::from_os_rng(),
        };
        self.inner.sample(&mut rng).as_scalar()
    }

    #[pyo3(signature = (n, seed=None))]
    fn sample_n<'py>(&self, py: Python<'py>, n: usize, seed: Option<u64>) -> Bound<'py, PyArray1<f64>> {
        let mut rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => StdRng::from_os_rng(),
        };
        let samples: Vec<f64> = (0..n).map(|_| self.inner.sample(&mut rng).as_scalar()).collect();
        samples.into_pyarray(py)
    }

    fn log_prob(&self, value: f64) -> PyResult<f64> {
        // Return -inf for invalid values instead of error
        if value.abs() > f64::EPSILON && (value - 1.0).abs() > f64::EPSILON {
            return Ok(f64::NEG_INFINITY);
        }
        let tensor = self.backend.scalar(value);
        Ok(self.inner.log_prob(&tensor).as_scalar())
    }

    fn log_prob_batch<'py>(
        &self,
        py: Python<'py>,
        values: &Bound<'py, PyArray1<f64>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let values_readonly = values.readonly();
        let values_slice = values_readonly.as_slice()?;

        // Don't validate - just return -inf for invalid values

        let log_probs: Vec<f64> = values_slice
            .iter()
            .map(|&v| {
                if v.abs() > f64::EPSILON && (v - 1.0).abs() > f64::EPSILON {
                    f64::NEG_INFINITY
                } else {
                    let tensor = self.backend.scalar(v);
                    self.inner.log_prob(&tensor).as_scalar()
                }
            })
            .collect();
        Ok(log_probs.into_pyarray(py))
    }

    fn __repr__(&self) -> String {
        format!("Bernoulli(p={:.1})", self.p)
    }
}

/// Categorical distribution
#[pyclass(name = "Categorical")]
pub struct PyCategorical {
    pub inner: Categorical<NativeBackend<f64>>,
    backend: Arc<NativeBackend<f64>>,
    probs: Vec<f64>,
}

#[pymethods]
impl PyCategorical {
    #[new]
    pub fn new(backend: &PyNativeBackend, probs: Vec<f64>) -> PyResult<Self> {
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
            inner: categorical(&*backend.inner, &probs),
            backend: Arc::clone(&backend.inner),
            probs,
        })
    }

    #[getter]
    fn probs(&self, py: Python<'_>) -> PyResult<PyObject> {
        Ok(self.probs.clone().into_pyobject(py)?.into_any().into())
    }

    #[pyo3(signature = (seed=None))]
    fn sample(&self, seed: Option<u64>) -> f64 {
        let mut rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => StdRng::from_os_rng(),
        };
        self.inner.sample(&mut rng).as_scalar()
    }

    #[pyo3(signature = (n, seed=None))]
    fn sample_n<'py>(&self, py: Python<'py>, n: usize, seed: Option<u64>) -> Bound<'py, PyArray1<f64>> {
        let mut rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => StdRng::from_os_rng(),
        };
        let samples: Vec<f64> = (0..n).map(|_| self.inner.sample(&mut rng).as_scalar()).collect();
        samples.into_pyarray(py)
    }

    fn log_prob(&self, value: f64) -> PyResult<f64> {
        if value < 0.0 || value.fract().abs() > f64::EPSILON {
            return Err(PyValueError::new_err("Value must be a valid category index"));
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let index = value as usize;
        if index >= self.probs.len() {
            return Err(PyValueError::new_err("Value must be a valid category index"));
        }
        let tensor = self.backend.scalar(value);
        Ok(self.inner.log_prob(&tensor).as_scalar())
    }

    fn log_prob_batch<'py>(
        &self,
        py: Python<'py>,
        values: &Bound<'py, PyArray1<f64>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let values_readonly = values.readonly();
        let values_slice = values_readonly.as_slice()?;

        // Validate all values are valid indices
        for &v in values_slice {
            if v < 0.0 || v.fract().abs() > f64::EPSILON {
                return Err(PyValueError::new_err("All values must be valid category indices"));
            }
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let index = v as usize;
            if index >= self.probs.len() {
                return Err(PyValueError::new_err("All values must be valid category indices"));
            }
        }

        let log_probs: Vec<f64> = values_slice
            .iter()
            .map(|&v| {
                let tensor = self.backend.scalar(v);
                self.inner.log_prob(&tensor).as_scalar()
            })
            .collect();
        Ok(log_probs.into_pyarray(py))
    }

    fn __repr__(&self) -> String {
        format!("Categorical(probs={:?})", self.probs)
    }
}

/// Factory function for Normal distribution
#[pyfunction]
#[pyo3(name = "normal")]
pub fn py_normal(backend: &PyNativeBackend, mean: f64, std: f64) -> PyResult<PyNormalOld> {
    PyNormalOld::new(backend, mean, std)
}

/// Factory function for Beta distribution (old implementation)
#[pyfunction]
#[pyo3(name = "beta_old")]
pub fn py_beta(backend: &PyNativeBackend, alpha: f64, beta_val: f64) -> PyResult<PyBeta> {
    PyBeta::new(backend, alpha, beta_val)
}

/// Factory function for Uniform distribution
#[pyfunction]
#[pyo3(name = "uniform")]
pub fn py_uniform(backend: &PyNativeBackend, low: f64, high: f64) -> PyResult<PyUniform> {
    PyUniform::new(backend, low, high)
}

/// Factory function for Gamma distribution
#[pyfunction]
#[pyo3(name = "gamma")]
pub fn py_gamma(backend: &PyNativeBackend, shape: f64, rate: f64) -> PyResult<PyGamma> {
    PyGamma::new(backend, shape, rate)
}

/// Factory function for Bernoulli distribution
#[pyfunction]
#[pyo3(name = "bernoulli")]
pub fn py_bernoulli(backend: &PyNativeBackend, p: f64) -> PyResult<PyBernoulli> {
    PyBernoulli::new(backend, p)
}

/// Factory function for Categorical distribution
#[pyfunction]
#[pyo3(name = "categorical")]
pub fn py_categorical(backend: &PyNativeBackend, probs: Vec<f64>) -> PyResult<PyCategorical> {
    PyCategorical::new(backend, probs)
}

/// Forward sampling utility function
#[pyfunction]
#[pyo3(name = "forward_sample")]
#[pyo3(signature = (distribution, n, seed=None))]
pub fn forward_sample<'py>(
    py: Python<'py>,
    distribution: &Bound<'_, PyAny>,
    n: usize,
    seed: Option<u64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    // Dispatch to the appropriate sample_n method
    if let Ok(dist) = distribution.extract::<PyRef<PyNormalOld>>() {
        Ok(dist.sample_n(py, n, seed))
    } else if let Ok(dist) = distribution.extract::<PyRef<PyBeta>>() {
        Ok(dist.sample_n(py, n, seed))
    } else if let Ok(dist) = distribution.extract::<PyRef<PyUniform>>() {
        Ok(dist.sample_n(py, n, seed))
    } else if let Ok(dist) = distribution.extract::<PyRef<PyGamma>>() {
        Ok(dist.sample_n(py, n, seed))
    } else if let Ok(dist) = distribution.extract::<PyRef<PyBernoulli>>() {
        Ok(dist.sample_n(py, n, seed))
    } else if let Ok(dist) = distribution.extract::<PyRef<PyCategorical>>() {
        Ok(dist.sample_n(py, n, seed))
    } else {
        Err(PyTypeError::new_err("Unsupported distribution type"))
    }
}
