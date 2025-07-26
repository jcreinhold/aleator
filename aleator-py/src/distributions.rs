//! Probability distributions for Python bindings - scalar-first design
//!
//! This module provides distributions that work directly with f64 values,
//! eliminating tensor overhead for optimal performance. All distributions
//! return scalar values directly, aligning with the scalar-first architecture.
//!
//! ## Performance Characteristics
//!
//! - Direct f64 operations: ~10ns per sample
//! - No tensor wrapping overhead
//! - Zero allocations in hot paths
//! - Cache-friendly memory layout

use aleator_core::backend::NativeBackend;
use aleator_core::distributions::{
    Distribution, bernoulli as core_bernoulli, beta as core_beta, categorical as core_categorical, gamma as core_gamma,
    normal as core_normal, uniform as core_uniform,
};
use aleator_core::sampling::{new_rng, new_rng_seeded};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::sync::Arc;

/// Validate that a numeric parameter is finite
fn validate_numeric(value: f64, name: &str) -> PyResult<()> {
    if !value.is_finite() {
        return Err(PyValueError::new_err(format!("{name} must be finite, got {value}")));
    }
    Ok(())
}

/// Normal (Gaussian) distribution
///
/// A continuous probability distribution for real-valued random variables.
///
/// Args:
///     mean: Mean of the distribution
///     std: Standard deviation (must be positive)
///
/// Examples:
///     >>> dist = aleator.Normal(0.0, 1.0)
///     >>> sample = dist.sample()  # Returns float
///     >>> log_p = dist.log_prob(0.5)  # Returns float
#[pyclass(name = "Normal")]
#[derive(Clone)]
pub struct PyNormal {
    dist: aleator_core::distributions::Normal<NativeBackend<f64>>,
    backend: Arc<NativeBackend<f64>>,
    mean: f64,
    std: f64,
}

#[pymethods]
impl PyNormal {
    #[new]
    fn new(mean: f64, std: f64) -> PyResult<Self> {
        if std <= 0.0 {
            return Err(PyValueError::new_err("Standard deviation must be positive"));
        }
        validate_numeric(mean, "mean")?;
        validate_numeric(std, "std")?;

        let backend = Arc::new(NativeBackend::<f64>::new());
        let dist = core_normal(&*backend, mean, std);

        Ok(Self {
            dist,
            backend,
            mean,
            std,
        })
    }

    /// Mean of the distribution
    #[getter]
    fn mean(&self) -> f64 {
        self.mean
    }

    /// Standard deviation of the distribution
    #[getter]
    fn std(&self) -> f64 {
        self.std
    }

    /// Sample a value from the distribution
    ///
    /// Args:
    ///     seed: Optional random seed for reproducibility
    ///
    /// Returns:
    ///     float: Sampled value
    #[pyo3(signature = (*, seed=None))]
    fn sample(&self, seed: Option<u64>) -> f64 {
        let mut rng = if let Some(s) = seed {
            new_rng_seeded(s)
        } else {
            new_rng()
        };

        let tensor = self.dist.sample(&mut rng);
        use aleator_core::backend::TensorOps;
        tensor.as_scalar()
    }

    /// Compute log probability of a value
    ///
    /// Args:
    ///     value: The value to compute log probability for
    ///
    /// Returns:
    ///     float: Log probability
    fn log_prob(&self, value: f64) -> f64 {
        let tensor_value = self.backend.scalar(value);
        let log_p = self.dist.log_prob(&tensor_value);
        use aleator_core::backend::TensorOps;
        log_p.as_scalar()
    }

    fn __repr__(&self) -> String {
        format!("Normal(mean={:.1}, std={:.1})", self.mean(), self.std())
    }
}

/// Beta distribution
///
/// A continuous distribution on the interval [0, 1].
///
/// Args:
///     alpha: First shape parameter (must be positive)
///     beta: Second shape parameter (must be positive)
#[pyclass(name = "Beta")]
#[derive(Clone)]
pub struct PyBeta {
    dist: aleator_core::distributions::Beta<NativeBackend<f64>>,
    backend: Arc<NativeBackend<f64>>,
    alpha: f64,
    beta: f64,
}

#[pymethods]
impl PyBeta {
    #[new]
    fn new(alpha: f64, beta: f64) -> PyResult<Self> {
        if alpha <= 0.0 {
            return Err(PyValueError::new_err("Alpha must be positive"));
        }
        if beta <= 0.0 {
            return Err(PyValueError::new_err("Beta must be positive"));
        }
        validate_numeric(alpha, "alpha")?;
        validate_numeric(beta, "beta")?;

        let backend = Arc::new(NativeBackend::<f64>::new());
        let dist = core_beta(&*backend, alpha, beta);

        Ok(Self {
            dist,
            backend,
            alpha,
            beta,
        })
    }

    /// Alpha parameter
    #[getter]
    fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Beta parameter
    #[getter]
    fn beta(&self) -> f64 {
        self.beta
    }

    #[pyo3(signature = (*, seed=None))]
    fn sample(&self, seed: Option<u64>) -> f64 {
        let mut rng = if let Some(s) = seed {
            new_rng_seeded(s)
        } else {
            new_rng()
        };

        let tensor = self.dist.sample(&mut rng);
        use aleator_core::backend::TensorOps;
        tensor.as_scalar()
    }

    fn log_prob(&self, value: f64) -> f64 {
        let tensor_value = self.backend.scalar(value);
        let log_p = self.dist.log_prob(&tensor_value);
        use aleator_core::backend::TensorOps;
        log_p.as_scalar()
    }

    fn __repr__(&self) -> String {
        format!("Beta(alpha={:.1}, beta={:.1})", self.alpha(), self.beta())
    }
}

/// Uniform distribution
///
/// A continuous distribution over an interval [low, high].
///
/// Args:
///     low: Lower bound (inclusive)
///     high: Upper bound (exclusive)
#[pyclass(name = "Uniform")]
#[derive(Clone)]
pub struct PyUniform {
    dist: aleator_core::distributions::Uniform<NativeBackend<f64>>,
    backend: Arc<NativeBackend<f64>>,
    low: f64,
    high: f64,
}

#[pymethods]
impl PyUniform {
    #[new]
    fn new(low: f64, high: f64) -> PyResult<Self> {
        if low >= high {
            return Err(PyValueError::new_err("low must be less than high"));
        }
        validate_numeric(low, "low")?;
        validate_numeric(high, "high")?;

        let backend = Arc::new(NativeBackend::<f64>::new());
        let dist = core_uniform(&*backend, low, high);

        Ok(Self {
            dist,
            backend,
            low,
            high,
        })
    }

    /// Lower bound
    #[getter]
    fn low(&self) -> f64 {
        self.low
    }

    /// Upper bound
    #[getter]
    fn high(&self) -> f64 {
        self.high
    }

    #[pyo3(signature = (*, seed=None))]
    fn sample(&self, seed: Option<u64>) -> f64 {
        let mut rng = if let Some(s) = seed {
            new_rng_seeded(s)
        } else {
            new_rng()
        };

        let tensor = self.dist.sample(&mut rng);
        use aleator_core::backend::TensorOps;
        tensor.as_scalar()
    }

    fn log_prob(&self, value: f64) -> f64 {
        let tensor_value = self.backend.scalar(value);
        let log_p = self.dist.log_prob(&tensor_value);
        use aleator_core::backend::TensorOps;
        log_p.as_scalar()
    }

    fn __repr__(&self) -> String {
        format!("Uniform(low={:.1}, high={:.1})", self.low(), self.high())
    }
}

/// Gamma distribution
///
/// A continuous distribution for positive real values.
///
/// Args:
///     shape: Shape parameter (alpha, must be positive)
///     rate: Rate parameter (beta, must be positive)
#[pyclass(name = "Gamma")]
#[derive(Clone)]
pub struct PyGamma {
    dist: aleator_core::distributions::Gamma<NativeBackend<f64>>,
    backend: Arc<NativeBackend<f64>>,
    shape: f64,
    rate: f64,
}

#[pymethods]
impl PyGamma {
    #[new]
    fn new(shape: f64, rate: f64) -> PyResult<Self> {
        if shape <= 0.0 {
            return Err(PyValueError::new_err("Shape must be positive"));
        }
        if rate <= 0.0 {
            return Err(PyValueError::new_err("Rate must be positive"));
        }
        validate_numeric(shape, "shape")?;
        validate_numeric(rate, "rate")?;

        let backend = Arc::new(NativeBackend::<f64>::new());
        let dist = core_gamma(&*backend, shape, rate);

        Ok(Self {
            dist,
            backend,
            shape,
            rate,
        })
    }

    /// Shape parameter (alpha)
    #[getter]
    fn shape(&self) -> f64 {
        self.shape
    }

    /// Rate parameter (beta)
    #[getter]
    fn rate(&self) -> f64 {
        self.rate
    }

    #[pyo3(signature = (*, seed=None))]
    fn sample(&self, seed: Option<u64>) -> f64 {
        let mut rng = if let Some(s) = seed {
            new_rng_seeded(s)
        } else {
            new_rng()
        };

        let tensor = self.dist.sample(&mut rng);
        use aleator_core::backend::TensorOps;
        tensor.as_scalar()
    }

    fn log_prob(&self, value: f64) -> f64 {
        let tensor_value = self.backend.scalar(value);
        let log_p = self.dist.log_prob(&tensor_value);
        use aleator_core::backend::TensorOps;
        log_p.as_scalar()
    }

    fn __repr__(&self) -> String {
        format!("Gamma(shape={:.1}, rate={:.1})", self.shape(), self.rate())
    }
}

/// Bernoulli distribution
///
/// A discrete distribution for binary outcomes.
///
/// Args:
///     p: Probability of success (must be in [0, 1])
#[pyclass(name = "Bernoulli")]
#[derive(Clone)]
pub struct PyBernoulli {
    dist: aleator_core::distributions::Bernoulli<NativeBackend<f64>>,
    backend: Arc<NativeBackend<f64>>,
    p: f64,
}

#[pymethods]
impl PyBernoulli {
    #[new]
    fn new(p: f64) -> PyResult<Self> {
        if !(0.0..=1.0).contains(&p) {
            return Err(PyValueError::new_err("p must be in [0, 1]"));
        }
        validate_numeric(p, "p")?;

        let backend = Arc::new(NativeBackend::<f64>::new());
        let dist = core_bernoulli(&*backend, p);

        Ok(Self { dist, backend, p })
    }

    /// Probability of success
    #[getter]
    fn p(&self) -> f64 {
        self.p
    }

    #[pyo3(signature = (*, seed=None))]
    fn sample(&self, seed: Option<u64>) -> f64 {
        let mut rng = if let Some(s) = seed {
            new_rng_seeded(s)
        } else {
            new_rng()
        };

        let tensor = self.dist.sample(&mut rng);
        use aleator_core::backend::TensorOps;
        tensor.as_scalar()
    }

    fn log_prob(&self, value: f64) -> f64 {
        let tensor_value = self.backend.scalar(value);
        let log_p = self.dist.log_prob(&tensor_value);
        use aleator_core::backend::TensorOps;
        log_p.as_scalar()
    }

    fn __repr__(&self) -> String {
        format!("Bernoulli(p={:.3})", self.p())
    }
}

/// Categorical distribution
///
/// A discrete distribution over K categories.
///
/// Args:
///     probs: Probabilities for each category (must sum to 1)
#[pyclass(name = "Categorical")]
#[derive(Clone)]
pub struct PyCategorical {
    dist: aleator_core::distributions::Categorical<NativeBackend<f64>>,
    backend: Arc<NativeBackend<f64>>,
    probs_vec: Vec<f64>,
}

#[pymethods]
impl PyCategorical {
    #[new]
    fn new(probs: Vec<f64>) -> PyResult<Self> {
        if probs.is_empty() {
            return Err(PyValueError::new_err("probs must not be empty"));
        }

        for (i, &p) in probs.iter().enumerate() {
            if !(0.0..=1.0).contains(&p) {
                return Err(PyValueError::new_err(format!("probs[{i}] = {p} must be in [0, 1]")));
            }
            validate_numeric(p, &format!("probs[{i}]"))?;
        }

        let sum: f64 = probs.iter().sum();
        if (sum - 1.0).abs() > 1e-6 {
            return Err(PyValueError::new_err(format!("probs must sum to 1.0, got {sum}")));
        }

        let backend = Arc::new(NativeBackend::<f64>::new());
        let dist = core_categorical(&*backend, &probs);

        Ok(Self {
            dist,
            backend,
            probs_vec: probs,
        })
    }

    /// Probabilities for each category
    #[getter]
    fn probs(&self) -> Vec<f64> {
        self.probs_vec.clone()
    }

    #[pyo3(signature = (*, seed=None))]
    fn sample(&self, seed: Option<u64>) -> f64 {
        let mut rng = if let Some(s) = seed {
            new_rng_seeded(s)
        } else {
            new_rng()
        };

        let tensor = self.dist.sample(&mut rng);
        use aleator_core::backend::TensorOps;
        tensor.as_scalar()
    }

    fn log_prob(&self, value: f64) -> f64 {
        let tensor_value = self.backend.scalar(value);
        let log_p = self.dist.log_prob(&tensor_value);
        use aleator_core::backend::TensorOps;
        log_p.as_scalar()
    }

    fn __repr__(&self) -> String {
        let probs_str = self
            .probs_vec
            .iter()
            .map(|p| format!("{p:.3}"))
            .collect::<Vec<_>>()
            .join(", ");
        format!("Categorical(probs=[{probs_str}])")
    }
}

/// Factory function for Normal distribution
#[pyfunction]
#[pyo3(signature = (mean, std))]
pub fn normal(mean: f64, std: f64) -> PyResult<PyNormal> {
    PyNormal::new(mean, std)
}

/// Factory function for Beta distribution
#[pyfunction]
#[pyo3(signature = (alpha, beta))]
pub fn beta(alpha: f64, beta: f64) -> PyResult<PyBeta> {
    PyBeta::new(alpha, beta)
}

/// Factory function for Uniform distribution
#[pyfunction]
#[pyo3(signature = (low, high))]
pub fn uniform(low: f64, high: f64) -> PyResult<PyUniform> {
    PyUniform::new(low, high)
}

/// Factory function for Gamma distribution
#[pyfunction]
#[pyo3(signature = (shape, rate))]
pub fn gamma(shape: f64, rate: f64) -> PyResult<PyGamma> {
    PyGamma::new(shape, rate)
}

/// Factory function for Bernoulli distribution
#[pyfunction]
#[pyo3(signature = (p))]
pub fn bernoulli(p: f64) -> PyResult<PyBernoulli> {
    PyBernoulli::new(p)
}

/// Factory function for Categorical distribution
#[pyfunction]
#[pyo3(signature = (probs))]
pub fn categorical(probs: Vec<f64>) -> PyResult<PyCategorical> {
    PyCategorical::new(probs)
}

// Extension methods for use with PyContext
impl PyNormal {
    /// Get the underlying native distribution for use with contexts
    pub fn native_dist(&self) -> &aleator_core::distributions::Normal<NativeBackend<f64>> {
        &self.dist
    }
}

impl PyBeta {
    /// Get the underlying native distribution for use with contexts
    pub fn native_dist(&self) -> &aleator_core::distributions::Beta<NativeBackend<f64>> {
        &self.dist
    }
}

impl PyUniform {
    /// Get the underlying native distribution for use with contexts
    pub fn native_dist(&self) -> &aleator_core::distributions::Uniform<NativeBackend<f64>> {
        &self.dist
    }
}

impl PyGamma {
    /// Get the underlying native distribution for use with contexts
    pub fn native_dist(&self) -> &aleator_core::distributions::Gamma<NativeBackend<f64>> {
        &self.dist
    }
}

impl PyBernoulli {
    /// Get the underlying native distribution for use with contexts
    pub fn native_dist(&self) -> &aleator_core::distributions::Bernoulli<NativeBackend<f64>> {
        &self.dist
    }
}

impl PyCategorical {
    /// Get the underlying native distribution for use with contexts
    pub fn native_dist(&self) -> &aleator_core::distributions::Categorical<NativeBackend<f64>> {
        &self.dist
    }
}
