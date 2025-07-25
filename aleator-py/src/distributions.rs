//! Probability distributions with automatic backend selection
//!
//! This module provides the main distribution API for Aleator's Python bindings.
//! Distributions automatically work with both `NativeBackend` (CPU) and `BurnBackend`
//! (autodiff), selecting the appropriate implementation based on context.
//!
//! ## Features
//!
//! - **Automatic Backend Selection**: Distributions choose the right backend automatically
//! - **Type Preservation**: Operations preserve tensor types (float vs `AutodiffScalar`)
//! - **Zero Overhead**: No runtime dispatch for common cases
//! - **Clean API**: Simple, Pythonic interface that "just works"
//!
//! ## Architecture Decisions
//!
//! ### Why Lazy Initialization?
//!
//! Distributions use lazy initialization of their implementation (`impl_` field) to enable:
//! 1. **Context-based backend selection**: Users can create distributions before setting
//!    a backend context, and the backend is chosen at first use.
//! 2. **Performance**: Avoid initialization overhead if distribution is never used.
//! 3. **Flexibility**: Backend context can change between distribution creation and use.
//!
//! ### Why Not Trait Objects?
//!
//! We use a concrete enum (`DistributionImpl`) rather than trait objects because:
//! 1. **Distribution trait is not object-safe**: It has generic methods like `sample<R: Rng>`.
//! 2. **Performance**: Avoid dynamic dispatch overhead for hot paths like sampling.
//! 3. **Type safety**: Compiler can verify all distribution operations at compile time.
//!
//! ### Backend Selection Priority
//!
//! The backend selection follows a clear priority order:
//! 1. **Explicit backend**: If user provides backend parameter, always use it.
//! 2. **Context backend**: If within a `backend_context`, use that backend.
//! 3. **Default (native)**: For zero-config usage, default to CPU backend.
//!
//! This design supports multiple usage patterns from simple to advanced.
//!
//! ### Type Preservation Philosophy
//!
//! - **Sampling**: Always returns the appropriate Python type (float vs `AutodiffScalar`).
//! - **Log probability**: Returns type based on backend to enable gradient computation.
//! - **Parameters**: Stored as f64 for efficiency, converted on demand.

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyFloat;
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::sync::{Arc, RwLock};

use aleator_core::backend::NativeBackend;
use aleator_core::distributions::{
    Distribution, bernoulli as core_bernoulli, beta as core_beta, categorical as core_categorical, gamma as core_gamma,
    normal as core_normal, uniform as core_uniform,
};

use {
    crate::burn_backend::PyAutodiffScalar,
    crate::burn_backend_wrapper::PyBurnBackend,
    aleator_core::backend::burn::BurnBackend,
    burn::backend::{Autodiff, NdArray},
};

use crate::backend::PyNativeBackend;
use crate::tensor_conversion::{to_burn_tensor, to_native_scalar, validate_numeric};

// Thread-local storage for the current backend context
thread_local! {
    static CURRENT_BACKEND: RwLock<Option<BackendSelection>> = const { RwLock::new(None) };
}

/// Backend selection for distributions
#[derive(Clone)]
enum BackendSelection {
    Native(Arc<NativeBackend<f64>>),
    Burn(Arc<BurnBackend<Autodiff<NdArray<f64>>>>),
}

/// Internal distribution representation that handles both backends
///
/// We use concrete types instead of trait objects because Distribution
/// is not object-safe due to generic methods.
#[allow(clippy::enum_variant_names)]
enum DistributionImpl {
    NativeNormal(aleator_core::distributions::Normal<NativeBackend<f64>>),
    BurnNormal(aleator_core::distributions::Normal<BurnBackend<Autodiff<NdArray<f64>>>>),
    NativeBeta(aleator_core::distributions::Beta<NativeBackend<f64>>),
    BurnBeta(aleator_core::distributions::Beta<BurnBackend<Autodiff<NdArray<f64>>>>),
    NativeUniform(aleator_core::distributions::Uniform<NativeBackend<f64>>),
    BurnUniform(aleator_core::distributions::Uniform<BurnBackend<Autodiff<NdArray<f64>>>>),
    NativeGamma(aleator_core::distributions::Gamma<NativeBackend<f64>>),
    BurnGamma(aleator_core::distributions::Gamma<BurnBackend<Autodiff<NdArray<f64>>>>),
    NativeBernoulli(aleator_core::distributions::Bernoulli<NativeBackend<f64>>),
    BurnBernoulli(aleator_core::distributions::Bernoulli<BurnBackend<Autodiff<NdArray<f64>>>>),
    NativeCategorical(aleator_core::distributions::Categorical<NativeBackend<f64>>),
    BurnCategorical(aleator_core::distributions::Categorical<BurnBackend<Autodiff<NdArray<f64>>>>),
}

/// Normal (Gaussian) distribution with automatic backend selection
///
/// This distribution works seamlessly with both native (CPU) and burn (autodiff)
/// backends. The backend is automatically selected based on the current context
/// or can be explicitly specified.
///
/// Examples:
/// ```python
/// # Simple usage - uses default backend
/// dist = aleator.Normal(0.0, 1.0)
/// sample = dist.sample()
///
/// # Explicit backend
/// backend = aleator.BurnBackend()
/// dist = aleator.Normal(0.0, 1.0, backend=backend)
/// sample = dist.sample()  # Returns AutodiffScalar
///
/// # Context-based backend selection
/// with aleator.backend_context("burn"):
///     dist = aleator.Normal(0.0, 1.0)  # Uses burn backend
/// ```
#[pyclass(name = "Normal")]
pub struct PyNormal {
    /// Parameters stored for repr and property access
    mean: f64,
    std: f64,
    /// Lazy-initialized distribution implementation
    impl_: Arc<RwLock<Option<DistributionImpl>>>,
    /// Explicitly set backend (if any)
    explicit_backend: Option<BackendSelection>,
}

#[pymethods]
impl PyNormal {
    #[new]
    #[pyo3(signature = (mean, std, *, backend=None))]
    pub fn new(mean: f64, std: f64, backend: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        if std <= 0.0 {
            return Err(PyValueError::new_err("Standard deviation must be positive"));
        }

        // Validate numeric parameters
        validate_numeric(mean, "mean")?;
        validate_numeric(std, "std")?;

        let explicit_backend = if let Some(backend_obj) = backend {
            Some(parse_backend(backend_obj)?)
        } else {
            None
        };

        Ok(Self {
            mean,
            std,
            impl_: Arc::new(RwLock::new(None)),
            explicit_backend,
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
    /// Returns:
    ///     float: For native backend
    ///     AutodiffScalar: For burn backend
    #[pyo3(signature = (*, seed=None))]
    fn sample(&self, py: Python, seed: Option<u64>) -> PyResult<PyObject> {
        let dist_impl = self.get_or_create_impl()?;

        let mut rng = if let Some(s) = seed {
            StdRng::seed_from_u64(s)
        } else {
            // Generate a random seed
            let seed_bytes: [u8; 32] = rand::rng().random();
            StdRng::from_seed(seed_bytes)
        };

        match dist_impl.as_ref().unwrap() {
            DistributionImpl::NativeNormal(dist) => {
                let value = dist.sample(&mut rng);
                use aleator_core::backend::TensorOps;
                let float_value = value.as_scalar();
                Ok(PyFloat::new(py, float_value).into())
            }
            DistributionImpl::BurnNormal(dist) => {
                let tensor = dist.sample(&mut rng);
                let scalar = PyAutodiffScalar::new_from_tensor(tensor);
                Py::new(py, scalar).map(Into::into)
            }
            _ => unreachable!("Normal distribution should only contain Normal variants"),
        }
    }

    /// Compute log probability of a value
    ///
    /// Args:
    ///     value: The value to compute log probability for
    ///            Can be float or AutodiffScalar
    ///
    /// Returns:
    ///     float: For native backend
    ///     AutodiffScalar: For burn backend
    fn log_prob(&self, py: Python, value: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        let dist_impl = self.get_or_create_impl()?;

        match dist_impl.as_ref().unwrap() {
            DistributionImpl::NativeNormal(dist) => {
                let v = to_native_scalar(value)?;
                let backend = NativeBackend::new();
                let tensor_value = backend.scalar(v);
                let log_p = dist.log_prob(&tensor_value);
                use aleator_core::backend::TensorOps;
                let float_log_p = log_p.as_scalar();
                Ok(PyFloat::new(py, float_log_p).into())
            }
            DistributionImpl::BurnNormal(dist) => {
                let tensor = to_burn_tensor(value, false)?;
                let log_p = dist.log_prob(&tensor);
                let scalar = PyAutodiffScalar::new_from_tensor(log_p);
                Py::new(py, scalar).map(Into::into)
            }
            _ => unreachable!("Normal distribution should only contain Normal variants"),
        }
    }

    /// Get the backend type being used
    ///
    /// Returns:
    ///     str: "native" or "burn"
    #[getter]
    fn backend_type(&self) -> PyResult<&'static str> {
        let dist_impl = self.get_or_create_impl()?;
        match dist_impl.as_ref().unwrap() {
            DistributionImpl::NativeNormal(_) => Ok("native"),
            DistributionImpl::BurnNormal(_) => Ok("burn"),
            _ => unreachable!("Normal distribution should only contain Normal variants"),
        }
    }

    fn __repr__(&self) -> PyResult<String> {
        let backend = if self.impl_.read().unwrap().is_some() {
            self.backend_type()?
        } else {
            "auto"
        };
        Ok(format!(
            "Normal(mean={:.1}, std={:.1}, backend={})",
            self.mean, self.std, backend
        ))
    }
}

impl PyNormal {
    /// Get or lazily create the distribution implementation
    fn get_or_create_impl(&self) -> PyResult<std::sync::RwLockReadGuard<'_, Option<DistributionImpl>>> {
        // Fast path: already initialized
        {
            let guard = self.impl_.read().unwrap();
            if guard.is_some() {
                return Ok(guard);
            }
        }

        // Slow path: need to initialize
        {
            let mut guard = self.impl_.write().unwrap();
            if guard.is_none() {
                *guard = Some(self.create_impl()?);
            }
        }

        Ok(self.impl_.read().unwrap())
    }

    /// Execute a function with the native distribution.
    ///
    /// This method provides safe access to the underlying distribution
    /// for use with contexts that expect a concrete distribution type.
    ///
    /// # Errors
    ///
    /// Returns an error if the distribution is not using the native backend.
    pub fn with_native_distribution<F, R>(&self, f: F) -> PyResult<R>
    where
        F: FnOnce(&aleator_core::distributions::Normal<NativeBackend<f64>>) -> R,
    {
        let impl_ = self.get_or_create_impl()?;
        match impl_.as_ref().unwrap() {
            DistributionImpl::NativeNormal(dist) => Ok(f(dist)),
            DistributionImpl::BurnNormal(_) => Err(PyTypeError::new_err(
                "Distribution is using burn backend, but native backend is required",
            )),
            _ => unreachable!("Normal distribution should only contain Normal variants"),
        }
    }

    /// Access the underlying burn distribution for low-level operations.
    ///
    /// This method provides access to the concrete burn distribution type
    /// for use with contexts that expect a concrete distribution type.
    ///
    /// # Errors
    ///
    /// Returns an error if the distribution is not using the burn backend.
    pub fn with_burn_distribution<F, R>(&self, f: F) -> PyResult<R>
    where
        F: FnOnce(&aleator_core::distributions::Normal<BurnBackend<Autodiff<NdArray<f64>>>>) -> R,
    {
        let impl_ = self.get_or_create_impl()?;
        match impl_.as_ref().unwrap() {
            DistributionImpl::BurnNormal(dist) => Ok(f(dist)),
            DistributionImpl::NativeNormal(_) => Err(PyTypeError::new_err(
                "Distribution is using native backend, but burn backend is required",
            )),
            _ => unreachable!("Normal distribution should only contain Normal variants"),
        }
    }

    /// Create the distribution implementation based on backend selection
    fn create_impl(&self) -> PyResult<DistributionImpl> {
        // Priority: explicit backend > context backend > default (native)
        let backend = if let Some(ref backend) = self.explicit_backend {
            backend.clone()
        } else if let Some(backend) = get_context_backend() {
            backend
        } else {
            BackendSelection::Native(Arc::new(NativeBackend::new()))
        };

        match backend {
            BackendSelection::Native(backend) => {
                let dist = core_normal(backend.as_ref(), self.mean, self.std);
                Ok(DistributionImpl::NativeNormal(dist))
            }

            BackendSelection::Burn(backend) => {
                // Pass f64 values directly - they implement IntoScalar
                let dist = core_normal(backend.as_ref(), self.mean, self.std);
                Ok(DistributionImpl::BurnNormal(dist))
            }
        }
    }
}

/// Parse a Python object as a backend
fn parse_backend(backend: &Bound<'_, PyAny>) -> PyResult<BackendSelection> {
    // Check for NativeBackend
    if let Ok(native) = backend.extract::<PyRef<PyNativeBackend>>() {
        return Ok(BackendSelection::Native(Arc::clone(&native.inner)));
    }

    // Check for BurnBackend

    if let Ok(burn) = backend.extract::<PyRef<PyBurnBackend>>() {
        return Ok(BackendSelection::Burn(Arc::clone(burn.inner_backend())));
    }

    Err(PyTypeError::new_err(
        "Invalid backend type. Expected NativeBackend or BurnBackend",
    ))
}

/// Get the current backend from thread-local context
fn get_context_backend() -> Option<BackendSelection> {
    CURRENT_BACKEND.with(|backend| backend.read().unwrap().clone())
}

/// Context manager for backend selection
#[pyclass]
pub struct BackendContext {
    previous: Option<BackendSelection>,
    new_backend: BackendSelection,
}

#[pymethods]
impl BackendContext {
    fn __enter__(&mut self) -> PyResult<()> {
        self.previous = CURRENT_BACKEND.with(|backend| backend.read().unwrap().clone());
        CURRENT_BACKEND.with(|backend| {
            *backend.write().unwrap() = Some(self.new_backend.clone());
        });
        Ok(())
    }

    fn __exit__(
        &mut self,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_value: Option<&Bound<'_, PyAny>>,
        _traceback: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        CURRENT_BACKEND.with(|backend| {
            *backend.write().unwrap() = self.previous.take();
        });
        Ok(false)
    }
}

/// Create a backend context for automatic backend selection
///
/// Args:
///     backend: Either a backend object or string ("native" or "burn")
///
/// Example:
///     >>> with aleator.backend_context("burn"):
///     ...     dist = aleator.Normal(0, 1)  # Uses burn backend
#[pyfunction]
pub fn backend_context(backend: &Bound<'_, PyAny>) -> PyResult<BackendContext> {
    let backend_selection = if let Ok(s) = backend.extract::<String>() {
        match s.as_str() {
            "native" => BackendSelection::Native(Arc::new(NativeBackend::new())),

            "burn" => BackendSelection::Burn(Arc::new(BurnBackend::new())),
            _ => {
                return Err(PyValueError::new_err(
                    "Invalid backend string. Expected 'native' or 'burn'",
                ));
            }
        }
    } else {
        parse_backend(backend)?
    };

    Ok(BackendContext {
        previous: None,
        new_backend: backend_selection,
    })
}

/// Create a Normal distribution
///
/// Factory function for Normal distribution.
///
/// Args:
///     backend: Backend to use (NativeBackend or BurnBackend)
///     mean: Mean of the distribution
///     std: Standard deviation (must be positive)
///
/// Returns:
///     Normal distribution instance
#[pyfunction]
pub fn normal(backend: &Bound<'_, PyAny>, mean: f64, std: f64) -> PyResult<PyNormal> {
    PyNormal::new(mean, std, Some(backend))
}

/// Beta distribution with automatic backend selection
///
/// This distribution works seamlessly with both native (CPU) and burn (autodiff)
/// backends. The backend is automatically selected based on the current context
/// or can be explicitly specified.
///
/// Examples:
/// ```python
/// # Simple usage - uses default backend
/// dist = aleator.Beta(2.0, 5.0)
/// sample = dist.sample()
///
/// # Explicit backend
/// backend = aleator.BurnBackend()
/// dist = aleator.Beta(2.0, 5.0, backend=backend)
/// sample = dist.sample()  # Returns AutodiffScalar
///
/// # Context-based backend selection
/// with aleator.backend_context("burn"):
///     dist = aleator.Beta(2.0, 5.0)  # Uses burn backend
/// ```
#[pyclass(name = "Beta")]
pub struct PyBeta {
    /// Parameters stored for repr and property access
    alpha: f64,
    beta: f64,
    /// Lazy-initialized distribution implementation
    impl_: Arc<RwLock<Option<DistributionImpl>>>,
    /// Explicitly set backend (if any)
    explicit_backend: Option<BackendSelection>,
}

#[pymethods]
impl PyBeta {
    #[new]
    #[pyo3(signature = (alpha, beta, *, backend=None))]
    pub fn new(alpha: f64, beta: f64, backend: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        if alpha <= 0.0 || beta <= 0.0 {
            return Err(PyValueError::new_err("Alpha and beta must be positive"));
        }

        // Validate numeric parameters
        validate_numeric(alpha, "alpha")?;
        validate_numeric(beta, "beta")?;

        let explicit_backend = if let Some(backend_obj) = backend {
            Some(parse_backend(backend_obj)?)
        } else {
            None
        };

        Ok(Self {
            alpha,
            beta,
            impl_: Arc::new(RwLock::new(None)),
            explicit_backend,
        })
    }

    /// Alpha parameter of the distribution
    #[getter]
    fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Beta parameter of the distribution
    #[getter]
    fn beta(&self) -> f64 {
        self.beta
    }

    /// Sample a value from the distribution
    ///
    /// Returns:
    ///     float: For native backend
    ///     AutodiffScalar: For burn backend
    #[pyo3(signature = (*, seed=None))]
    fn sample(&self, py: Python, seed: Option<u64>) -> PyResult<PyObject> {
        let dist_impl = self.get_or_create_impl()?;

        let mut rng = if let Some(s) = seed {
            StdRng::seed_from_u64(s)
        } else {
            // Generate a random seed
            let seed_bytes: [u8; 32] = rand::rng().random();
            StdRng::from_seed(seed_bytes)
        };

        match dist_impl.as_ref().unwrap() {
            DistributionImpl::NativeBeta(dist) => {
                let value = dist.sample(&mut rng);
                use aleator_core::backend::TensorOps;
                let float_value = value.as_scalar();
                Ok(PyFloat::new(py, float_value).into())
            }

            DistributionImpl::BurnBeta(dist) => {
                let tensor = dist.sample(&mut rng);
                let scalar = PyAutodiffScalar::new_from_tensor(tensor);
                Py::new(py, scalar).map(Into::into)
            }
            _ => unreachable!("Beta distribution should only contain Beta variants"),
        }
    }

    /// Compute log probability of a value
    ///
    /// Args:
    ///     value: The value to compute log probability for
    ///            Can be float or AutodiffScalar
    ///
    /// Returns:
    ///     float: For native backend
    ///     AutodiffScalar: For burn backend
    fn log_prob(&self, py: Python, value: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        let dist_impl = self.get_or_create_impl()?;

        // Check if value is in valid range [0, 1]
        let float_val = to_native_scalar(value)?;
        if !(0.0..=1.0).contains(&float_val) {
            return Ok(PyFloat::new(py, f64::NEG_INFINITY).into());
        }

        match dist_impl.as_ref().unwrap() {
            DistributionImpl::NativeBeta(dist) => {
                let backend = NativeBackend::new();
                let tensor_value = backend.scalar(float_val);
                let log_p = dist.log_prob(&tensor_value);
                use aleator_core::backend::TensorOps;
                let float_log_p = log_p.as_scalar();
                Ok(PyFloat::new(py, float_log_p).into())
            }

            DistributionImpl::BurnBeta(dist) => {
                let tensor = to_burn_tensor(value, false)?;
                let log_p = dist.log_prob(&tensor);
                let scalar = PyAutodiffScalar::new_from_tensor(log_p);
                Py::new(py, scalar).map(Into::into)
            }
            _ => unreachable!("Beta distribution should only contain Beta variants"),
        }
    }

    /// Get the backend type being used
    ///
    /// Returns:
    ///     str: "native" or "burn"
    #[getter]
    fn backend_type(&self) -> PyResult<&'static str> {
        let dist_impl = self.get_or_create_impl()?;
        match dist_impl.as_ref().unwrap() {
            DistributionImpl::NativeBeta(_) => Ok("native"),

            DistributionImpl::BurnBeta(_) => Ok("burn"),
            _ => unreachable!("Beta distribution should only contain Beta variants"),
        }
    }

    fn __repr__(&self) -> PyResult<String> {
        let backend = if self.impl_.read().unwrap().is_some() {
            self.backend_type()?
        } else {
            "auto"
        };
        Ok(format!(
            "Beta(alpha={:.1}, beta={:.1}, backend={})",
            self.alpha, self.beta, backend
        ))
    }
}

impl PyBeta {
    /// Get or lazily create the distribution implementation
    fn get_or_create_impl(&self) -> PyResult<std::sync::RwLockReadGuard<'_, Option<DistributionImpl>>> {
        // Fast path: already initialized
        {
            let guard = self.impl_.read().unwrap();
            if guard.is_some() {
                return Ok(guard);
            }
        }

        // Slow path: need to initialize
        {
            let mut guard = self.impl_.write().unwrap();
            if guard.is_none() {
                *guard = Some(self.create_impl()?);
            }
        }

        Ok(self.impl_.read().unwrap())
    }

    /// Execute a function with the native distribution.
    ///
    /// This method provides safe access to the underlying distribution
    /// for use with contexts that expect a concrete distribution type.
    ///
    /// # Errors
    ///
    /// Returns an error if the distribution is not using the native backend.
    pub fn with_native_distribution<F, R>(&self, f: F) -> PyResult<R>
    where
        F: FnOnce(&aleator_core::distributions::Beta<NativeBackend<f64>>) -> R,
    {
        let impl_ = self.get_or_create_impl()?;
        match impl_.as_ref().unwrap() {
            DistributionImpl::NativeBeta(dist) => Ok(f(dist)),

            DistributionImpl::BurnBeta(_) => Err(PyTypeError::new_err(
                "Distribution is using burn backend, but native backend is required",
            )),
            _ => unreachable!("Beta distribution should only contain Beta variants"),
        }
    }

    /// Access the underlying burn distribution for low-level operations.
    ///
    /// This method provides access to the concrete burn distribution type
    /// for use with contexts that expect a concrete distribution type.
    ///
    /// # Errors
    ///
    /// Returns an error if the distribution is not using the burn backend.
    pub fn with_burn_distribution<F, R>(&self, f: F) -> PyResult<R>
    where
        F: FnOnce(&aleator_core::distributions::Beta<BurnBackend<Autodiff<NdArray<f64>>>>) -> R,
    {
        let impl_ = self.get_or_create_impl()?;
        match impl_.as_ref().unwrap() {
            DistributionImpl::BurnBeta(dist) => Ok(f(dist)),
            DistributionImpl::NativeBeta(_) => Err(PyTypeError::new_err(
                "Distribution is using native backend, but burn backend is required",
            )),
            _ => unreachable!("Beta distribution should only contain Beta variants"),
        }
    }

    /// Create the distribution implementation based on backend selection
    fn create_impl(&self) -> PyResult<DistributionImpl> {
        // Priority: explicit backend > context backend > default (native)
        let backend = if let Some(ref backend) = self.explicit_backend {
            backend.clone()
        } else if let Some(backend) = get_context_backend() {
            backend
        } else {
            BackendSelection::Native(Arc::new(NativeBackend::new()))
        };

        match backend {
            BackendSelection::Native(backend) => {
                let dist = core_beta(backend.as_ref(), self.alpha, self.beta);
                Ok(DistributionImpl::NativeBeta(dist))
            }

            BackendSelection::Burn(backend) => {
                // Pass f64 values directly - they implement IntoScalar
                let dist = core_beta(backend.as_ref(), self.alpha, self.beta);
                Ok(DistributionImpl::BurnBeta(dist))
            }
        }
    }
}

/// Create a Beta distribution
///
/// Factory function for Beta distribution.
///
/// Args:
///     backend: Backend to use (NativeBackend or BurnBackend)
///     alpha: Alpha parameter (must be positive)
///     beta: Beta parameter (must be positive)
///
/// Returns:
///     Beta distribution instance
#[pyfunction]
pub fn beta(backend: &Bound<'_, PyAny>, alpha: f64, beta: f64) -> PyResult<PyBeta> {
    PyBeta::new(alpha, beta, Some(backend))
}

/// Uniform distribution with automatic backend selection
///
/// This distribution works seamlessly with both native (CPU) and burn (autodiff)
/// backends. The backend is automatically selected based on the current context
/// or can be explicitly specified.
///
/// Examples:
/// ```python
/// # Simple usage - uses default backend
/// dist = aleator.Uniform(0.0, 1.0)
/// sample = dist.sample()
///
/// # Explicit backend
/// backend = aleator.BurnBackend()
/// dist = aleator.Uniform(0.0, 1.0, backend=backend)
/// sample = dist.sample()  # Returns AutodiffScalar
///
/// # Context-based backend selection
/// with aleator.backend_context("burn"):
///     dist = aleator.Uniform(0.0, 1.0)  # Uses burn backend
/// ```
#[pyclass(name = "Uniform")]
pub struct PyUniform {
    /// Parameters stored for repr and property access
    low: f64,
    high: f64,
    /// Lazy-initialized distribution implementation
    impl_: Arc<RwLock<Option<DistributionImpl>>>,
    /// Explicitly set backend (if any)
    explicit_backend: Option<BackendSelection>,
}

#[pymethods]
impl PyUniform {
    #[new]
    #[pyo3(signature = (low, high, *, backend=None))]
    pub fn new(low: f64, high: f64, backend: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        if low >= high {
            return Err(PyValueError::new_err("Low must be less than high"));
        }

        // Validate numeric parameters
        validate_numeric(low, "low")?;
        validate_numeric(high, "high")?;

        let explicit_backend = if let Some(backend_obj) = backend {
            Some(parse_backend(backend_obj)?)
        } else {
            None
        };

        Ok(Self {
            low,
            high,
            impl_: Arc::new(RwLock::new(None)),
            explicit_backend,
        })
    }

    /// Lower bound of the distribution
    #[getter]
    fn low(&self) -> f64 {
        self.low
    }

    /// Upper bound of the distribution
    #[getter]
    fn high(&self) -> f64 {
        self.high
    }

    /// Sample a value from the distribution
    ///
    /// Returns:
    ///     float: For native backend
    ///     AutodiffScalar: For burn backend
    #[pyo3(signature = (*, seed=None))]
    fn sample(&self, py: Python, seed: Option<u64>) -> PyResult<PyObject> {
        let dist_impl = self.get_or_create_impl()?;

        let mut rng = if let Some(s) = seed {
            StdRng::seed_from_u64(s)
        } else {
            // Generate a random seed
            let seed_bytes: [u8; 32] = rand::rng().random();
            StdRng::from_seed(seed_bytes)
        };

        match dist_impl.as_ref().unwrap() {
            DistributionImpl::NativeUniform(dist) => {
                let value = dist.sample(&mut rng);
                use aleator_core::backend::TensorOps;
                let float_value = value.as_scalar();
                Ok(PyFloat::new(py, float_value).into())
            }

            DistributionImpl::BurnUniform(dist) => {
                let tensor = dist.sample(&mut rng);
                let scalar = PyAutodiffScalar::new_from_tensor(tensor);
                Py::new(py, scalar).map(Into::into)
            }
            _ => unreachable!("Uniform distribution should only contain Uniform variants"),
        }
    }

    /// Compute log probability of a value
    ///
    /// Args:
    ///     value: The value to compute log probability for
    ///            Can be float or AutodiffScalar
    ///
    /// Returns:
    ///     float: For native backend
    ///     AutodiffScalar: For burn backend
    fn log_prob(&self, py: Python, value: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        let dist_impl = self.get_or_create_impl()?;

        // Check if value is in valid range [low, high]
        let float_val = to_native_scalar(value)?;
        if float_val < self.low || float_val > self.high {
            return Ok(PyFloat::new(py, f64::NEG_INFINITY).into());
        }

        match dist_impl.as_ref().unwrap() {
            DistributionImpl::NativeUniform(dist) => {
                let backend = NativeBackend::new();
                let tensor_value = backend.scalar(float_val);
                let log_p = dist.log_prob(&tensor_value);
                use aleator_core::backend::TensorOps;
                let float_log_p = log_p.as_scalar();
                Ok(PyFloat::new(py, float_log_p).into())
            }

            DistributionImpl::BurnUniform(dist) => {
                let tensor = to_burn_tensor(value, false)?;
                let log_p = dist.log_prob(&tensor);
                let scalar = PyAutodiffScalar::new_from_tensor(log_p);
                Py::new(py, scalar).map(Into::into)
            }
            _ => unreachable!("Uniform distribution should only contain Uniform variants"),
        }
    }

    /// Get the backend type being used
    ///
    /// Returns:
    ///     str: "native" or "burn"
    #[getter]
    fn backend_type(&self) -> PyResult<&'static str> {
        let dist_impl = self.get_or_create_impl()?;
        match dist_impl.as_ref().unwrap() {
            DistributionImpl::NativeUniform(_) => Ok("native"),

            DistributionImpl::BurnUniform(_) => Ok("burn"),
            _ => unreachable!("Uniform distribution should only contain Uniform variants"),
        }
    }

    fn __repr__(&self) -> PyResult<String> {
        let backend = if self.impl_.read().unwrap().is_some() {
            self.backend_type()?
        } else {
            "auto"
        };
        Ok(format!(
            "Uniform(low={:.1}, high={:.1}, backend={})",
            self.low, self.high, backend
        ))
    }
}

impl PyUniform {
    /// Get or lazily create the distribution implementation
    fn get_or_create_impl(&self) -> PyResult<std::sync::RwLockReadGuard<'_, Option<DistributionImpl>>> {
        // Fast path: already initialized
        {
            let guard = self.impl_.read().unwrap();
            if guard.is_some() {
                return Ok(guard);
            }
        }

        // Slow path: need to initialize
        {
            let mut guard = self.impl_.write().unwrap();
            if guard.is_none() {
                *guard = Some(self.create_impl()?);
            }
        }

        Ok(self.impl_.read().unwrap())
    }

    /// Execute a function with the native distribution.
    ///
    /// This method provides safe access to the underlying distribution
    /// for use with contexts that expect a concrete distribution type.
    ///
    /// # Errors
    ///
    /// Returns an error if the distribution is not using the native backend.
    pub fn with_native_distribution<F, R>(&self, f: F) -> PyResult<R>
    where
        F: FnOnce(&aleator_core::distributions::Uniform<NativeBackend<f64>>) -> R,
    {
        let impl_ = self.get_or_create_impl()?;
        match impl_.as_ref().unwrap() {
            DistributionImpl::NativeUniform(dist) => Ok(f(dist)),

            DistributionImpl::BurnUniform(_) => Err(PyTypeError::new_err(
                "Distribution is using burn backend, but native backend is required",
            )),
            _ => unreachable!("Uniform distribution should only contain Uniform variants"),
        }
    }

    /// Access the underlying burn distribution for low-level operations.
    ///
    /// This method provides access to the concrete burn distribution type
    /// for use with contexts that expect a concrete distribution type.
    ///
    /// # Errors
    ///
    /// Returns an error if the distribution is not using the burn backend.
    pub fn with_burn_distribution<F, R>(&self, f: F) -> PyResult<R>
    where
        F: FnOnce(&aleator_core::distributions::Uniform<BurnBackend<Autodiff<NdArray<f64>>>>) -> R,
    {
        let impl_ = self.get_or_create_impl()?;
        match impl_.as_ref().unwrap() {
            DistributionImpl::BurnUniform(dist) => Ok(f(dist)),
            DistributionImpl::NativeUniform(_) => Err(PyTypeError::new_err(
                "Distribution is using native backend, but burn backend is required",
            )),
            _ => unreachable!("Uniform distribution should only contain Uniform variants"),
        }
    }

    /// Create the distribution implementation based on backend selection
    fn create_impl(&self) -> PyResult<DistributionImpl> {
        // Priority: explicit backend > context backend > default (native)
        let backend = if let Some(ref backend) = self.explicit_backend {
            backend.clone()
        } else if let Some(backend) = get_context_backend() {
            backend
        } else {
            BackendSelection::Native(Arc::new(NativeBackend::new()))
        };

        match backend {
            BackendSelection::Native(backend) => {
                let dist = core_uniform(backend.as_ref(), self.low, self.high);
                Ok(DistributionImpl::NativeUniform(dist))
            }

            BackendSelection::Burn(backend) => {
                // Pass f64 values directly - they implement IntoScalar
                let dist = core_uniform(backend.as_ref(), self.low, self.high);
                Ok(DistributionImpl::BurnUniform(dist))
            }
        }
    }
}

/// Create a Uniform distribution
///
/// Factory function for Uniform distribution.
///
/// Args:
///     backend: Backend to use (NativeBackend or BurnBackend)
///     low: Lower bound of the distribution
///     high: Upper bound (must be greater than low)
///
/// Returns:
///     Uniform distribution instance
#[pyfunction]
pub fn uniform(backend: &Bound<'_, PyAny>, low: f64, high: f64) -> PyResult<PyUniform> {
    PyUniform::new(low, high, Some(backend))
}

/// Gamma distribution with automatic backend selection
///
/// This distribution works seamlessly with both native (CPU) and burn (autodiff)
/// backends. The backend is automatically selected based on the current context
/// or can be explicitly specified.
///
/// Examples:
/// ```python
/// # Simple usage - uses default backend
/// dist = aleator.Gamma(2.0, 1.0)
/// sample = dist.sample()
///
/// # Explicit backend
/// backend = aleator.BurnBackend()
/// dist = aleator.Gamma(2.0, 1.0, backend=backend)
/// sample = dist.sample()  # Returns AutodiffScalar
///
/// # Context-based backend selection
/// with aleator.backend_context("burn"):
///     dist = aleator.Gamma(2.0, 1.0)  # Uses burn backend
/// ```
#[pyclass(name = "Gamma")]
pub struct PyGamma {
    /// Parameters stored for repr and property access
    shape: f64,
    rate: f64,
    /// Lazy-initialized distribution implementation
    impl_: Arc<RwLock<Option<DistributionImpl>>>,
    /// Explicitly set backend (if any)
    explicit_backend: Option<BackendSelection>,
}

#[pymethods]
impl PyGamma {
    #[new]
    #[pyo3(signature = (shape, rate, *, backend=None))]
    pub fn new(shape: f64, rate: f64, backend: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        if shape <= 0.0 || rate <= 0.0 {
            return Err(PyValueError::new_err("Shape and rate must be positive"));
        }

        // Validate numeric parameters
        validate_numeric(shape, "shape")?;
        validate_numeric(rate, "rate")?;

        let explicit_backend = if let Some(backend_obj) = backend {
            Some(parse_backend(backend_obj)?)
        } else {
            None
        };

        Ok(Self {
            shape,
            rate,
            impl_: Arc::new(RwLock::new(None)),
            explicit_backend,
        })
    }

    /// Shape parameter of the distribution
    #[getter]
    fn shape(&self) -> f64 {
        self.shape
    }

    /// Rate parameter of the distribution
    #[getter]
    fn rate(&self) -> f64 {
        self.rate
    }

    /// Sample a value from the distribution
    ///
    /// Returns:
    ///     float: For native backend
    ///     AutodiffScalar: For burn backend
    #[pyo3(signature = (*, seed=None))]
    fn sample(&self, py: Python, seed: Option<u64>) -> PyResult<PyObject> {
        let dist_impl = self.get_or_create_impl()?;

        let mut rng = if let Some(s) = seed {
            StdRng::seed_from_u64(s)
        } else {
            // Generate a random seed
            let seed_bytes: [u8; 32] = rand::rng().random();
            StdRng::from_seed(seed_bytes)
        };

        match dist_impl.as_ref().unwrap() {
            DistributionImpl::NativeGamma(dist) => {
                let value = dist.sample(&mut rng);
                use aleator_core::backend::TensorOps;
                let float_value = value.as_scalar();
                Ok(PyFloat::new(py, float_value).into())
            }

            DistributionImpl::BurnGamma(dist) => {
                let tensor = dist.sample(&mut rng);
                let scalar = PyAutodiffScalar::new_from_tensor(tensor);
                Py::new(py, scalar).map(Into::into)
            }
            _ => unreachable!("Gamma distribution should only contain Gamma variants"),
        }
    }

    /// Compute log probability of a value
    ///
    /// Args:
    ///     value: The value to compute log probability for
    ///            Can be float or AutodiffScalar
    ///
    /// Returns:
    ///     float: For native backend
    ///     AutodiffScalar: For burn backend
    fn log_prob(&self, py: Python, value: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        let dist_impl = self.get_or_create_impl()?;

        // Check if value is positive
        let float_val = to_native_scalar(value)?;
        if float_val <= 0.0 {
            return Ok(PyFloat::new(py, f64::NEG_INFINITY).into());
        }

        match dist_impl.as_ref().unwrap() {
            DistributionImpl::NativeGamma(dist) => {
                let backend = NativeBackend::new();
                let tensor_value = backend.scalar(float_val);
                let log_p = dist.log_prob(&tensor_value);
                use aleator_core::backend::TensorOps;
                let float_log_p = log_p.as_scalar();
                Ok(PyFloat::new(py, float_log_p).into())
            }

            DistributionImpl::BurnGamma(dist) => {
                let tensor = to_burn_tensor(value, false)?;
                let log_p = dist.log_prob(&tensor);
                let scalar = PyAutodiffScalar::new_from_tensor(log_p);
                Py::new(py, scalar).map(Into::into)
            }
            _ => unreachable!("Gamma distribution should only contain Gamma variants"),
        }
    }

    /// Get the backend type being used
    ///
    /// Returns:
    ///     str: "native" or "burn"
    #[getter]
    fn backend_type(&self) -> PyResult<&'static str> {
        let dist_impl = self.get_or_create_impl()?;
        match dist_impl.as_ref().unwrap() {
            DistributionImpl::NativeGamma(_) => Ok("native"),

            DistributionImpl::BurnGamma(_) => Ok("burn"),
            _ => unreachable!("Gamma distribution should only contain Gamma variants"),
        }
    }

    fn __repr__(&self) -> PyResult<String> {
        let backend = if self.impl_.read().unwrap().is_some() {
            self.backend_type()?
        } else {
            "auto"
        };
        Ok(format!(
            "Gamma(shape={:.1}, rate={:.1}, backend={})",
            self.shape, self.rate, backend
        ))
    }
}

impl PyGamma {
    /// Get or lazily create the distribution implementation
    fn get_or_create_impl(&self) -> PyResult<std::sync::RwLockReadGuard<'_, Option<DistributionImpl>>> {
        // Fast path: already initialized
        {
            let guard = self.impl_.read().unwrap();
            if guard.is_some() {
                return Ok(guard);
            }
        }

        // Slow path: need to initialize
        {
            let mut guard = self.impl_.write().unwrap();
            if guard.is_none() {
                *guard = Some(self.create_impl()?);
            }
        }

        Ok(self.impl_.read().unwrap())
    }

    /// Execute a function with the native distribution.
    ///
    /// This method provides safe access to the underlying distribution
    /// for use with contexts that expect a concrete distribution type.
    ///
    /// # Errors
    ///
    /// Returns an error if the distribution is not using the native backend.
    pub fn with_native_distribution<F, R>(&self, f: F) -> PyResult<R>
    where
        F: FnOnce(&aleator_core::distributions::Gamma<NativeBackend<f64>>) -> R,
    {
        let impl_ = self.get_or_create_impl()?;
        match impl_.as_ref().unwrap() {
            DistributionImpl::NativeGamma(dist) => Ok(f(dist)),

            DistributionImpl::BurnGamma(_) => Err(PyTypeError::new_err(
                "Distribution is using burn backend, but native backend is required",
            )),
            _ => unreachable!("Gamma distribution should only contain Gamma variants"),
        }
    }

    /// Access the underlying burn distribution for low-level operations.
    ///
    /// This method provides access to the concrete burn distribution type
    /// for use with contexts that expect a concrete distribution type.
    ///
    /// # Errors
    ///
    /// Returns an error if the distribution is not using the burn backend.
    pub fn with_burn_distribution<F, R>(&self, f: F) -> PyResult<R>
    where
        F: FnOnce(&aleator_core::distributions::Gamma<BurnBackend<Autodiff<NdArray<f64>>>>) -> R,
    {
        let impl_ = self.get_or_create_impl()?;
        match impl_.as_ref().unwrap() {
            DistributionImpl::BurnGamma(dist) => Ok(f(dist)),
            DistributionImpl::NativeGamma(_) => Err(PyTypeError::new_err(
                "Distribution is using native backend, but burn backend is required",
            )),
            _ => unreachable!("Gamma distribution should only contain Gamma variants"),
        }
    }

    /// Create the distribution implementation based on backend selection
    fn create_impl(&self) -> PyResult<DistributionImpl> {
        // Priority: explicit backend > context backend > default (native)
        let backend = if let Some(ref backend) = self.explicit_backend {
            backend.clone()
        } else if let Some(backend) = get_context_backend() {
            backend
        } else {
            BackendSelection::Native(Arc::new(NativeBackend::new()))
        };

        match backend {
            BackendSelection::Native(backend) => {
                let dist = core_gamma(backend.as_ref(), self.shape, self.rate);
                Ok(DistributionImpl::NativeGamma(dist))
            }

            BackendSelection::Burn(backend) => {
                // Pass f64 values directly - they implement IntoScalar
                let dist = core_gamma(backend.as_ref(), self.shape, self.rate);
                Ok(DistributionImpl::BurnGamma(dist))
            }
        }
    }
}

/// Create a Gamma distribution
///
/// Factory function for Gamma distribution.
///
/// Args:
///     backend: Backend to use (NativeBackend or BurnBackend)
///     shape: Shape parameter (must be positive)
///     rate: Rate parameter (must be positive)
///
/// Returns:
///     Gamma distribution instance
#[pyfunction]
pub fn gamma(backend: &Bound<'_, PyAny>, shape: f64, rate: f64) -> PyResult<PyGamma> {
    PyGamma::new(shape, rate, Some(backend))
}

/// Bernoulli distribution with automatic backend selection
///
/// This distribution works seamlessly with both native (CPU) and burn (autodiff)
/// backends. The backend is automatically selected based on the current context
/// or can be explicitly specified.
///
/// Examples:
/// ```python
/// # Simple usage - uses default backend
/// dist = aleator.Bernoulli(0.7)
/// sample = dist.sample()  # Returns bool
///
/// # Explicit backend
/// backend = aleator.BurnBackend()
/// dist = aleator.Bernoulli(0.7, backend=backend)
/// sample = dist.sample()  # Returns bool (AutodiffScalar for log_prob)
///
/// # Context-based backend selection
/// with aleator.backend_context("burn"):
///     dist = aleator.Bernoulli(0.7)  # Uses burn backend
/// ```
#[pyclass(name = "Bernoulli")]
pub struct PyBernoulli {
    /// Probability parameter
    p: f64,
    /// Lazy-initialized distribution implementation
    impl_: Arc<RwLock<Option<DistributionImpl>>>,
    /// Explicitly set backend (if any)
    explicit_backend: Option<BackendSelection>,
}

#[pymethods]
impl PyBernoulli {
    #[new]
    #[pyo3(signature = (p, *, backend=None))]
    pub fn new(p: f64, backend: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        if !(0.0..=1.0).contains(&p) {
            return Err(PyValueError::new_err("Probability must be in [0, 1]"));
        }

        // Validate numeric parameters
        validate_numeric(p, "p")?;

        let explicit_backend = if let Some(backend_obj) = backend {
            Some(parse_backend(backend_obj)?)
        } else {
            None
        };

        Ok(Self {
            p,
            impl_: Arc::new(RwLock::new(None)),
            explicit_backend,
        })
    }

    /// Probability parameter
    #[getter]
    fn p(&self) -> f64 {
        self.p
    }

    /// Sample a value from the distribution
    ///
    /// Returns:
    ///     bool: True with probability p, False otherwise
    #[pyo3(signature = (*, seed=None))]
    fn sample(&self, _py: Python, seed: Option<u64>) -> PyResult<bool> {
        let dist_impl = self.get_or_create_impl()?;

        let mut rng = if let Some(s) = seed {
            StdRng::seed_from_u64(s)
        } else {
            // Generate a random seed
            let seed_bytes: [u8; 32] = rand::rng().random();
            StdRng::from_seed(seed_bytes)
        };

        match dist_impl.as_ref().unwrap() {
            DistributionImpl::NativeBernoulli(dist) => {
                let value = dist.sample(&mut rng);
                use aleator_core::backend::TensorOps;
                Ok(value.as_scalar() > 0.5)
            }

            DistributionImpl::BurnBernoulli(dist) => {
                let tensor = dist.sample(&mut rng);
                use aleator_core::backend::TensorOps;
                Ok(tensor.as_scalar() > 0.5)
            }
            _ => unreachable!("Bernoulli distribution should only contain Bernoulli variants"),
        }
    }

    /// Compute log probability of a value
    ///
    /// Args:
    ///     value: bool value to compute log probability for
    ///
    /// Returns:
    ///     float: For native backend
    ///     AutodiffScalar: For burn backend
    fn log_prob(&self, py: Python, value: bool) -> PyResult<PyObject> {
        let dist_impl = self.get_or_create_impl()?;
        let float_val = if value { 1.0 } else { 0.0 };

        match dist_impl.as_ref().unwrap() {
            DistributionImpl::NativeBernoulli(dist) => {
                let backend = NativeBackend::new();
                let tensor_value = backend.scalar(float_val);
                let log_p = dist.log_prob(&tensor_value);
                use aleator_core::backend::TensorOps;
                let float_log_p = log_p.as_scalar();
                Ok(PyFloat::new(py, float_log_p).into())
            }

            DistributionImpl::BurnBernoulli(dist) => {
                use aleator_core::backend::ComputeBackend;
                use aleator_core::backend::burn::BurnBackend;
                use burn::backend::{Autodiff, NdArray};
                let backend = BurnBackend::<Autodiff<NdArray<f64>>>::new();
                let tensor = backend.scalar(float_val);
                let log_p = dist.log_prob(&tensor);
                let scalar = PyAutodiffScalar::new_from_tensor(log_p);
                Py::new(py, scalar).map(Into::into)
            }
            _ => unreachable!("Bernoulli distribution should only contain Bernoulli variants"),
        }
    }

    /// Get the backend type being used
    ///
    /// Returns:
    ///     str: "native" or "burn"
    #[getter]
    fn backend_type(&self) -> PyResult<&'static str> {
        let dist_impl = self.get_or_create_impl()?;
        match dist_impl.as_ref().unwrap() {
            DistributionImpl::NativeBernoulli(_) => Ok("native"),

            DistributionImpl::BurnBernoulli(_) => Ok("burn"),
            _ => unreachable!("Bernoulli distribution should only contain Bernoulli variants"),
        }
    }

    fn __repr__(&self) -> PyResult<String> {
        let backend = if self.impl_.read().unwrap().is_some() {
            self.backend_type()?
        } else {
            "auto"
        };
        Ok(format!("Bernoulli(p={:.3}, backend={})", self.p, backend))
    }
}

impl PyBernoulli {
    /// Get or lazily create the distribution implementation
    fn get_or_create_impl(&self) -> PyResult<std::sync::RwLockReadGuard<'_, Option<DistributionImpl>>> {
        // Fast path: already initialized
        {
            let guard = self.impl_.read().unwrap();
            if guard.is_some() {
                return Ok(guard);
            }
        }

        // Slow path: need to initialize
        {
            let mut guard = self.impl_.write().unwrap();
            if guard.is_none() {
                *guard = Some(self.create_impl()?);
            }
        }

        Ok(self.impl_.read().unwrap())
    }

    /// Execute a function with the native distribution.
    ///
    /// This method provides safe access to the underlying distribution
    /// for use with contexts that expect a concrete distribution type.
    ///
    /// # Errors
    ///
    /// Returns an error if the distribution is not using the native backend.
    pub fn with_native_distribution<F, R>(&self, f: F) -> PyResult<R>
    where
        F: FnOnce(&aleator_core::distributions::Bernoulli<NativeBackend<f64>>) -> R,
    {
        let impl_ = self.get_or_create_impl()?;
        match impl_.as_ref().unwrap() {
            DistributionImpl::NativeBernoulli(dist) => Ok(f(dist)),

            DistributionImpl::BurnBernoulli(_) => Err(PyTypeError::new_err(
                "Distribution is using burn backend, but native backend is required",
            )),
            _ => unreachable!("Bernoulli distribution should only contain Bernoulli variants"),
        }
    }

    /// Access the underlying burn distribution for low-level operations.
    ///
    /// This method provides access to the concrete burn distribution type
    /// for use with contexts that expect a concrete distribution type.
    ///
    /// # Errors
    ///
    /// Returns an error if the distribution is not using the burn backend.
    pub fn with_burn_distribution<F, R>(&self, f: F) -> PyResult<R>
    where
        F: FnOnce(&aleator_core::distributions::Bernoulli<BurnBackend<Autodiff<NdArray<f64>>>>) -> R,
    {
        let impl_ = self.get_or_create_impl()?;
        match impl_.as_ref().unwrap() {
            DistributionImpl::BurnBernoulli(dist) => Ok(f(dist)),
            DistributionImpl::NativeBernoulli(_) => Err(PyTypeError::new_err(
                "Distribution is using native backend, but burn backend is required",
            )),
            _ => unreachable!("Bernoulli distribution should only contain Bernoulli variants"),
        }
    }

    /// Create the distribution implementation based on backend selection
    fn create_impl(&self) -> PyResult<DistributionImpl> {
        // Priority: explicit backend > context backend > default (native)
        let backend = if let Some(ref backend) = self.explicit_backend {
            backend.clone()
        } else if let Some(backend) = get_context_backend() {
            backend
        } else {
            BackendSelection::Native(Arc::new(NativeBackend::new()))
        };

        match backend {
            BackendSelection::Native(backend) => {
                let dist = core_bernoulli(backend.as_ref(), self.p);
                Ok(DistributionImpl::NativeBernoulli(dist))
            }

            BackendSelection::Burn(backend) => {
                // Pass f64 values directly - they implement IntoScalar
                let dist = core_bernoulli(backend.as_ref(), self.p);
                Ok(DistributionImpl::BurnBernoulli(dist))
            }
        }
    }
}

/// Create a Bernoulli distribution
///
/// Factory function for Bernoulli distribution.
///
/// Args:
///     backend: Backend to use (NativeBackend or BurnBackend)
///     p: Probability of success (must be in [0, 1])
///
/// Returns:
///     Bernoulli distribution instance
#[pyfunction]
pub fn bernoulli(backend: &Bound<'_, PyAny>, p: f64) -> PyResult<PyBernoulli> {
    PyBernoulli::new(p, Some(backend))
}

/// Categorical distribution with automatic backend selection
///
/// This distribution works seamlessly with both native (CPU) and burn (autodiff)
/// backends. The backend is automatically selected based on the current context
/// or can be explicitly specified.
///
/// Examples:
/// ```python
/// # Simple usage - uses default backend
/// dist = aleator.Categorical([0.2, 0.3, 0.5])
/// sample = dist.sample()  # Returns int
///
/// # Explicit backend
/// backend = aleator.BurnBackend()
/// dist = aleator.Categorical([0.2, 0.3, 0.5], backend=backend)
/// sample = dist.sample()  # Returns int (AutodiffScalar for log_prob)
///
/// # Context-based backend selection
/// with aleator.backend_context("burn"):
///     dist = aleator.Categorical([0.2, 0.3, 0.5])  # Uses burn backend
/// ```
#[pyclass(name = "Categorical")]
pub struct PyCategorical {
    /// Store normalized probabilities for property access.
    /// We normalize during construction to ensure valid distribution.
    probs: Vec<f64>,
    /// Lazy initialization allows backend selection at first use rather than construction.
    /// This enables context-based backend selection without requiring explicit backend params.
    impl_: Arc<RwLock<Option<DistributionImpl>>>,
    /// Explicit backend overrides context-based selection.
    /// This supports users who want deterministic backend selection.
    explicit_backend: Option<BackendSelection>,
}

#[pymethods]
impl PyCategorical {
    #[new]
    #[pyo3(signature = (probs, *, backend=None))]
    #[allow(clippy::needless_pass_by_value)] // PyO3 requires owned Vec for Python -> Rust conversion
    pub fn new(probs: Vec<f64>, backend: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        // Validate and normalize probabilities at construction time.
        // This ensures we fail fast with clear error messages.
        if probs.is_empty() {
            return Err(PyValueError::new_err("Probabilities cannot be empty"));
        }
        // Validate each probability value
        for (i, &p) in probs.iter().enumerate() {
            validate_numeric(p, &format!("probs[{i}]"))?;
            if p < 0.0 {
                return Err(PyValueError::new_err(format!(
                    "probs[{i}] must be non-negative, got {p}"
                )));
            }
        }

        let sum: f64 = probs.iter().sum();
        if sum == 0.0 {
            return Err(PyValueError::new_err("Probabilities sum to zero"));
        }

        // Normalize probabilities to sum to 1.0
        // This is more user-friendly than requiring exact normalization
        let normalized_probs: Vec<f64> = probs.iter().map(|&p| p / sum).collect();

        let explicit_backend = if let Some(backend_obj) = backend {
            Some(parse_backend(backend_obj)?)
        } else {
            None
        };

        Ok(Self {
            probs: normalized_probs,
            impl_: Arc::new(RwLock::new(None)),
            explicit_backend,
        })
    }

    /// Normalized probability vector
    #[getter]
    fn probs(&self) -> Vec<f64> {
        self.probs.clone()
    }

    /// Number of categories
    #[getter]
    fn num_categories(&self) -> usize {
        self.probs.len()
    }

    /// Sample a value from the distribution
    ///
    /// Returns:
    ///     int: Category index (0 to num_categories-1)
    #[pyo3(signature = (*, seed=None))]
    fn sample(&self, _py: Python, seed: Option<u64>) -> PyResult<usize> {
        let dist_impl = self.get_or_create_impl()?;

        let mut rng = if let Some(s) = seed {
            StdRng::seed_from_u64(s)
        } else {
            // Generate a random seed
            let seed_bytes: [u8; 32] = rand::rng().random();
            StdRng::from_seed(seed_bytes)
        };

        match dist_impl.as_ref().unwrap() {
            DistributionImpl::NativeCategorical(dist) => {
                let value = dist.sample(&mut rng);
                use aleator_core::backend::TensorOps;
                // Categorical returns the index as a scalar value
                let index = value.as_scalar();
                // The distribution ensures this is always a valid category index
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                Ok(index as usize)
            }

            DistributionImpl::BurnCategorical(dist) => {
                let tensor = dist.sample(&mut rng);
                use aleator_core::backend::TensorOps;
                let index = tensor.as_scalar();
                // The distribution ensures this is always a valid category index
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                Ok(index as usize)
            }
            _ => unreachable!("Categorical distribution should only contain Categorical variants"),
        }
    }

    /// Compute log probability of a value
    ///
    /// Args:
    ///     value: Category index to compute log probability for
    ///
    /// Returns:
    ///     float: For native backend
    ///     AutodiffScalar: For burn backend
    fn log_prob(&self, py: Python, value: usize) -> PyResult<PyObject> {
        let dist_impl = self.get_or_create_impl()?;

        // Validate category index
        if value >= self.probs.len() {
            return Err(PyValueError::new_err(format!(
                "Category index {} out of range [0, {})",
                value,
                self.probs.len()
            )));
        }

        match dist_impl.as_ref().unwrap() {
            DistributionImpl::NativeCategorical(dist) => {
                let backend = NativeBackend::new();
                let tensor_value = backend.scalar(value as f64);
                let log_p = dist.log_prob(&tensor_value);
                use aleator_core::backend::TensorOps;
                let float_log_p = log_p.as_scalar();
                Ok(PyFloat::new(py, float_log_p).into())
            }

            DistributionImpl::BurnCategorical(dist) => {
                use aleator_core::backend::ComputeBackend;
                use aleator_core::backend::burn::BurnBackend;
                use burn::backend::{Autodiff, NdArray};
                let backend = BurnBackend::<Autodiff<NdArray<f64>>>::new();
                let tensor = backend.scalar(value as f64);
                let log_p = dist.log_prob(&tensor);
                let scalar = PyAutodiffScalar::new_from_tensor(log_p);
                Py::new(py, scalar).map(Into::into)
            }
            _ => unreachable!("Categorical distribution should only contain Categorical variants"),
        }
    }

    /// Get the backend type being used
    ///
    /// Returns:
    ///     str: "native" or "burn"
    #[getter]
    fn backend_type(&self) -> PyResult<&'static str> {
        let dist_impl = self.get_or_create_impl()?;
        match dist_impl.as_ref().unwrap() {
            DistributionImpl::NativeCategorical(_) => Ok("native"),

            DistributionImpl::BurnCategorical(_) => Ok("burn"),
            _ => unreachable!("Categorical distribution should only contain Categorical variants"),
        }
    }

    fn __repr__(&self) -> PyResult<String> {
        let backend = if self.impl_.read().unwrap().is_some() {
            self.backend_type()?
        } else {
            "auto"
        };
        // Show first few probabilities for readability
        let probs_str = if self.probs.len() <= 4 {
            format!("{:?}", self.probs)
        } else {
            format!(
                "[{:.3}, {:.3}, {:.3}, ... ({} total)]",
                self.probs[0],
                self.probs[1],
                self.probs[2],
                self.probs.len()
            )
        };
        Ok(format!("Categorical(probs={probs_str}, backend={backend})"))
    }
}

impl PyCategorical {
    /// Get or lazily create the distribution implementation.
    ///
    /// Lazy initialization enables:
    /// 1. Context-based backend selection after construction
    /// 2. Avoiding backend initialization cost until first use
    /// 3. Changing global backend context without recreating distributions
    fn get_or_create_impl(&self) -> PyResult<std::sync::RwLockReadGuard<'_, Option<DistributionImpl>>> {
        // Fast path: already initialized
        {
            let guard = self.impl_.read().unwrap();
            if guard.is_some() {
                return Ok(guard);
            }
        }

        // Slow path: need to initialize
        {
            let mut guard = self.impl_.write().unwrap();
            if guard.is_none() {
                *guard = Some(self.create_impl()?);
            }
        }

        Ok(self.impl_.read().unwrap())
    }

    /// Execute a function with the native distribution.
    ///
    /// This method provides safe access to the underlying distribution
    /// for use with contexts that expect a concrete distribution type.
    ///
    /// # Errors
    ///
    /// Returns an error if the distribution is not using the native backend.
    pub fn with_native_distribution<F, R>(&self, f: F) -> PyResult<R>
    where
        F: FnOnce(&aleator_core::distributions::Categorical<NativeBackend<f64>>) -> R,
    {
        let impl_ = self.get_or_create_impl()?;
        match impl_.as_ref().unwrap() {
            DistributionImpl::NativeCategorical(dist) => Ok(f(dist)),

            DistributionImpl::BurnCategorical(_) => Err(PyTypeError::new_err(
                "Distribution is using burn backend, but native backend is required",
            )),
            _ => unreachable!("Categorical distribution should only contain Categorical variants"),
        }
    }

    /// Access the underlying burn distribution for low-level operations.
    ///
    /// This method provides access to the concrete burn distribution type
    /// for use with contexts that expect a concrete distribution type.
    ///
    /// # Errors
    ///
    /// Returns an error if the distribution is not using the burn backend.
    pub fn with_burn_distribution<F, R>(&self, f: F) -> PyResult<R>
    where
        F: FnOnce(&aleator_core::distributions::Categorical<BurnBackend<Autodiff<NdArray<f64>>>>) -> R,
    {
        let impl_ = self.get_or_create_impl()?;
        match impl_.as_ref().unwrap() {
            DistributionImpl::BurnCategorical(dist) => Ok(f(dist)),
            DistributionImpl::NativeCategorical(_) => Err(PyTypeError::new_err(
                "Distribution is using native backend, but burn backend is required",
            )),
            _ => unreachable!("Categorical distribution should only contain Categorical variants"),
        }
    }

    /// Create the distribution implementation based on backend selection.
    ///
    /// Priority order enables flexible usage patterns:
    /// 1. Explicit backend: User knows exactly what they want
    /// 2. Context backend: Allows batch operations with consistent backend
    /// 3. Default (native): Zero-config usage for simple cases
    fn create_impl(&self) -> PyResult<DistributionImpl> {
        let backend = if let Some(ref backend) = self.explicit_backend {
            backend.clone()
        } else if let Some(backend) = get_context_backend() {
            backend
        } else {
            BackendSelection::Native(Arc::new(NativeBackend::new()))
        };

        match backend {
            BackendSelection::Native(backend) => {
                let dist = core_categorical(backend.as_ref(), &self.probs);
                Ok(DistributionImpl::NativeCategorical(dist))
            }

            BackendSelection::Burn(backend) => {
                let dist = core_categorical(backend.as_ref(), &self.probs);
                Ok(DistributionImpl::BurnCategorical(dist))
            }
        }
    }
}

/// Create a Categorical distribution
///
/// Factory function for Categorical distribution.
///
/// Args:
///     backend: Backend to use (NativeBackend or BurnBackend)
///     probs: Probability weights for each category (will be normalized)
///
/// Returns:
///     Categorical distribution instance
#[pyfunction]
pub fn categorical(backend: &Bound<'_, PyAny>, probs: Vec<f64>) -> PyResult<PyCategorical> {
    PyCategorical::new(probs, Some(backend))
}
