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

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyFloat;
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::sync::{Arc, RwLock};

use aleator_core::backend::NativeBackend;
use aleator_core::distributions::{Distribution, beta as core_beta, normal as core_normal};

#[cfg(feature = "burn-backend")]
use {
    crate::burn_backend::PyAutodiffScalar,
    crate::burn_backend_wrapper::PyBurnBackend,
    aleator_core::backend::ComputeBackend,
    aleator_core::backend::burn::{BurnBackend, BurnTensor},
    burn::backend::{Autodiff, NdArray},
};

use crate::backend::PyNativeBackend;

// Thread-local storage for the current backend context
thread_local! {
    static CURRENT_BACKEND: RwLock<Option<BackendSelection>> = const { RwLock::new(None) };
}

/// Backend selection for distributions
#[derive(Clone)]
enum BackendSelection {
    Native(Arc<NativeBackend<f64>>),
    #[cfg(feature = "burn-backend")]
    Burn(Arc<BurnBackend<Autodiff<NdArray<f64>>>>),
}

/// Internal distribution representation that handles both backends
///
/// We use concrete types instead of trait objects because Distribution
/// is not object-safe due to generic methods.
enum DistributionImpl {
    NativeNormal(aleator_core::distributions::Normal<NativeBackend<f64>>),
    #[cfg(feature = "burn-backend")]
    BurnNormal(aleator_core::distributions::Normal<BurnBackend<Autodiff<NdArray<f64>>>>),
    NativeBeta(aleator_core::distributions::Beta<NativeBackend<f64>>),
    #[cfg(feature = "burn-backend")]
    BurnBeta(aleator_core::distributions::Beta<BurnBackend<Autodiff<NdArray<f64>>>>),
}

/// Normal (Gaussian) distribution with automatic backend selection
///
/// This distribution works seamlessly with both native (CPU) and burn (autodiff)
/// backends. The backend is automatically selected based on the current context
/// or can be explicitly specified.
///
/// Examples:
///     >>> # Simple usage - uses default backend
///     >>> dist = aleator.Normal(0.0, 1.0)
///     >>> sample = dist.sample()
///
///     >>> # Explicit backend
///     >>> backend = aleator.BurnBackend()
///     >>> dist = aleator.Normal(0.0, 1.0, backend=backend)
///     >>> sample = dist.sample()  # Returns AutodiffScalar
///
///     >>> # Context-based backend selection
///     >>> with aleator.backend_context("burn"):
///     ...     dist = aleator.Normal(0.0, 1.0)  # Uses burn backend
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
            #[cfg(feature = "burn-backend")]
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
                let v = extract_float_value(value)?;
                let backend = NativeBackend::new();
                let tensor_value = backend.scalar(v);
                let log_p = dist.log_prob(&tensor_value);
                use aleator_core::backend::TensorOps;
                let float_log_p = log_p.as_scalar();
                Ok(PyFloat::new(py, float_log_p).into())
            }
            #[cfg(feature = "burn-backend")]
            DistributionImpl::BurnNormal(dist) => {
                let tensor = extract_burn_value(value)?;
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
            #[cfg(feature = "burn-backend")]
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
            #[cfg(feature = "burn-backend")]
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
    #[cfg(feature = "burn-backend")]
    if let Ok(burn) = backend.extract::<PyRef<PyBurnBackend>>() {
        return Ok(BackendSelection::Burn(Arc::clone(&burn.inner)));
    }

    Err(PyTypeError::new_err(
        "Invalid backend type. Expected NativeBackend or BurnBackend",
    ))
}

/// Extract a float value from Python object (float or `AutodiffScalar`)
fn extract_float_value(value: &Bound<'_, PyAny>) -> PyResult<f64> {
    // Try direct float extraction
    if let Ok(v) = value.extract::<f64>() {
        return Ok(v);
    }

    // Try AutodiffScalar
    #[cfg(feature = "burn-backend")]
    if let Ok(scalar) = value.extract::<PyRef<PyAutodiffScalar>>() {
        return scalar.value();
    }

    Err(PyTypeError::new_err("Expected float or AutodiffScalar"))
}

/// Extract a burn tensor value from Python object
#[cfg(feature = "burn-backend")]
fn extract_burn_value(value: &Bound<'_, PyAny>) -> PyResult<BurnTensor<Autodiff<NdArray<f64>>>> {
    // Try AutodiffScalar first
    if let Ok(scalar) = value.extract::<PyRef<PyAutodiffScalar>>() {
        if let Some(ref tensor) = scalar.inner {
            return Ok(tensor.clone());
        }
        return Err(PyTypeError::new_err("AutodiffScalar not initialized"));
    }

    // Try float and convert
    if let Ok(v) = value.extract::<f64>() {
        let backend = BurnBackend::<Autodiff<NdArray<f64>>>::new();
        let tensor = backend.scalar(v);
        return Ok(tensor);
    }

    Err(PyTypeError::new_err("Expected float or AutodiffScalar"))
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
            #[cfg(feature = "burn-backend")]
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
/// Args:
///     mean: Mean of the distribution
///     std: Standard deviation (must be positive)
///     backend: Optional backend to use (NativeBackend or BurnBackend)
///
/// Returns:
///     Normal distribution instance
#[pyfunction]
#[pyo3(signature = (mean, std, *, backend=None))]
pub fn normal(mean: f64, std: f64, backend: Option<&Bound<'_, PyAny>>) -> PyResult<PyNormal> {
    PyNormal::new(mean, std, backend)
}

/// Beta distribution with automatic backend selection
///
/// This distribution works seamlessly with both native (CPU) and burn (autodiff)
/// backends. The backend is automatically selected based on the current context
/// or can be explicitly specified.
///
/// Examples:
///     >>> # Simple usage - uses default backend
///     >>> dist = aleator.Beta(2.0, 5.0)
///     >>> sample = dist.sample()
///
///     >>> # Explicit backend
///     >>> backend = aleator.BurnBackend()
///     >>> dist = aleator.Beta(2.0, 5.0, backend=backend)
///     >>> sample = dist.sample()  # Returns AutodiffScalar
///
///     >>> # Context-based backend selection
///     >>> with aleator.backend_context("burn"):
///     ...     dist = aleator.Beta(2.0, 5.0)  # Uses burn backend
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
            #[cfg(feature = "burn-backend")]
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
        let float_val = extract_float_value(value)?;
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
            #[cfg(feature = "burn-backend")]
            DistributionImpl::BurnBeta(dist) => {
                let tensor = extract_burn_value(value)?;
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
            #[cfg(feature = "burn-backend")]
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
            #[cfg(feature = "burn-backend")]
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
/// Args:
///     alpha: Alpha parameter (must be positive)
///     beta: Beta parameter (must be positive)
///     backend: Optional backend to use (NativeBackend or BurnBackend)
///
/// Returns:
///     Beta distribution instance
#[pyfunction]
#[pyo3(signature = (alpha, beta, *, backend=None))]
pub fn beta(alpha: f64, beta: f64, backend: Option<&Bound<'_, PyAny>>) -> PyResult<PyBeta> {
    PyBeta::new(alpha, beta, backend)
}
