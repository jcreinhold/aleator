//! MCMC context wrapper for Python-Rust bridging
//!
//! This module provides a simplified context that only supports the Native backend,
//! optimized for scalar operations with minimal overhead.
//!
//! # Design Philosophy
//!
//! - Safety first: Zero undefined behavior, proper lifetime management
//! - Performance: Minimal overhead for distribution dispatch and string handling
//! - Future-proof: Ready for free-threaded Python (3.13+) while maintaining GIL compatibility

use crate::distributions::{PyBernoulli, PyBeta, PyCategorical, PyGamma, PyNormal, PyUniform};
use crate::error::context_error_to_pyerr;
use aleator::metropolis_hastings::MCMCContext as RustContext;
use pyo3::exceptions::{PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use pyo3::sync::MutexExt;
use std::cell::UnsafeCell;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

/// Internal storage for context - either owned or borrowed
enum ContextStorage {
    /// Owned context for normal usage
    Owned(Arc<Mutex<RustContext>>),
    /// Borrowed context for callback scenarios
    /// Uses `UnsafeCell` for interior mutability with manual lifetime management
    Borrowed(UnsafeCell<NonNull<RustContext>>),
}

// SAFETY: Manual Send/Sync implementation is required because:
// 1. The Borrowed variant contains UnsafeCell and NonNull which are !Send and !Sync
// 2. Thread safety is guaranteed by Python's Global Interpreter Lock (GIL)
// 3. The Owned variant uses Arc<Mutex<>> which is already Send+Sync
// 4. The Borrowed variant is only used within Python callback contexts where the GIL is held
// 5. We never access the raw pointer from multiple threads simultaneously
unsafe impl Send for ContextStorage {}
unsafe impl Sync for ContextStorage {}

/// MCMC context that works with Native backend only
///
/// This implementation provides direct access to native MCMC operations
/// with minimal overhead. All values are returned as f64 for optimal performance.
///
/// # Thread Safety and Memory Safety
///
/// - For owned contexts: Uses Arc<Mutex<RustContext>> for safe shared ownership
/// - For borrowed contexts: Uses careful lifetime management with validity checks
/// - Compatible with both GIL-based and free-threaded Python builds
#[pyclass(name = "MCMCContext")]
pub struct PyMCMCContext {
    /// Context storage - either owned or borrowed
    storage: ContextStorage,
    /// Validity flag for borrowed contexts
    is_valid: bool,
}

impl PyMCMCContext {
    /// Create a new `PyMCMCContext` from owned `RustContext`
    ///
    /// # Design Rationale
    ///
    /// Takes ownership of the `RustContext` to eliminate use-after-free risks
    /// while enabling safe parallel access across threads.
    pub fn from_owned_context(ctx: RustContext) -> Self {
        Self {
            storage: ContextStorage::Owned(Arc::new(Mutex::new(ctx))),
            is_valid: true,
        }
    }

    /// Create a new `PyMCMCContext` from a raw pointer for callback scenarios
    ///
    /// # Design Rationale
    ///
    /// For sampler callbacks, we receive a borrowed `&mut RustContext` as a raw pointer.
    /// Instead of using dangerous `std::ptr::read` (which creates a bitwise copy and can
    /// cause double-free), we maintain the borrow relationship with proper lifetime tracking.
    ///
    /// # Safety
    ///
    /// The caller must ensure:
    /// 1. The pointer is valid for the entire lifetime of the `PyMCMCContext`
    /// 2. The `PyMCMCContext` is dropped before the pointed-to context is invalidated
    /// 3. No other code accesses the context while this wrapper exists
    ///
    /// This is satisfied in the sampler callback pattern where the context
    /// is used only within the callback scope.
    pub fn from_native_context(ctx_ptr: *mut RustContext) -> Self {
        // SAFETY: We don't use std::ptr::read which would create a dangerous bitwise copy.
        // Instead, we store the pointer directly and access it through careful borrowing.
        // The is_valid flag ensures we don't use it after the callback returns.

        // Ensure the pointer is non-null
        #[allow(clippy::expect_used)] // Null pointer is a programmer error, not a runtime condition
        let non_null = NonNull::new(ctx_ptr).expect("Context pointer must not be null");

        Self {
            storage: ContextStorage::Borrowed(UnsafeCell::new(non_null)),
            is_valid: true,
        }
    }

    /// Invalidate the context to prevent use after the Rust lifetime ends
    ///
    /// # Design Rationale
    ///
    /// Ensures the context cannot be used after the callback returns.
    pub fn invalidate(&mut self) {
        self.is_valid = false;
    }

    /// Check if the context is still valid
    fn check_valid(&self) -> PyResult<()> {
        if self.is_valid {
            Ok(())
        } else {
            Err(PyRuntimeError::new_err(
                "Context is no longer valid. It can only be used within the model function.",
            ))
        }
    }

    /// Create a clone with shared access to the same context
    ///
    /// # Design Rationale
    ///
    /// Enables multiple references while maintaining thread safety.
    /// Only works for owned contexts, not borrowed ones.
    pub fn clone_shared(&self) -> PyResult<Self> {
        match &self.storage {
            ContextStorage::Owned(arc) => Ok(Self {
                storage: ContextStorage::Owned(Arc::clone(arc)),
                is_valid: self.is_valid,
            }),
            ContextStorage::Borrowed(_) => Err(PyRuntimeError::new_err(
                "Cannot clone a borrowed context - it can only be used within the callback scope",
            )),
        }
    }

    /// Helper method to execute closure with mutable context access
    ///
    /// Provides safe access to the underlying context with proper synchronization.
    /// Uses `MutexExt::lock_py_attached` for better `PyO3` integration and deadlock avoidance.
    fn with_context_mut<F, R>(&self, py: Python<'_>, f: F) -> PyResult<R>
    where
        F: FnOnce(&mut RustContext) -> PyResult<R>,
    {
        self.check_valid()?;

        match &self.storage {
            ContextStorage::Owned(arc) => {
                // Use lock_py_attached to avoid deadlocks with Python runtime
                let mut ctx = arc
                    .lock_py_attached(py)
                    .map_err(|e| PyRuntimeError::new_err(format!("Context lock failed: {e}")))?;
                f(&mut ctx)
            }
            ContextStorage::Borrowed(cell) => {
                // SAFETY: We ensure exclusive access through the GIL and validity checks.
                // The pointer is guaranteed valid by the caller for the callback duration.
                unsafe {
                    let mut ptr = *cell.get();
                    let ctx = ptr.as_mut();
                    f(ctx)
                }
            }
        }
    }
}

#[pymethods]
impl PyMCMCContext {
    /// Sample from a distribution
    ///
    /// Args:
    ///     name: Address/name for this sample site
    ///     distribution: Distribution to sample from
    ///
    /// Returns:
    ///     float: Sampled value
    ///
    /// Raises:
    ///     `RuntimeError`: If context is invalid or lock acquisition fails
    ///     `TypeError`: If distribution type is not supported
    #[pyo3(text_signature = "(self, name, distribution, /)")]
    pub fn sample(&mut self, name: &str, distribution: &Bound<'_, PyAny>) -> PyResult<f64> {
        self.check_valid()?;
        Python::with_gil(|py| self.sample_context(py, name, distribution))
    }

    /// Observe a value from a distribution
    ///
    /// Args:
    ///     name: Address/name for this observation site
    ///     distribution: Distribution to observe from
    ///     value: Observed value
    ///
    /// Raises:
    ///     `RuntimeError`: If context is invalid or lock acquisition fails
    ///     `TypeError`: If distribution type is not supported
    #[pyo3(text_signature = "(self, name, distribution, value, /)")]
    pub fn observe(&mut self, name: &str, distribution: &Bound<'_, PyAny>, value: f64) -> PyResult<()> {
        self.check_valid()?;
        Python::with_gil(|py| self.observe_context(py, name, distribution, value))
    }

    /// Enter a hierarchical scope
    ///
    /// Args:
    ///     name: Name of the scope to enter
    ///
    /// Raises:
    ///     `RuntimeError`: If context is invalid or lock acquisition fails
    #[pyo3(text_signature = "(self, name, /)")]
    pub fn enter_scope(&mut self, name: &str) -> PyResult<()> {
        self.check_valid()?;
        Python::with_gil(|py| {
            self.with_context_mut(py, |ctx| {
                ctx.enter_scope(name.to_string());
                Ok(())
            })
        })
    }

    /// Exit the current scope
    ///
    /// Raises:
    ///     `RuntimeError`: If context is invalid or lock acquisition fails
    #[pyo3(text_signature = "(self, /)")]
    pub fn exit_scope(&mut self) -> PyResult<()> {
        self.check_valid()?;
        Python::with_gil(|py| {
            self.with_context_mut(py, |ctx| {
                ctx.exit_scope();
                Ok(())
            })
        })
    }

    fn __repr__(&self) -> String {
        format!("MCMCContext(thread_safe=true, valid={})", self.is_valid)
    }
}

// Private helper methods for sampling
impl PyMCMCContext {
    /// Optimized sample implementation with efficient distribution dispatch
    fn sample_context(&self, py: Python<'_>, name: &str, distribution: &Bound<'_, PyAny>) -> PyResult<f64> {
        self.with_context_mut(py, |ctx| {
            // Extract native distribution efficiently
            let native_dist = extract_native_distribution(distribution)?;

            // Sample with minimal string allocation
            match native_dist {
                NativeDistribution::Normal(dist) => ctx.sample(name.to_string(), &dist),
                NativeDistribution::Beta(dist) => ctx.sample(name.to_string(), &dist),
                NativeDistribution::Uniform(dist) => ctx.sample(name.to_string(), &dist),
                NativeDistribution::Gamma(dist) => ctx.sample(name.to_string(), &dist),
                NativeDistribution::Bernoulli(dist) => ctx.sample(name.to_string(), &dist),
                NativeDistribution::Categorical(dist) => ctx.sample(name.to_string(), &dist),
            }
            .map_err(context_error_to_pyerr)
        })
    }

    /// Optimized observe implementation with efficient distribution dispatch
    fn observe_context(&self, py: Python<'_>, name: &str, distribution: &Bound<'_, PyAny>, value: f64) -> PyResult<()> {
        self.with_context_mut(py, |ctx| {
            // Extract native distribution efficiently
            let native_dist = extract_native_distribution(distribution)?;

            // Observe with minimal string allocation
            match native_dist {
                NativeDistribution::Normal(dist) => ctx.observe(name.to_string(), &dist, value),
                NativeDistribution::Beta(dist) => ctx.observe(name.to_string(), &dist, value),
                NativeDistribution::Uniform(dist) => ctx.observe(name.to_string(), &dist, value),
                NativeDistribution::Gamma(dist) => ctx.observe(name.to_string(), &dist, value),
                NativeDistribution::Bernoulli(dist) => ctx.observe(name.to_string(), &dist, value),
                NativeDistribution::Categorical(dist) => ctx.observe(name.to_string(), &dist, value),
            }
            .map_err(context_error_to_pyerr)
        })
    }
}

/// Enum to hold different distribution types for efficient dispatch
enum NativeDistribution {
    Normal(aleator_core::distributions::Normal),
    Beta(aleator_core::distributions::Beta),
    Uniform(aleator_core::distributions::Uniform),
    Gamma(aleator_core::distributions::Gamma),
    Bernoulli(aleator_core::distributions::Bernoulli),
    Categorical(aleator_core::distributions::Categorical),
}

/// Extract native distribution from Python object efficiently
///
/// Uses early returns to minimize extraction attempts.
/// Future optimization: Use a protocol method or type registry.
fn extract_native_distribution(distribution: &Bound<'_, PyAny>) -> PyResult<NativeDistribution> {
    // Try to extract each distribution type
    // Order by expected frequency of use for better performance

    if let Ok(dist) = distribution.extract::<PyRef<PyNormal>>() {
        return Ok(NativeDistribution::Normal(*dist.native_dist()));
    }

    if let Ok(dist) = distribution.extract::<PyRef<PyUniform>>() {
        return Ok(NativeDistribution::Uniform(*dist.native_dist()));
    }

    if let Ok(dist) = distribution.extract::<PyRef<PyBeta>>() {
        return Ok(NativeDistribution::Beta(*dist.native_dist()));
    }

    if let Ok(dist) = distribution.extract::<PyRef<PyGamma>>() {
        return Ok(NativeDistribution::Gamma(*dist.native_dist()));
    }

    if let Ok(dist) = distribution.extract::<PyRef<PyBernoulli>>() {
        return Ok(NativeDistribution::Bernoulli(*dist.native_dist()));
    }

    if let Ok(dist) = distribution.extract::<PyRef<PyCategorical>>() {
        return Ok(NativeDistribution::Categorical(dist.native_dist().clone()));
    }

    // If none match, provide helpful error message
    let type_name = distribution
        .get_type()
        .qualname()
        .map_or_else(|_| "<unknown>".to_string(), |q| q.to_string());
    Err(PyTypeError::new_err(format!(
        "Expected a distribution object (Normal, Beta, Uniform, Gamma, Bernoulli, or Categorical), got {type_name}"
    )))
}
