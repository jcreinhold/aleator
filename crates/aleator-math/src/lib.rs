//! Mathematical operations for Aleator probabilistic programming.
//!
//! This crate provides mathematical functionality not available in the standard
//! library, including special functions, fast approximations, linear algebra,
//! and automatic differentiation support.
//!
//! # Design Philosophy
//!
//! - **No trivial wrappers**: Use `x.exp()` not `aleator_math::exp(x)`
//! - **Clear purpose**: Module names communicate intent immediately
//! - **Deep modules**: Simple interfaces hiding powerful implementations
//! - **Transparent optimization**: SIMD happens automatically where beneficial
//!
//! # Public API
//!
//! - **Types**: `ParameterVector`, `CovarianceMatrix` for linear algebra
//! - **Functions**: Mathematical functions missing from std (sigmoid)
//! - **Special functions**: Statistical special functions (gamma, beta, digamma)
//! - **Autodiff**: Jacobian-aware transforms for gradient computation
//!
//! # SIMD Optimizations
//!
//! SIMD optimizations are available behind the `simd` feature flag. When enabled,
//! slice operations will automatically use platform-specific SIMD instructions.
//! The API remains unchanged - SIMD is an implementation detail.
//!
//! ```toml
//! aleator-math = { version = "0.1", features = ["simd"] }
//! ```

#![allow(clippy::arithmetic_side_effects)] // Math functions require arithmetic and the code is unreadable otherwise
#![allow(clippy::indexing_slicing)] // Linear algebra operations require indexing and slicing and is unreadable otherwise

pub mod autodiff;
pub mod functions;
mod linalg; // Now private - use re-exports or perf module for access
pub mod special;

// Re-export linear algebra types at crate root
pub use linalg::cholesky_factor::{CholeskyFactor, CholeskyWorkspace};
pub use linalg::error::LinalgError;
pub use linalg::matrix::{CovarianceMatrix, packed_index};
pub use linalg::vector::{ParameterVector, ParameterVectorView};

// Re-export commonly used functions at crate root
pub use functions::sigmoid;
pub use special::{beta, digamma, gamma, log_beta, log_gamma, trigamma};

// Fast approximations (trading accuracy for speed)
pub use special::approximations as fast;

/// Performance-critical APIs for algorithm implementations.
///
/// # Warning
///
/// These APIs trade safety and simplicity for performance. Only use these if:
/// 1. You've profiled and found a bottleneck
/// 2. You understand the implementation details
/// 3. The simpler APIs are insufficient
///
/// Most users should use the main API instead.
///
/// # Example
///
/// The NUTS algorithm uses Workspace to avoid allocations that would otherwise
/// consume 72% of runtime. This is a legitimate use of the performance API:
///
/// ```ignore
/// use aleator_math::perf::Workspace;
///
/// // Acquire thread-local workspace to avoid allocation
/// let mut workspace = Workspace::acquire(dim);
/// // Use workspace for matrix solve operations...
/// ```
pub mod perf {
    // Re-export Workspace for algorithms that need allocation-free operations
    pub use crate::linalg::workspace::Workspace;

    // Re-export packed_index for algorithms working with packed matrix storage
    pub use crate::linalg::matrix::packed_index;
}
