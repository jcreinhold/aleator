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
//! # Module Organization
//!
//! - **`functions`**: Mathematical functions missing from std (sigmoid)
//! - **`special`**: Statistical special functions (gamma, beta, digamma)
//! - **`autodiff`**: Jacobian-aware transforms for gradient computation
//! - **`linalg`**: Linear algebra operations (vectors, matrices, Cholesky)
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
#![cfg_attr(not(feature = "std"), no_std)]

pub mod autodiff;
pub mod functions;
pub mod linalg;
pub mod special;

// Re-export commonly used items at crate root
pub use functions::sigmoid;
pub use special::{beta, digamma, gamma, log_beta, log_gamma, trigamma};

// Fast approximations (trading accuracy for speed)
pub use special::approximations as fast;
