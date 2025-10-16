//! Mathematical utilities and algorithms.
//!
//! This module provides mathematical capabilities like special functions
//! and sampling algorithms. It's a self-contained capability with no
//! dependencies on other aleator-core modules.

pub mod approximations;
pub mod special_functions;
pub mod ziggurat;

// Re-export special functions for convenience
pub use special_functions::{digamma, log_beta, log_gamma, trigamma};

// Re-export fast approximations for performance-critical code
pub use approximations::{fast_cos, fast_exp, fast_log, fast_pow, fast_sigmoid, fast_sin, fast_tanh};

// Re-export ziggurat tables for distribution implementations
pub use ziggurat::{ZIG_EXP_F, ZIG_EXP_R, ZIG_EXP_X, ZIG_NORM_F, ZIG_NORM_R, ZIG_NORM_X};
