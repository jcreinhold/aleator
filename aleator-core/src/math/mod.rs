//! Mathematical utilities and algorithms.
//!
//! This module provides mathematical capabilities like special functions
//! and sampling algorithms. It's a self-contained capability with no
//! dependencies on other aleator-core modules.

pub mod ziggurat;

// Re-export ziggurat tables for distribution implementations
pub use ziggurat::{ZIG_EXP_F, ZIG_EXP_R, ZIG_EXP_X, ZIG_NORM_F, ZIG_NORM_R, ZIG_NORM_X};
