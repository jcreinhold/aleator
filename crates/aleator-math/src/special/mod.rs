//! Special mathematical functions.
//!
//! This module provides implementations of special functions commonly used
//! in probabilistic programming and statistics.

pub mod approximations;
pub mod beta;
pub mod digamma;
pub mod gamma;
pub mod polynomials;
pub mod trigamma;

// Re-export commonly used functions at module level
pub use beta::{beta, log_beta};
pub use digamma::digamma;
pub use gamma::{gamma, log_gamma};
pub use trigamma::trigamma;
