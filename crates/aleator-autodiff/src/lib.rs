//! # Aleator Autodiff: High-Performance Automatic Differentiation
//!
//! This crate provides efficient reverse-mode automatic differentiation
//! optimized for NUTS sampling using a trace-compile-execute approach.
//!
//! ## Why This Design?
//!
//! We chose trace-compile-execute over traditional tape-based autodiff because:
//! - **Performance**: Models are traced once, compiled to optimized machine code, then executed
//!   thousands of times with different parameter values. This achieves 10-100x speedup.
//! - **Simplicity**: Users work with `f64` values directly, not wrapper types
//! - **NUTS-optimized**: Designed specifically for gradient-based MCMC sampling patterns
//!
//! ## New Layered Architecture
//!
//! - **API**: User-facing distributions, values, and context (`api/`)
//! - **Compiler**: Complete compilation pipeline from graphs to machine code (`compiler/`)
//! - **Runtime**: Execution system and memory management (`runtime/`)
//! - **Integration**: Moved to respective modules (e.g., NUTS in `aleator::nuts::integration`)
//! - **Infrastructure**: Supporting utilities like errors and debugging (`infrastructure/`)
//!
//! ## Quick Start
//!
//! ```rust,ignore
//! use aleator_autodiff::{GradientContext, api::distributions::normal};
//! use aleator_core::{ContextError, Program};
//! use aleator_linalg::ParameterVector;
//!
//! // Define a probability model as a Program
//! #[derive(Clone)]
//! struct MyModel;
//!
//! impl Program<GradientContext> for MyModel {
//!     type Output = f64;
//!
//!     fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
//!         let mu = ctx.sample("mu", &normal(0.0, 1.0))?;
//!         ctx.observe("x", &normal(mu.clone(), 1.0), 2.0)?;
//!         Ok(mu.as_f64())
//!     }
//! }
//!
//! // Use with NUTS sampler (integration handled by aleator-nuts crate)
//! // See aleator-nuts documentation for complete NUTS integration examples
//! ```
//!
// Clippy configuration for autodiff crate
#![warn(
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::missing_safety_doc,
    clippy::undocumented_unsafe_blocks
)]
// Allow specific patterns that are safe in our context
#![allow(
    clippy::must_use_candidate,  // Not all functions need #[must_use]
    clippy::module_name_repetitions,  // Module names like GraphBuilder in graph module are fine
    clippy::cast_possible_truncation,  // We handle numeric conversions carefully
    clippy::cast_sign_loss,  // Sign conversions are intentional
    clippy::significant_drop_tightening,  // RwLock guards are managed correctly
    clippy::unused_self,  // Some trait implementations don't need self
    clippy::cast_precision_loss,  // Float conversions are intentional
    clippy::missing_const_for_fn,  // Const fn is not always possible/beneficial
    clippy::return_self_not_must_use,  // Builder pattern methods don't need must_use
    clippy::arithmetic_side_effects,  // Mathematical operations are core to autodiff
    clippy::indexing_slicing,  // Array bounds are checked at distribution construction time
    clippy::unwrap_used,  // Some unwraps are on infallible operations (will fix critical ones)
    clippy::expect_used,  // Expect with messages is preferred over unwrap
    clippy::panic,  // Panics in Value types indicate programming errors (mixing modes)
    clippy::float_cmp,  // Exact float comparisons are intentional in some cases
)]

// Internal modules - not exposed to users
mod compilation;
mod execution;
mod infrastructure;
mod jit;

// Public API module
pub mod api;

// Core public types users need
pub use api::{AutodiffError, CompilerConfig, ComputationResult, GradientComputer, GradientContext, TrackedValue};

// Sufficient statistics for batch operations
pub use infrastructure::stats::sufficient_stats::SufficientStats;

// Distribution types and factory functions from api module
pub use api::distributions::{
    // Discrete distributions
    Bernoulli,
    // Continuous distributions
    Beta,
    Binomial,
    Categorical,
    Cauchy,
    ChiSquare,
    DiscreteUniform,
    Exponential,
    FDistribution,
    Gamma,
    Geometric,
    HalfCauchy,
    InverseGamma,
    Laplace,
    Logistic,
    Lognormal,
    NegativeBinomial,
    Normal,
    StudentT,
    Uniform,
    Weibull,
    // Factory functions
    bernoulli,
    beta,
    binomial,
    categorical,
    cauchy,
    chi_square,
    discrete_uniform,
    exponential,
    f_distribution,
    fair_coin,
    gamma,
    geometric,
    half_cauchy,
    inverse_gamma,
    laplace,
    logistic,
    lognormal,
    negative_binomial,
    normal,
    student_t,
    uniform,
    uniform_categorical,
    weibull,
};

// Test utilities
#[cfg(test)]
pub(crate) mod test_utils {
    use super::*;
    use aleator_core::{ContextError, Program};

    /// A simple test program for gradient verification.
    #[allow(dead_code)]
    pub struct SimpleProgram {
        pub value: f64,
    }

    impl Program<GradientContext> for SimpleProgram {
        type Output = f64;

        fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
            use crate::api::distributions::normal;
            let x = ctx.sample("x", &normal(0.0, 1.0))?;
            ctx.observe("y", &normal(x, 1.0), self.value)?;
            Ok(x.as_f64())
        }
    }
}
