//! # Automatic Differentiation for Probabilistic Programming
//!
//! This module provides efficient reverse-mode automatic differentiation
//! optimized for NUTS sampling using a trace-compile-execute approach.
//!
//! ## Design Philosophy
//!
//! Users work with `f64` values directly, not wrapper types. Models are traced once,
//! compiled to optimized machine code, then executed thousands of times with different
//! parameter values. This achieves 10-100x speedup over tape-based approaches for NUTS.
//!
//! ## New Layered Architecture
//!
//! - **API**: User-facing distributions, values, and context (`api/`)
//! - **Compiler**: Complete compilation pipeline from graphs to machine code (`compiler/`)
//! - **Runtime**: Execution system and memory management (`runtime/`)
//! - **Integration**: Bridges to external systems like NUTS (`integration/`)
//! - **Infrastructure**: Supporting utilities like errors and debugging (`infrastructure/`)
//!
//! ## Quick Start
//!
//! ```rust,no_run
//! use aleator::autodiff::{GradientContext, InvisibleAutodiffAdapter};
//! use aleator::autodiff::api::distributions::normal;
//! use aleator_core::{ContextError, Program};
//! use aleator::nuts::LogProbabilityModel;
//! use aleator::linalg::ParameterVector;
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
//! // Create adapter for NUTS
//! let adapter = InvisibleAutodiffAdapter::new(MyModel, 1);
//! let params = ParameterVector::from_slice(&[0.5]);
//!
//! // Compute log probability and gradient
//! let (log_prob, grad) = adapter.log_prob_and_gradient(&params).unwrap();
//! println!("Log-prob: {}, Gradient: {:?}", log_prob, grad);
//! ```

// New layered architecture
pub mod api; // User-facing API
pub mod compiler; // Complete compilation pipeline
pub mod infrastructure; // Supporting utilities
pub mod integration; // External system bridges
pub mod runtime; // Execution system

// Public API exports (maintaining compatibility)
pub use api::{ExecutionMode, GradientContext, GradientEngine, Value};
pub use infrastructure::{AutodiffError, AutodiffResult};
pub use integration::nuts::{InvisibleAutodiffAdapter, NUTSAutodiffAdapter};

// Re-export commonly used items from submodules
pub use compiler::SufficientStats;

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
            use crate::autodiff::api::distributions::normal;
            let x = ctx.sample("x", &normal(0.0, 1.0))?;
            ctx.observe("y", &normal(x.clone(), 1.0), self.value)?;
            Ok(x.as_f64())
        }
    }
}
