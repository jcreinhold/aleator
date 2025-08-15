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
//! ## Architecture
//!
//! - **User API**: `GradientContext` and `GradientEngine` provide the main interface
//! - **Compilation**: JIT compilation via Cranelift for fast machine code generation
//! - **Memory**: Efficient pooling to minimize allocation overhead
//! - **Optimizations**: CSE, operation fusion, and SIMD vectorization
//! - **Transforms**: Automatic handling of constrained parameter spaces
//! - **Safety**: Robust handling of edge cases in mathematical operations
//!
//! ## Quick Start
//!
//! ```rust,no_run
//! use aleator::autodiff::{GradientContext, InvisibleAutodiffAdapter};
//! use aleator::autodiff::distributions::normal;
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

// Core modules
pub mod context;
pub mod debug;
pub mod distributions; // Value-based distributions for autodiff
pub mod error;
pub mod graph; // Computation graph compiler system
pub mod memory; // High-performance memory pooling
pub mod nuts_adapter;
pub mod value; // Value wrapper for expression-level autodiff

// Public API exports
pub use context::{ExecutionMode, GradientContext, GradientEngine};
pub use error::{AutodiffError, AutodiffResult};
pub use nuts_adapter::{InvisibleAutodiffAdapter, NUTSAutodiffAdapter};

// Re-export commonly used items from submodules
// Transform exports moved to crate::transforms for unified system
pub use graph::SufficientStats;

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
            use crate::autodiff::distributions::normal;
            let x = ctx.sample("x", &normal(0.0, 1.0))?;
            ctx.observe("y", &normal(x.clone(), 1.0), self.value)?;
            Ok(x.as_f64())
        }
    }
}
