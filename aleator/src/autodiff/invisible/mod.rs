//! Invisible automatic differentiation implementation.
//!
//! This module provides a trace-compile-execute approach to automatic differentiation
//! that is completely transparent to users. They write normal f64 code, and gradients
//! are computed efficiently through JIT compilation.

pub mod context;
pub mod engine;
pub mod error;
pub mod ir;
pub mod memory;
pub mod structural_signature;
pub mod trace;

pub mod compiler;

pub mod optimizations;

// Public API
pub use context::{ExecutionMode, GradientContext};
pub use engine::{EngineConfig, GradientEngine};
pub use error::AutodiffError;

// Test utilities
#[cfg(test)]
pub(crate) mod test_utils {
    use super::*;
    use aleator_core::{Context, ContextError, Program};

    /// A simple test program for gradient verification.
    #[allow(dead_code)]
    pub fn simple_normal_model(data: f64) -> impl Program<GradientContext> {
        move |ctx: &mut GradientContext| -> Result<f64, ContextError> {
            let mu = ctx.sample("mu", &aleator_core::distributions::normal(0.0, 1.0))?;
            ctx.observe("x", &aleator_core::distributions::normal(mu, 1.0), data)?;
            Ok(mu)
        }
    }
}
