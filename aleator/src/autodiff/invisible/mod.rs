//! Invisible automatic differentiation for NUTS sampling.
//!
//! ## Design Rationale
//!
//! We chose trace-compile-execute over tape-based autodiff because NUTS evaluates
//! the same model structure thousands of times with different parameter values.
//! Runtime specialization via JIT compilation achieves 10-100x speedup over tape-based
//! approaches while maintaining mathematical correctness.
//!
//! ## Architecture Decision
//!
//! The "invisible" design means users work with f64 values, not Variable wrapper types.
//! This eliminates cognitive overhead and integrates seamlessly with existing probabilistic
//! programs. The tracing overhead is amortized across thousands of NUTS evaluations.
//!
//! ## Why Cranelift Over LLVM
//!
//! Cranelift provides fast compilation times (~microseconds) suitable for interactive
//! development, while LLVM optimization passes would add milliseconds of compilation
//! overhead that exceeds the runtime savings for typical NUTS chains.

pub mod context;
pub mod engine;
pub mod error;
pub mod ir;
pub mod memory;
pub mod safe_math;
pub mod safe_memory;
pub mod structural_signature;
pub mod trace;
pub mod transform_context;
pub mod transforms;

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
