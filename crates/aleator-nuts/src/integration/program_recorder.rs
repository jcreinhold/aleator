//! Program recording utilities using the unified `GradientContext`.
//!
//! This module provides a compatibility layer for existing code that used
//! separate recording functions. With the deep interface design, these
//! functions are no longer needed as `GradientComputer` handles everything internally.

use aleator_autodiff::{CompilerConfig, GradientComputer, GradientContext};
use aleator_model::Program;

/// Compatibility function for determining program dimension.
///
/// With the deep interface, this creates a temporary `GradientComputer` to get the dimension.
///
/// # Errors
/// Returns error if the program cannot be compiled
pub fn record_program_with_dimension<P>(
    program: &P,
    expected_dim: usize,
) -> Result<((), usize), aleator_autodiff::AutodiffError>
where
    P: Program<GradientContext>,
{
    // Create a temporary gradient computer to determine dimension
    let computer = GradientComputer::new(program, expected_dim, CompilerConfig::balanced())?;
    let dimension = computer.dimension();
    Ok(((), dimension))
}

// Re-export GradientContext for convenience (no longer need TracingContext)
pub use aleator_autodiff::GradientContext as TracingContext;
