//! Program recording utilities using the unified GradientContext.
//!
//! This module provides functions to record programs into computation graphs
//! using the GradientContext in recording mode.

use super::super::graph::ComputationGraph;
use crate::autodiff::GradientContext;
use aleator_core::Program;

/// Record a program to a computation graph.
///
/// # Errors
/// Returns error if program execution or graph construction fails
pub fn record_program_to_graph<P>(program: &P) -> Result<ComputationGraph, crate::autodiff::error::AutodiffError>
where
    P: Program<GradientContext>,
{
    let mut ctx = GradientContext::new_recording();
    program
        .run(&mut ctx)
        .map_err(|e| crate::autodiff::error::AutodiffError::Context(e))?;
    ctx.into_graph()
}

/// Record a program with a specific dimension.
///
/// Returns the computation graph and the actual dimension found.
///
/// # Errors
/// Returns error if program execution or graph construction fails
pub fn record_program_with_dimension<P>(
    program: &P,
    _expected_dim: usize,
) -> Result<(ComputationGraph, usize), crate::autodiff::error::AutodiffError>
where
    P: Program<GradientContext>,
{
    let graph = record_program_to_graph(program)?;
    let dimension = graph.num_parameters();
    Ok((graph, dimension))
}

// Compatibility alias
pub use record_program_to_graph as record_program_to_trace;

// Re-export GradientContext for convenience (no longer need TracingContext)
pub use crate::autodiff::GradientContext as TracingContext;
