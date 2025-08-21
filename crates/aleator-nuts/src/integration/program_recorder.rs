//! Program recording utilities using the unified `GradientContext`.
//!
//! This module provides functions to record programs into computation graphs
//! using the `GradientContext` in recording mode.

use aleator_autodiff::{GradientContext, compiler::Graph};
use aleator_core::Program;

/// Record a program to a computation graph.
///
/// # Errors
/// Returns error if program execution or graph construction fails
pub fn record_program_to_graph<P>(program: &P) -> Result<Graph, aleator_autodiff::infrastructure::errors::AutodiffError>
where
    P: Program<GradientContext>,
{
    record_program_to_graph_with_seed(program, None)
}

/// Record a program to a computation graph with a specific seed for deterministic recording.
///
/// # Errors
/// Returns error if program execution or graph construction fails
pub fn record_program_to_graph_with_seed<P>(
    program: &P,
    seed: Option<u64>,
) -> Result<Graph, aleator_autodiff::infrastructure::errors::AutodiffError>
where
    P: Program<GradientContext>,
{
    let mut ctx = GradientContext::new_recording_with_seed(seed);

    // Use the new safe record_program API.
    // This completely eliminates the need for unsafe code by using RefCell for interior mutability.
    let _result = ctx.record_program(|ctx| program.run(ctx))?;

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
) -> Result<(Graph, usize), aleator_autodiff::infrastructure::errors::AutodiffError>
where
    P: Program<GradientContext>,
{
    let graph = record_program_to_graph(program)?;
    let dimension = graph.num_parameters;
    Ok((graph, dimension))
}

// Compatibility alias
pub use record_program_to_graph as record_program_to_trace;

// Re-export GradientContext for convenience (no longer need TracingContext)
pub use aleator_autodiff::GradientContext as TracingContext;
