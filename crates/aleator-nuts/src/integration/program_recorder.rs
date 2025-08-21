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

    // The fundamental issue: We need to provide &mut GraphBuilder to Value::with_builder
    // while also passing &mut ctx to program.run(). Since GraphBuilder lives inside ctx,
    // this creates a borrow conflict that Rust cannot resolve.
    //
    // We use unsafe to work around this limitation. This is sound because:
    // 1. We own ctx for the entire duration
    // 2. The GraphBuilder pointer remains valid throughout program.run()
    // 3. No other code can access the GraphBuilder during this time
    // 4. We immediately restore normal ownership after the callback

    let builder_ptr = ctx.graph_builder_mut().ok_or_else(|| {
        aleator_autodiff::infrastructure::errors::AutodiffError::Compilation(
            "Graph builder not initialized in recording mode".to_string(),
        )
    })? as *mut _;

    let result = unsafe {
        // SAFETY: builder_ptr points to ctx.graph_builder which remains valid
        // for the entire duration of program.run() since we own ctx
        aleator_autodiff::api::values::Value::with_builder(&mut *builder_ptr, || program.run(&mut ctx))
    };

    result.map_err(aleator_autodiff::infrastructure::errors::AutodiffError::Context)?;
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
