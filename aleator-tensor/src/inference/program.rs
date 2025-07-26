//! Program trait for probabilistic programs.

use crate::backend::ComputeBackend;
use crate::context::{Context, ContextError};

/// Trait for probabilistic programs that can be executed with a context.
///
/// This trait abstracts over different representations of probabilistic programs,
/// allowing both closures and structured program types to be used with inference algorithms.
pub trait Program<B: ComputeBackend + Clone> {
    /// The output type of the program.
    type Output;

    /// Executes the program with the given context.
    ///
    /// # Arguments
    ///
    /// * `ctx` - The execution context for sampling and observation
    ///
    /// # Returns
    ///
    /// The result of program execution.
    ///
    /// # Errors
    ///
    /// Returns an error if program execution fails.
    fn call(&self, ctx: &mut Context<B>) -> Result<Self::Output, ContextError>;
}

// Implement Program for closure types
impl<B: ComputeBackend + Clone, T, F> Program<B> for F
where
    F: Fn(&mut Context<B>) -> Result<T, ContextError>,
{
    type Output = T;

    fn call(&self, ctx: &mut Context<B>) -> Result<Self::Output, ContextError> {
        self(ctx)
    }
}
