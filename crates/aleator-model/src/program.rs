//! Program abstraction for probabilistic programming.
//!
//! This module defines the Program trait that represents executable
//! probabilistic programs in the mathematical framework.

use crate::ContextError;
use crate::context::Context;
use num_traits::Float;

/// Trait for probabilistic programs
///
/// Mathematical correspondence: Represents a probabilistic program that can be
/// executed within a Context to produce a result of type Output.
///
/// The program has access to the full mathematical framework (R, I, P, G)
/// through the context and can use sample/observe/intervene operations.
///
/// Design rationale: The Float type parameter allows programs to create
/// distributions with the correct numeric type (f32, f64) at compile time.
/// This follows Rust idioms like Iterator<Item = T> where the type parameter
/// is fundamental to the abstraction.
pub trait Program<F = f64>
where
    F: Float + Send + Sync + 'static,
{
    /// The output type of the program
    type Output;

    /// Execute the program within the given context
    ///
    /// Mathematical correspondence: Execute the program using the context
    /// σ = (R, I, P, G) and produce output while potentially modifying
    /// the context state through interior mutability.
    ///
    /// The context must use the same Float type as the program to ensure
    /// type consistency when creating and using distributions.
    ///
    /// # Errors
    /// Returns error if program execution fails due to randomness persistence
    /// violations, distribution parameter errors, or gradient computation issues
    fn run<C>(&self, ctx: &mut C) -> Result<Self::Output, ContextError>
    where
        C: Context<Float = F>;
}

// Note: Implementation for closure-based programs is complex due to
// Context trait having generic methods (not dyn-compatible).
// For now, users can implement Program directly for their model structs.
// Future work: Consider splitting Context into dyn-compatible base trait.
