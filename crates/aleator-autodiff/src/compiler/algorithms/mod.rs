//! Algorithms for automatic differentiation.
//!
//! Each algorithm represents a complete, self-contained differentiation strategy
//! from model definition to gradient computation. This architecture makes it
//! immediately obvious how each differentiation method works end-to-end.
//!
//! # Available algorithms
//!
//! - **Reverse Mode**: Primary strategy for NUTS, optimal for many-to-one mappings
//! - **Forward Mode**: Optimal for one-to-many mappings (few inputs, many outputs)
//! - **Tape Based**: Simple fallback for debugging and gradient checking
//! - **Symbolic**: Analytical differentiation where possible
//!
//! # Design Principles
//!
//! 1. **Self-Contained**: Each slice contains its complete pipeline
//! 2. **Independent**: Slices can be developed and tested in isolation
//! 3. **Obvious**: The purpose and flow of each slice is immediately clear
//! 4. **Extensible**: New differentiation strategies can be added as new slices

pub mod dynamic;
pub mod forward_mode;
pub mod reverse_mode;
pub mod selector;
pub mod symbolic;
pub mod tape_based;

#[cfg(test)]
mod tests;

use crate::api::GradientContext;
use crate::infrastructure::errors::AutodiffError;

/// Result type for differentiation operations.
pub type DiffResult<T> = Result<T, AutodiffError>;

/// Configuration for a differentiation slice.
pub trait AlgorithmConfig: Clone + Default {
    /// Validate the configuration.
    ///
    /// # Errors
    ///
    /// Returns a string describing any validation errors.
    fn validate(&self) -> Result<(), String>;
}

/// A differentiation slice represents a complete autodiff strategy.
///
/// Each slice encapsulates:
/// - Tracing/recording the computational graph
/// - Compiling to efficient representation
/// - Executing to compute gradients
pub trait DifferentiationAlgorithm {
    /// Configuration type for this slice.
    type Config: AlgorithmConfig;

    /// Intermediate representation used by this slice.
    type Trace;

    /// Compiled function representation.
    type Compiled;

    /// Create a new instance of this slice.
    fn new(config: Self::Config) -> Self;

    /// Trace a model execution to capture the computation.
    ///
    /// # Errors
    /// Returns error if tracing fails or model execution errors.
    fn trace(&mut self, ctx: &mut GradientContext) -> DiffResult<Self::Trace>;

    /// Compile the trace into an efficient representation.
    ///
    /// # Errors
    /// Returns error if compilation fails.
    fn compile(&mut self, trace: Self::Trace) -> DiffResult<Self::Compiled>;

    /// Execute the compiled function to compute gradients.
    ///
    /// Returns `(log_probability, gradients)`.
    ///
    /// # Errors
    ///
    /// Returns error if execution fails or parameters are invalid.
    fn execute(&self, compiled: &Self::Compiled, params: &[f64]) -> DiffResult<(f64, Vec<f64>)>;

    /// Complete differentiation pipeline from context to gradients.
    ///
    /// This is a convenience method that chains trace → compile → execute.
    ///
    /// # Errors
    /// Returns error if any stage fails.
    fn differentiate(&mut self, ctx: &mut GradientContext, params: &[f64]) -> DiffResult<(f64, Vec<f64>)> {
        let trace = self.trace(ctx)?;
        let compiled = self.compile(trace)?;
        self.execute(&compiled, params)
    }

    /// Get the name of this differentiation strategy.
    fn name(&self) -> &'static str;

    /// Check if this slice supports a given model type.
    fn supports_model(&self, model_complexity: ModelComplexity) -> bool;
}

/// Model complexity hints for slice selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelComplexity {
    /// Simple models with direct parameter-to-output mappings.
    Simple,
    /// Models with moderate branching and intermediate computations.
    Moderate,
    /// Complex models with heavy branching, loops, or recursive structures.
    Complex,
    /// Models requiring symbolic manipulation (closed-form derivatives).
    Symbolic,
}

/// Strategy selector for choosing the best differentiation slice.
pub struct AlgorithmSelector {
    /// Available slices in priority order.
    slices: Vec<Box<dyn AlgorithmMetadata>>,
}

/// Metadata about a differentiation slice for selection.
pub trait AlgorithmMetadata {
    /// Get the name of this slice.
    fn name(&self) -> &'static str;

    /// Check if this slice can handle the given complexity.
    fn supports(&self, complexity: ModelComplexity) -> bool;

    /// Get the relative performance score (higher is better).
    fn performance_score(&self, complexity: ModelComplexity) -> u32;

    /// Check if this slice is currently available.
    fn is_available(&self) -> bool;
}

impl AlgorithmSelector {
    /// Create a new slice selector with default strategies.
    pub fn new() -> Self {
        Self {
            slices: vec![
                // Slices will be registered here as they're implemented
            ],
        }
    }

    /// Select the best slice for a given model complexity.
    pub fn select(&self, complexity: ModelComplexity) -> Option<&dyn AlgorithmMetadata> {
        self.slices
            .iter()
            .filter(|s| s.is_available() && s.supports(complexity))
            .max_by_key(|s| s.performance_score(complexity))
            .map(std::convert::AsRef::as_ref)
    }
}

impl Default for AlgorithmSelector {
    fn default() -> Self {
        Self::new()
    }
}

// TODO: Implement fallback chain once we have concrete slice implementations
// The fallback chain will allow graceful degradation between differentiation strategies
