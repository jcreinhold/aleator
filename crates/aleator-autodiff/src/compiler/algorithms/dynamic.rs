//! Dynamic dispatch for differentiation slices.
//!
//! This module provides a way to work with different differentiation slices
//! through a common interface without knowing their concrete types at compile time.

use crate::api::GradientContext;
use crate::infrastructure::errors::AutodiffError;

/// Dynamic differentiation slice that erases concrete types.
///
/// This allows us to switch between different differentiation strategies
/// at runtime without exposing their internal types.
pub trait AlgorithmSlice {
    /// Differentiate a model and compute gradients.
    ///
    /// # Errors
    ///
    /// Returns an error if differentiation fails.
    fn differentiate(&mut self, ctx: &mut GradientContext, params: &[f64]) -> Result<(f64, Vec<f64>), AutodiffError>;

    /// Get the name of this differentiation strategy.
    fn name(&self) -> &'static str;
}

/// Wrapper that adapts any `DifferentiationSlice` to `DynamicSlice`.
pub struct AlgorithmAdapter<S> {
    slice: S,
}

impl<S> AlgorithmAdapter<S> {
    /// Create a new adapter for a slice.
    pub fn new(slice: S) -> Self {
        Self { slice }
    }
}

use super::DifferentiationAlgorithm;

impl<S> AlgorithmSlice for AlgorithmAdapter<S>
where
    S: DifferentiationAlgorithm,
{
    fn differentiate(&mut self, ctx: &mut GradientContext, params: &[f64]) -> Result<(f64, Vec<f64>), AutodiffError> {
        self.slice.differentiate(ctx, params)
    }

    fn name(&self) -> &'static str {
        self.slice.name()
    }
}
