//! Minimal gradient context for program tracing.
//!
//! This module provides a simplified `GradientContext` that only supports
//! tracing mode for capturing program structure. The actual gradient
//! computation is handled by the direct compiler system.

use std::any::TypeId;
use std::cell::RefCell;
use std::sync::Arc;

use aleator_core::{Context, ContextError, Distribution, IntoAddress};

use super::error::AutodiffError;

/// Execution mode for the gradient context.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExecutionMode {
    /// Tracing operations for compilation.
    Tracing,
}

/// Minimal gradient engine for creating contexts.
pub struct GradientEngine {
    // Minimal implementation - no complex caching needed
    // The real caching happens at the NUTS level with Arc<CompiledGradient>
}

impl GradientEngine {
    /// Create a new gradient engine.
    pub fn new() -> Self {
        Self {}
    }
}

impl Default for GradientEngine {
    fn default() -> Self {
        Self::new()
    }
}

/// A context that can trace program execution for the direct compiler.
///
/// This is a minimal implementation that only supports tracing mode.
/// The actual gradient computation is handled by the direct compiler.
pub struct GradientContext {
    /// Type ID of the program being executed.
    _program_type: TypeId,

    /// Current execution mode (always Tracing).
    pub mode: ExecutionMode,

    /// Current log probability accumulator.
    pub log_prob: f64,

    /// Thread-local RNG for sampling.
    rng: RefCell<fastrand::Rng>,

    /// Parameter counter for tracing.
    param_counter: usize,
}

impl GradientContext {
    /// Create a new gradient context for a specific program type.
    pub fn new<P: 'static>(_engine: Arc<GradientEngine>) -> Self {
        Self {
            _program_type: TypeId::of::<P>(),
            mode: ExecutionMode::Tracing,
            log_prob: 0.0,
            rng: RefCell::new(fastrand::Rng::new()),
            param_counter: 0,
        }
    }

    /// Complete tracing (no-op in minimal implementation).
    ///
    /// # Errors
    /// Returns error if tracing completion fails (currently always succeeds)
    pub fn complete_tracing(&mut self) -> Result<(), AutodiffError> {
        // Nothing to do - the actual tracing is handled by record_program_to_trace
        Ok(())
    }
}

impl Context for GradientContext {
    fn sample<A, D>(&mut self, _address: A, distribution: &D) -> Result<f64, ContextError>
    where
        A: IntoAddress,
        D: Distribution,
    {
        // Sample a value for program execution
        let value = distribution.sample(&mut self.rng.borrow_mut());

        // Add prior log probability
        let prior_log_prob = distribution.log_prob(value);
        self.log_prob += prior_log_prob;

        #[allow(clippy::arithmetic_side_effects)] // param_counter is bounded by model size
        {
            self.param_counter += 1;
        }

        Ok(value)
    }

    fn observe<A, D>(&mut self, _address: A, distribution: &D, value: f64) -> Result<(), ContextError>
    where
        A: IntoAddress,
        D: Distribution,
    {
        // Add observation log probability
        let log_prob = distribution.log_prob(value);
        self.log_prob += log_prob;

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing, clippy::arithmetic_side_effects)]
    use super::*;
    use aleator_core::distributions::normal;

    #[test]
    fn test_gradient_context_creation() {
        let engine = Arc::new(GradientEngine::new());
        let ctx: GradientContext =
            GradientContext::new::<fn(&mut GradientContext) -> Result<f64, ContextError>>(engine);

        assert_eq!(ctx.mode, ExecutionMode::Tracing);
    }

    #[test]
    fn test_context_trait_implementation() {
        let engine = Arc::new(GradientEngine::new());
        let mut ctx = GradientContext::new::<fn(&mut GradientContext) -> Result<f64, ContextError>>(engine);

        // Test sampling
        let dist = normal(0.0, 1.0);
        let value = ctx.sample("test", &dist).unwrap();
        assert!(value.is_finite());

        // Test observing
        ctx.observe("obs", &dist, 1.0).unwrap();
        assert!(ctx.log_prob.is_finite());
    }
}
