//! Gradient capability implementations.
//!
//! This module provides concrete implementations of gradient tracking for
//! the G component of the R/I/P/G mathematical framework. Different
//! implementations enable different inference strategies.

use super::traits::GradientCapability;
use fxhash::FxHashMap;

/// No-gradient implementation for gradient-free inference.
///
/// Mathematical correspondence: G ≡ ∅ (no gradients computed).
/// This is the appropriate choice for discrete models, gradient-free
/// inference algorithms (Metropolis-Hastings, SMC), or when gradient
/// computation is not needed.
///
/// Design rationale: By providing a zero-cost gradient capability that
/// does nothing, we enable the same Context trait to work seamlessly
/// with both gradient-based and gradient-free inference algorithms.
/// The type system ensures gradient methods are available but have no
/// runtime overhead when not needed.
#[derive(Clone, Debug, Default)]
pub struct NoGradients;

impl NoGradients {
    /// Create new no-gradients instance.
    ///
    /// This is a zero-cost operation that creates a capability that
    /// implements all gradient methods as no-ops returning zero.
    pub fn new() -> Self {
        Self {}
    }
}

impl GradientCapability for NoGradients {
    fn record_sample(&mut self, _name: &'static str, _value: f64, _log_density: f64, _log_density_grad: f64) {
        // No-op: We don't compute gradients, so no recording needed.
        // This zero-cost implementation ensures gradient-free algorithms
        // pay no performance penalty for gradient infrastructure.
    }

    fn record_observation(&mut self, _log_likelihood: f64, _gradient_contributions: Vec<(&'static str, f64)>) {
        // No-op: Observations don't contribute to gradients when gradients
        // are disabled. This maintains the same interface while doing nothing.
    }

    fn gradient(&self, _name: &'static str) -> f64 {
        // Return zero for all gradient queries.
        // Mathematical correspondence: G(R, I, name) = 0 for all names
        // when gradient capability is disabled.
        0.0f64
    }

    fn all_gradients(&self) -> FxHashMap<&'static str, f64> {
        // Return empty gradient vector.
        // Mathematical correspondence: G(R, I, ·) = ∅ (empty function)
        // when no gradient computation is performed.
        FxHashMap::default()
    }

    fn clone_fresh(&self) -> Self {
        // No-gradients is stateless, so cloning is trivial.
        // Fresh instance is identical to the original since no state
        // is accumulated during execution.
        Self
    }
}
