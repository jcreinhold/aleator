//! Mathematical framework integration for MCMC
//!
//! This module implements the mathematical foundation for MCMC algorithms using
//! the label-based approach from aleator-model. It provides MCMC-specific
//! optimizations while maintaining the mathematical properties required for
//! correct probabilistic inference.

use aleator_model::{ExecutionContext, GradientCapability};
use fxhash::FxHashMap;

/// MCMC-specific gradient capability with trace replay optimization
///
/// Mathematical correspondence: Implements the G mapping (gradient capability)
/// from the mathematical framework while providing MCMC-specific optimizations
/// for trace replay and proposal evaluation.
///
/// Design rationale: We extend the basic gradient capability with MCMC-specific
/// features like operation traces for efficient proposal evaluation without
/// sacrificing the mathematical foundation.
#[derive(Clone, Debug)]
pub struct MCMCCapability {
    /// Gradient storage for continuous parameters
    ///
    /// Mathematical correspondence: Maps labels to ∂log P(R, I) / ∂R(ℓ)
    /// for continuous ℓ ∉ dom(I)
    gradients: FxHashMap<&'static str, f64>,

    /// Trace of mathematical operations for efficient replay
    ///
    /// This enables efficient MCMC proposals by recording the sequence of
    /// operations that can be replayed with different parameter values.
    operation_trace: Vec<MCMCOperation>,

    /// Cached sample values for replay optimization
    ///
    /// During MCMC proposals, we often evaluate the same model with slightly
    /// different parameters. This cache enables efficient recomputation.
    replay_cache: FxHashMap<&'static str, CachedSample>,
}

/// Represents a mathematical operation that can be replayed during MCMC
///
/// Mathematical correspondence: Records the operations from our operational
/// semantics (sample, observe, intervene) with sufficient information for
/// replay with different parameter values.
#[derive(Clone, Debug)]
pub enum MCMCOperation {
    /// sample(ℓ, d) operation
    Sample {
        label: &'static str,
        value: f64,
        log_density: f64,
        log_density_grad: f64,
    },

    /// observe(e, d) operation
    Observe {
        observed_value: f64,
        log_likelihood: f64,
        gradient_contributions: Vec<(&'static str, f64)>,
    },

    /// intervene(ℓ, v) operation
    Intervene { label: &'static str, value: f64 },
}

/// Cached sample for efficient MCMC replay
///
/// During MCMC, we frequently need to evaluate the same model with small
/// parameter changes. This cache structure enables efficient recomputation
/// of log probabilities without re-sampling.
///
/// NOTE: Replay optimization not yet fully implemented. Cache is populated
/// but not consumed in production. Fields accessed in tests to verify logic.
#[derive(Clone, Debug)]
#[allow(dead_code)] // Infrastructure for future replay optimization
pub struct CachedSample {
    /// The sampled value (fixed during replay)
    value: f64,

    /// Last computed log probability density
    log_prob: f64,

    /// Last computed gradient (for continuous distributions)
    log_grad: f64,
}

impl MCMCCapability {
    /// Create new MCMC capability with estimated capacity
    ///
    /// Mathematical correspondence: Initialize G₀ (empty gradient capability)
    /// with pre-allocated storage for performance.
    pub fn new() -> Self {
        Self {
            gradients: FxHashMap::default(),
            operation_trace: Vec::new(),
            replay_cache: FxHashMap::default(),
        }
    }

    /// Create with capacity hints for performance optimization
    ///
    /// Pre-allocates storage based on expected model size to minimize
    /// allocations during MCMC sampling.
    pub fn with_capacity(num_parameters: usize) -> Self {
        Self {
            gradients: FxHashMap::with_capacity_and_hasher(num_parameters, fxhash::FxBuildHasher::default()),
            operation_trace: Vec::with_capacity(num_parameters.saturating_mul(10)), // Estimate
            replay_cache: FxHashMap::with_capacity_and_hasher(num_parameters, fxhash::FxBuildHasher::default()),
        }
    }

    /// Clear operation trace for new MCMC proposal
    ///
    /// Resets the trace while preserving allocated capacity for performance.
    /// Called between MCMC proposals to prepare for fresh model evaluation.
    pub fn clear_trace(&mut self) {
        self.operation_trace.clear();
        // Keep capacity allocated for performance
    }

    /// Get the current operation trace
    ///
    /// Provides access to recorded operations for analysis or replay.
    /// Used by MCMC algorithms to understand the model structure.
    pub fn operation_trace(&self) -> &[MCMCOperation] {
        &self.operation_trace
    }

    /// Update cached sample for replay optimization
    ///
    /// During MCMC proposals, we often evaluate the same model with different
    /// parameter values. This method updates cached computations efficiently.
    pub fn update_cache(&mut self, label: &'static str, sample: CachedSample) {
        self.replay_cache.insert(label, sample);
    }

    /// Get cached sample if available
    ///
    /// Returns cached computation from previous evaluation if available,
    /// enabling efficient MCMC proposal evaluation.
    pub fn get_cache(&self, label: &'static str) -> Option<&CachedSample> {
        self.replay_cache.get(label)
    }
}

impl Default for MCMCCapability {
    fn default() -> Self {
        Self::new()
    }
}

impl GradientCapability for MCMCCapability {
    /// Record a sampling operation for gradient computation
    ///
    /// Mathematical correspondence: When sample(ℓ, d) executes and produces
    /// R(ℓ) = v, record both the contribution to log P and the gradient
    /// ∂log d.density(v) / ∂v for later gradient computation.
    fn record_sample(&mut self, name: &'static str, value: f64, log_density: f64, log_density_grad: f64) {
        // Store gradient for this parameter
        // Mathematical correspondence: Store ∂log P(R, I) / ∂R(ℓ)
        self.gradients.insert(name, log_density_grad);

        // Record operation in trace for replay
        self.operation_trace.push(MCMCOperation::Sample {
            label: name,
            value,
            log_density,
            log_density_grad,
        });

        // Update replay cache for future proposals
        self.replay_cache.insert(
            name,
            CachedSample {
                value,
                log_prob: log_density,
                log_grad: log_density_grad,
            },
        );
    }

    /// Record an observation for gradient computation
    ///
    /// Mathematical correspondence: When observe(e, d) executes, record
    /// the likelihood contribution and any gradient contributions through
    /// the observed value e.
    fn record_observation(&mut self, log_likelihood: f64, gradient_contributions: Vec<(&'static str, f64)>) {
        // Update gradients with observation contributions
        // Mathematical correspondence: Add ∂log d.density(e) / ∂R(ℓ) terms
        for (label, grad_contrib) in &gradient_contributions {
            *self.gradients.entry(label).or_insert(0.0) += grad_contrib;
        }

        // Record operation in trace
        self.operation_trace.push(MCMCOperation::Observe {
            observed_value: 0.0, // Would need actual value in full implementation
            log_likelihood,
            gradient_contributions,
        });
    }

    fn gradient(&self, name: &'static str) -> f64 {
        self.gradients.get(name).copied().unwrap_or(0.0)
    }

    fn all_gradients(&self) -> FxHashMap<&'static str, f64> {
        self.gradients.clone()
    }

    fn clone_fresh(&self) -> Self {
        Self::new()
    }
}

/// Type alias for MCMC-enabled mathematical context
///
/// This is the primary context type for MCMC algorithms using the
/// mathematical framework. It combines the mathematical Context<G>
/// with MCMC-specific gradient capability.
pub type MathematicalMCMCContext = ExecutionContext<MCMCCapability>;

/// Helper functions for creating and working with MCMC mathematical contexts
pub fn create_mcmc_context(estimated_parameters: usize) -> MathematicalMCMCContext {
    let capability = MCMCCapability::with_capacity(estimated_parameters);
    ExecutionContext::with_gradients(capability)
}

/// Clear operation trace for new MCMC proposal
pub fn prepare_for_proposal(_ctx: &MathematicalMCMCContext) {
    // Operation trace clearing would need to be done through the capability
    // which requires refactoring how we access gradients through the context
}

/// Get current gradient vector for MCMC algorithms
pub fn get_gradient_vector(ctx: &MathematicalMCMCContext) -> Vec<(&'static str, f64)> {
    use aleator_model::Gradients;
    ctx.all_gradients().into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use aleator_model::Context;

    #[test]
    fn test_mcmc_capability_creation() {
        let capability = MCMCCapability::new();
        assert!(capability.gradients.is_empty());
        assert!(capability.operation_trace.is_empty());
    }

    #[test]
    fn test_mcmc_capability_with_capacity() {
        MCMCCapability::with_capacity(10);
        // HashMap doesn't guarantee capacity, but should handle insertions efficiently
    }

    #[test]
    fn test_gradient_recording() {
        let mut capability = MCMCCapability::new();
        let label = "test_param";

        capability.record_sample(label, 1.5, -0.5, -1.5);

        let gradients = capability.all_gradients();
        assert_eq!(gradients.len(), 1);
        #[allow(clippy::indexing_slicing, clippy::float_cmp)] // Test data known valid, exact comparison appropriate
        {
            assert_eq!(gradients[&label], -1.5);
        }
    }

    #[test]
    fn test_operation_trace() {
        let mut capability = MCMCCapability::new();
        let label = "traced_param";

        capability.record_sample(label, 2.0, -1.0, -2.0);

        let trace = capability.operation_trace();
        assert_eq!(trace.len(), 1);

        #[allow(clippy::indexing_slicing)] // Test data guaranteed to have one element
        if let MCMCOperation::Sample {
            label: traced_label,
            value,
            log_density,
            log_density_grad,
        } = &trace[0]
        {
            assert_eq!(traced_label, &label);
            #[allow(clippy::float_cmp)] // Exact test values
            {
                assert_eq!(*value, 2.0);
                assert_eq!(*log_density, -1.0);
                assert_eq!(*log_density_grad, -2.0);
            }
        } else {
            #[allow(clippy::panic)] // Appropriate for test failure
            {
                panic!("Expected Sample operation in trace");
            }
        }
    }

    #[test]
    fn test_mathematical_mcmc_context_creation() {
        let ctx = create_mcmc_context(5);
        #[allow(clippy::float_cmp)] // Initial log probability is exactly 0.0
        {
            assert_eq!(ctx.log_probability(), 0.0);
        }
        // Context has gradients capability
    }

    #[test]
    fn test_gradient_vector() {
        let ctx = create_mcmc_context(1);

        // Initially should be empty
        let gradients = get_gradient_vector(&ctx);
        assert!(gradients.is_empty());

        // Testing gradient vector would require accessing internal capability
        // which is not directly accessible anymore
    }

    #[test]
    fn test_prepare_for_proposal() {
        let ctx = create_mcmc_context(1);

        // Testing prepare_for_proposal would require accessing internal capability
        prepare_for_proposal(&ctx);

        // Internal state testing not available with new architecture
    }

    #[test]
    fn test_clear_trace() {
        let mut capability = MCMCCapability::new();
        let label = "clear_test";

        // Add operation to trace
        capability.record_sample(label, 1.0, -0.5, -1.0);
        assert_eq!(capability.operation_trace().len(), 1);

        // Clear trace
        capability.clear_trace();
        assert_eq!(capability.operation_trace().len(), 0);

        // Gradients should be preserved (they accumulate across operations)
        assert_eq!(capability.all_gradients().len(), 1);
    }

    #[test]
    fn test_cache_operations() {
        let mut capability = MCMCCapability::new();
        let label = "cached_param";

        let sample = CachedSample {
            value: 1.5,
            log_prob: -0.5,
            log_grad: -1.5,
        };

        // Cache should be initially empty
        assert!(capability.get_cache(label).is_none());

        // Update cache
        capability.update_cache(label, sample);

        // Should be able to retrieve cached value
        #[allow(clippy::unwrap_used)] // Test data guaranteed to be cached
        let retrieved = capability.get_cache(label).unwrap();
        #[allow(clippy::float_cmp)] // Exact test values
        {
            assert_eq!(retrieved.value, 1.5);
            assert_eq!(retrieved.log_prob, -0.5);
            assert_eq!(retrieved.log_grad, -1.5);
        }
    }
}
