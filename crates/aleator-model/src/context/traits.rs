//! Core trait definitions for the R/I/P/G mathematical framework.
//!
//! This module defines the fundamental abstractions that enable probabilistic
//! programming with counterfactual inference. Each trait corresponds to a
//! specific mathematical concept from the semantic requirements.

use crate::ContextError;
use aleator_distributions::Distribution;
use fxhash::FxHashMap;
use num_traits::Float;

/// Context trait for probabilistic programming with float-constrained values.
///
/// Mathematical correspondence: Implements the R/I/P/G framework where:
/// - R: Name → Float (persistent randomness mapping)
/// - I: Name ⇀ Float (intervention mapping - partial function)  
/// - P: (R, I) → ℝ (probability density function)
/// - G: (R, I, Name) → ℝ (gradient mapping - optional)
///
/// Design rationale: By constraining all values to float types, we eliminate
/// the complexity of type erasure while maintaining full mathematical
/// expressiveness. Even discrete outcomes (0.0/1.0 for boolean, indices
/// as floats for categorical) work naturally with float operations.
pub trait Context {
    /// Float type for all values (f32, f64, etc.)
    type Float: Float + Send + Sync + 'static;

    /// Sample from distribution with automatic addressing.
    ///
    /// Mathematical correspondence: Basic sample operation from R mapping.
    /// Uses address-based replay for performance in MCMC trace execution.
    ///
    /// This is the fundamental operation for drawing values from probability
    /// distributions. The implementation handles persistence automatically
    /// through the address system.
    ///
    /// # Errors
    /// Returns [`ContextError`] if distribution parameters are invalid or
    /// sampling fails due to numerical issues.
    fn sample<D>(&mut self, distribution: &D) -> Result<Self::Float, ContextError>
    where
        D: Distribution<Value = Self::Float>;

    /// Sample with explicit semantic name.
    ///
    /// Mathematical correspondence: Implements sample(name, d) from the
    /// operational semantics. This enables the full R/I/P/G framework
    /// by providing semantic identity for counterfactual operations.
    ///
    /// Design rationale: Named sampling bridges the gap between mathematical
    /// operations (which need semantic identity) and performance operations
    /// (which use address-based replay). Macros automatically generate names.
    ///
    /// # Errors
    /// Returns [`ContextError`] if distribution parameters are invalid,
    /// randomness persistence is violated, or sampling fails.
    fn sample_named<D>(&mut self, name: &'static str, distribution: &D) -> Result<Self::Float, ContextError>
    where
        D: Distribution<Value = Self::Float>;

    /// Observe value from distribution.
    ///
    /// Mathematical correspondence: Implements observe(e, d) from operational
    /// semantics. Conditions the execution on evidence by adding log likelihood
    /// to the probability accumulator.
    ///
    /// This is how external data enters probabilistic programs - by constraining
    /// the joint probability distribution through likelihood terms.
    ///
    /// # Errors
    /// Returns [`ContextError`] if distribution parameters are invalid or
    /// likelihood computation fails due to numerical issues.
    fn observe<D>(&mut self, distribution: &D, value: Self::Float) -> Result<(), ContextError>
    where
        D: Distribution<Value = Self::Float>;

    /// Add custom log probability factor.
    ///
    /// For potentials not expressible as standard distributions. Enables
    /// modeling of constraints, custom priors, and non-standard likelihood
    /// terms that arise in specialized applications.
    ///
    /// # Errors
    /// Returns [`ContextError`] if the log probability factor is invalid
    /// (e.g., NaN or would cause numerical instability).
    fn factor(&mut self, log_prob: Self::Float) -> Result<(), ContextError>;

    /// Get accumulated log probability.
    ///
    /// Mathematical correspondence: Current value of P(R, I) from the
    /// mathematical framework. This represents the probability density
    /// of all sampling and observation operations performed so far.
    fn log_probability(&self) -> Self::Float;
}

/// Abstract gradient computation capability.
///
/// Mathematical correspondence: Represents the ability to compute
/// G(R, I, name) = ∂log P(R, I) / ∂R(name) from the semantic requirements.
///
/// Design rationale: Gradients are abstracted as a trait because there are
/// multiple valid implementation strategies (tape-based, dual numbers,
/// symbolic differentiation). This allows choosing the appropriate strategy
/// without affecting core semantics.
pub trait GradientCapability<F>: Clone
where
    F: Float + Send + Sync + 'static,
{
    /// Record sampling operation for gradient computation.
    ///
    /// Mathematical correspondence: When R(name) ~ d, record the information
    /// needed to compute ∂log P(R, I) / ∂R(name) via the chain rule.
    ///
    /// Parameters:
    /// - `name`: Semantic identifier for the random variable
    /// - `value`: Sampled value R(name)  
    /// - `log_density`: log d.density(value) contribution to P
    /// - `log_density_grad`: ∂log d.density(value) / ∂value for chain rule
    fn record_sample(&mut self, name: &'static str, value: F, log_density: F, log_density_grad: F);

    /// Record observation for gradient computation.
    ///
    /// Mathematical correspondence: When observe(e, d), record contribution
    /// to gradient through the likelihood term. More complex than sampling
    /// because observed values may depend on multiple random variables.
    fn record_observation(&mut self, log_likelihood: F, gradient_contributions: Vec<(&'static str, F)>);

    /// Compute gradient for specific parameter.
    ///
    /// Mathematical correspondence: Evaluate G(R, I, name).
    /// Returns zero if name ∉ dom(R), name ∈ dom(I), or R(name) is discrete.
    fn gradient(&self, name: &'static str) -> F;

    /// Get all non-zero gradients.
    ///
    /// Mathematical correspondence: Evaluate G(R, I, name) for all
    /// name ∈ dom(R). Returns the gradient vector needed for algorithms
    /// like Hamiltonian Monte Carlo.
    fn all_gradients(&self) -> FxHashMap<&'static str, F>;

    /// Create fresh instance for counterfactuals.
    ///
    /// Gradient tracking must be reset when forking contexts for
    /// counterfactual queries to avoid mixing gradient information
    /// from different worlds.
    #[must_use]
    fn clone_fresh(&self) -> Self;
}
