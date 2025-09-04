//! Extension traits for optional capabilities.
//!
//! This module defines extension traits that provide additional functionality
//! beyond the core Context trait. These correspond to advanced features
//! from the semantic requirements that are not needed by all users.

use fxhash::FxHashMap;
use num_traits::Float;

/// Extension trait for Pearl's do-operator and counterfactual inference.
///
/// Mathematical correspondence: Provides access to interventions mapping I
/// and implements Property 5 (Counterfactual Consistency) from the semantic
/// requirements.
///
/// Design rationale: Separated as an extension trait because not all
/// probabilistic programs need counterfactual reasoning. Forward sampling
/// and basic MCMC can work with just the core Context trait, while causal
/// inference applications require these additional capabilities.
pub trait Interventional<F>
where
    F: Float + Send + Sync + 'static,
{
    /// Apply intervention: I(name) = value.
    ///
    /// Mathematical correspondence: Pearl's do-operator do(name = value).
    /// This forces the named variable to take the specified value regardless
    /// of its natural distribution, enabling counterfactual queries.
    ///
    /// Design rationale: Interventions are the mechanism by which we create
    /// counterfactual worlds. By setting I(name) = value, subsequent calls
    /// to `sample_named(name`, _) will return value instead of sampling.
    fn intervene(&mut self, name: &'static str, value: F);

    /// Create counterfactual context preserving R, resetting I and P.
    ///
    /// Mathematical correspondence: Implements Property 5 (Counterfactual
    /// Consistency). Creates context with σ' = (R, ∅, 0, G₀) where R is
    /// preserved from the original context.
    ///
    /// This is the core operation for the three-step counterfactual process:
    /// 1. Abduction: Use current context to constrain R
    /// 2. Action: Fork and apply interventions  
    /// 3. Prediction: Execute query in counterfactual context
    #[must_use]
    fn fork_counterfactual(&self) -> Self;

    /// Check if parameter is currently intervened.
    ///
    /// Mathematical correspondence: name ∈ dom(I).
    /// Useful for debugging and understanding the current state of
    /// interventions during counterfactual reasoning.
    fn is_intervened(&self, name: &'static str) -> bool;

    /// Remove specific intervention.
    ///
    /// Mathematical correspondence: I' = I \ {name}.
    /// Returns the named variable to its natural distribution by
    /// removing the forced value constraint.
    fn remove_intervention(&mut self, name: &'static str);

    /// Clear all interventions.
    ///
    /// Mathematical correspondence: I' = ∅ (return to factual world).
    /// Removes all do-operator applications, returning to natural execution.
    fn clear_interventions(&mut self);
}

/// Extension trait for gradient access.
///
/// Mathematical correspondence: Provides access to G(R, I, name) computations
/// from the semantic requirements.
///
/// Design rationale: Separated as an extension trait because gradients are
/// only needed by specific inference algorithms (NUTS, variational inference).
/// Discrete models and gradient-free algorithms don't need gradient access,
/// so this avoids cluttering the core Context interface.
pub trait Gradients<F>
where
    F: Float + Send + Sync + 'static,
{
    /// Get gradient for specific parameter.
    ///
    /// Mathematical correspondence: Evaluate G(R, I, name).
    /// Returns ∂log P(R, I) / ∂R(name) if name corresponds to a continuous
    /// random variable that hasn't been intervened upon.
    ///
    /// Returns zero if:
    /// - name ∉ dom(R) (never sampled)
    /// - name ∈ dom(I) (intervened, gradient is zero)  
    /// - R(name) is discrete (gradient undefined)
    /// - Gradient capability is disabled
    fn gradient(&self, name: &'static str) -> F;

    /// Get all non-zero gradients.
    ///
    /// Mathematical correspondence: Evaluate G(R, I, name) for all names
    /// in the domain of R where gradients are well-defined and non-zero.
    ///
    /// This returns the gradient vector needed for algorithms like
    /// Hamiltonian Monte Carlo that require the full gradient of the
    /// log probability with respect to all continuous parameters.
    fn all_gradients(&self) -> FxHashMap<&'static str, F>;
}
