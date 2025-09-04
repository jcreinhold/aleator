//! Execution context implementation.
//!
//! This module provides the concrete implementation of the Context trait
//! that maintains the complete R/I/P/G state during program execution.

use super::{
    extensions::{Gradients, Interventional},
    gradient::NoGradients,
    storage::{Interventions, Randomness},
    traits::{Context, GradientCapability},
};
use crate::ContextError;
use aleator_address::{AddressCounter, SiteType};
use aleator_distributions::Distribution;
use fxhash::FxHashMap;
use num_traits::Float;

/// Standard f64-based context without gradients for common use cases.
///
/// This type alias provides a convenient way to create contexts for
/// MCMC, SMC, and forward sampling that don't require gradient computation.
pub type StandardContext = ExecutionContext<f64, NoGradients<f64>>;

/// Compact f32-based context for memory-constrained environments.
///
/// Useful for applications where memory usage is critical and the
/// reduced precision of f32 is acceptable for the specific use case.
pub type CompactContext = ExecutionContext<f32, NoGradients<f32>>;

/// Execution context implementing the complete R/I/P/G mathematical framework.
///
/// Mathematical correspondence: Represents the execution state σ = (R, I, P, G)
/// from the operational semantics where:
/// - R: Persistent randomness (implemented via Randomness<F>)
/// - I: Interventions (implemented via Interventions<F>)
/// - P: Accumulated log probability (stored as F)
/// - G: Gradient capability (generic parameter G)
///
/// Design rationale: This is the "batteries included" context that provides
/// all capabilities needed for sophisticated probabilistic programming.
/// The generic parameters allow specialization for different float types
/// and gradient strategies while maintaining a unified interface.
pub struct ExecutionContext<F, G>
where
    F: Float + Send + Sync + 'static,
    G: GradientCapability<F>,
{
    /// R: Persistent randomness mapping (Name → Float via Address)
    ///
    /// Implements Property 1 (Randomness Persistence) by maintaining
    /// stable mappings from semantic names to sampled values throughout
    /// the execution context lifetime.
    randomness: Randomness<F>,

    /// I: Interventions mapping (Name ⇀ Float)
    ///
    /// Implements Property 2 (Intervention Priority) by overriding
    /// natural randomness with forced values from Pearl's do-operator.
    interventions: Interventions<F>,

    /// P: Accumulated log probability
    ///
    /// Implements Property 3 (Probability Factorization) by accumulating
    /// log densities from sampling operations and log likelihoods from
    /// observations. Uses log space for numerical stability.
    log_prob: F,

    /// G: Optional gradient capability
    ///
    /// Implements Property 4 (Gradient Computability) when present.
    /// The Option allows gradient-free contexts to avoid overhead.
    gradients: Option<G>,

    /// Address counter for deterministic execution replay
    ///
    /// Provides the address-based performance optimization that enables
    /// efficient MCMC trace replay while maintaining semantic correctness.
    address_counter: AddressCounter,

    /// Random number generator for sampling
    ///
    /// Provides the source of randomness for fresh sampling operations.
    /// Uses fastrand for performance in high-frequency sampling scenarios.
    rng: fastrand::Rng,
}

impl<F, G> ExecutionContext<F, G>
where
    F: Float + Send + Sync + 'static,
    G: GradientCapability<F>,
{
    /// Create context with explicit gradient capability.
    ///
    /// Mathematical correspondence: σ₀ = (∅, ∅, 0, G) where G is the
    /// provided gradient capability.
    ///
    /// Use this when you need gradient-based inference algorithms like
    /// NUTS or variational methods that require gradient computation.
    pub fn with_gradients(gradient_capability: G) -> Self {
        Self {
            randomness: Randomness::new(),
            interventions: Interventions::new(),
            log_prob: F::zero(),
            gradients: Some(gradient_capability),
            address_counter: AddressCounter::new(),
            rng: fastrand::Rng::new(),
        }
    }

    /// Create gradient-free context.
    ///
    /// Mathematical correspondence: σ₀ = (∅, ∅, 0, ∅) with no gradient
    /// computation capability.
    ///
    /// This is the most efficient option for discrete models and algorithms
    /// that don't need gradients (Metropolis-Hastings, SMC, forward sampling).
    pub fn no_gradients() -> ExecutionContext<F, NoGradients<F>> {
        ExecutionContext {
            randomness: Randomness::new(),
            interventions: Interventions::new(),
            log_prob: F::zero(),
            gradients: None,
            address_counter: AddressCounter::new(),
            rng: fastrand::Rng::new(),
        }
    }

    /// Create gradient-free context with a specific seed for reproducibility.
    ///
    /// Mathematical correspondence: σ₀ = (∅, ∅, 0, ∅) with deterministic
    /// random number generation.
    ///
    /// This is useful for reproducible forward sampling, testing, and
    /// debugging probabilistic programs.
    pub fn with_seed(seed: u64) -> ExecutionContext<F, NoGradients<F>> {
        ExecutionContext {
            randomness: Randomness::new(),
            interventions: Interventions::new(),
            log_prob: F::zero(),
            gradients: None,
            address_counter: AddressCounter::new(),
            rng: fastrand::Rng::with_seed(seed),
        }
    }

    /// Get value by semantic name for result extraction.
    ///
    /// This method respects Property 2 (Intervention Priority) by checking
    /// interventions before randomness, ensuring consistent behavior with
    /// the `sample_named` method.
    ///
    /// Design rationale: Provides access to final variable values after
    /// program execution, useful for extracting results and debugging.
    pub fn get_value(&self, name: &'static str) -> Option<F> {
        // Check interventions first (Property 2: Intervention Priority)
        if let Some(value) = self.interventions.get(name) {
            return Some(value);
        }

        // Check randomness second
        self.randomness.get(name)
    }
}

impl<F, G> Default for ExecutionContext<F, G>
where
    F: Float + Send + Sync + 'static,
    G: GradientCapability<F> + Default,
{
    fn default() -> Self {
        Self::with_gradients(G::default())
    }
}

impl<F, G> Context for ExecutionContext<F, G>
where
    F: Float + Send + Sync + 'static,
    G: GradientCapability<F>,
{
    type Float = F;

    fn sample<D>(&mut self, distribution: &D) -> Result<F, ContextError>
    where
        D: Distribution<Value = F>,
    {
        // Get distribution type information for address generation
        let type_id = distribution
            .dist_info()
            .ok()
            .and_then(|info| info.type_id)
            .unwrap_or(255); // Default for custom distributions

        // Generate deterministic address for replay consistency
        let address = self.address_counter.next_address(SiteType::Sample, type_id);

        // Check for cached value (replay case)
        if let Some(value) = self.randomness.get_by_address(address) {
            return Ok(value);
        }

        // Sample fresh value
        let value = distribution.sample(&mut self.rng);

        // Cache by address for future replay
        self.randomness.set_by_address(address, value);

        // Update probability (Property 3: Probability Factorization)
        let log_density = distribution.log_prob(value);
        let log_density_f = F::from(log_density).unwrap_or_else(|| F::zero());
        #[allow(clippy::arithmetic_side_effects)]
        // Log probabilities are mathematically bounded for valid distributions
        {
            self.log_prob = self.log_prob + log_density_f;
        }

        Ok(value)
    }

    fn sample_named<D>(&mut self, name: &'static str, distribution: &D) -> Result<F, ContextError>
    where
        D: Distribution<Value = F>,
    {
        // Step 1: Check intervention first (Property 2: Intervention Priority)
        // Mathematical correspondence: ℓ ∈ dom(I) ⇒ return I(ℓ)
        if let Some(value) = self.interventions.get(name) {
            return Ok(value);
        }

        // Step 2: Check cached randomness (Property 1: Randomness Persistence)
        // Mathematical correspondence: ℓ ∈ dom(R) ⇒ return R(ℓ)
        if let Some(value) = self.randomness.get(name) {
            return Ok(value);
        }

        // Step 3: Sample fresh value
        // Mathematical correspondence: v ~ d, R' = R[ℓ := v], P' = P + log d.density(v)
        let type_id = distribution
            .dist_info()
            .ok()
            .and_then(|info| info.type_id)
            .unwrap_or(255);

        let address = self.address_counter.next_address(SiteType::Sample, type_id);
        let value = distribution.sample(&mut self.rng);

        // Cache in randomness (Property 1: Persistence)
        self.randomness
            .set(name, address, value)
            .map_err(ContextError::Custom)?;

        // Update probability (Property 3: Probability Factorization)
        let log_density = distribution.log_prob(value);
        let log_density_f = F::from(log_density).unwrap_or_else(|| F::zero());
        #[allow(clippy::arithmetic_side_effects)]
        // Log probabilities are mathematically bounded for valid distributions
        {
            self.log_prob = self.log_prob + log_density_f;
        }

        // Record for gradients (Property 4: Gradient Computability)
        if let Some(gradients) = &mut self.gradients {
            // For basic implementation, record without actual gradient computation
            // Specialized gradient contexts can override this behavior
            gradients.record_sample(name, value, log_density_f, F::zero());
        }

        Ok(value)
    }

    fn observe<D>(&mut self, distribution: &D, value: F) -> Result<(), ContextError>
    where
        D: Distribution<Value = F>,
    {
        // Compute likelihood (Property 3: Probability Factorization)
        // Mathematical correspondence: P' = P + log d.density(value)
        let log_likelihood = distribution.log_prob(value);
        let log_likelihood_f = F::from(log_likelihood).unwrap_or_else(|| F::zero());

        // Update accumulated probability
        #[allow(clippy::arithmetic_side_effects)]
        // Log probabilities are mathematically bounded for valid distributions
        {
            self.log_prob = self.log_prob + log_likelihood_f;
        }

        // Record for gradient computation if enabled
        if let Some(gradients) = &mut self.gradients {
            // Basic implementation without observation gradient tracking
            // Advanced gradient contexts would compute actual gradient contributions
            gradients.record_observation(log_likelihood_f, vec![]);
        }

        Ok(())
    }

    fn factor(&mut self, log_prob: F) -> Result<(), ContextError> {
        // Direct probability factor addition
        // Enables custom potentials and constraints not expressible as distributions
        #[allow(clippy::arithmetic_side_effects)] // Log probabilities are mathematically bounded
        {
            self.log_prob = self.log_prob + log_prob;
        }
        Ok(())
    }

    fn log_probability(&self) -> F {
        // Return accumulated log probability
        // Mathematical correspondence: Current value of P(R, I)
        self.log_prob
    }
}

impl<F, G> Interventional<F> for ExecutionContext<F, G>
where
    F: Float + Send + Sync + 'static,
    G: GradientCapability<F>,
{
    fn intervene(&mut self, name: &'static str, value: F) {
        // Apply Pearl's do-operator
        // Mathematical correspondence: I' = I[name := value]
        self.interventions.set(name, value);
    }

    fn fork_counterfactual(&self) -> Self {
        // Property 5: Counterfactual Consistency implementation
        // Mathematical correspondence: σ' = (R, ∅, 0, G₀)
        Self {
            // Preserve randomness (shared R across counterfactual worlds)
            randomness: self.randomness.fork(),

            // Reset interventions and probability for new world
            interventions: Interventions::new(),
            log_prob: F::zero(),

            // Fresh gradient capability if present
            gradients: self.gradients.as_ref().map(GradientCapability::clone_fresh),

            // Fresh address counter and RNG for independent execution
            address_counter: AddressCounter::new(),
            rng: fastrand::Rng::new(),
        }
    }

    fn is_intervened(&self, name: &'static str) -> bool {
        // Check if variable is in intervention domain
        // Mathematical correspondence: name ∈ dom(I)
        self.interventions.contains(name)
    }

    fn remove_intervention(&mut self, name: &'static str) {
        // Remove from intervention domain
        // Mathematical correspondence: I' = I \ {name}
        self.interventions.remove(name);
    }

    fn clear_interventions(&mut self) {
        // Return to factual world
        // Mathematical correspondence: I' = ∅
        self.interventions.clear();
    }
}

impl<F, G> Gradients<F> for ExecutionContext<F, G>
where
    F: Float + Send + Sync + 'static,
    G: GradientCapability<F>,
{
    fn gradient(&self, name: &'static str) -> F {
        // Delegate to gradient capability if present
        // Mathematical correspondence: G(R, I, name)
        self.gradients.as_ref().map_or_else(|| F::zero(), |g| g.gradient(name))
    }

    fn all_gradients(&self) -> FxHashMap<&'static str, F> {
        // Get all gradients from capability
        // Mathematical correspondence: G(R, I, ·) for all defined names
        self.gradients
            .as_ref()
            .map(GradientCapability::all_gradients)
            .unwrap_or_default()
    }
}
