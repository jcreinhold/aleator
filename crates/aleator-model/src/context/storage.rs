//! Storage implementations for R and I mappings.
//!
//! This module implements the persistent randomness (R) and interventions (I)
//! mappings from the R/I/P/G mathematical framework using efficient data
//! structures optimized for both semantic operations and performance replay.

use aleator_address::Address;
use fxhash::FxHashMap;
use num_traits::Float;

/// Persistent randomness storage implementing R: Name → Float.
///
/// Mathematical correspondence: Implements the R mapping from semantic
/// requirements with Property 1 (Randomness Persistence): once R(name) is
/// defined, it remains fixed throughout all evaluations within the same
/// execution context.
///
/// Design rationale: Uses dual storage strategy combining semantic names
/// (for mathematical operations) with Address-based storage (for MCMC
/// performance). This enables both correctness and efficiency.
pub struct Randomness<F> {
    /// Semantic name to Address mapping for mathematical operations
    ///
    /// This provides the semantic identity needed for counterfactual queries
    /// while maintaining the performance benefits of the Address system.
    name_to_address: FxHashMap<&'static str, Address>,

    /// Address to value mapping for performance-critical replay
    ///
    /// MCMC algorithms benefit from address-based access patterns that
    /// avoid string hashing and enable efficient trace replay.
    address_to_value: FxHashMap<Address, F>,
}

impl<F> Randomness<F>
where
    F: Float + Send + Sync + 'static,
{
    /// Create empty randomness mapping.
    ///
    /// Mathematical correspondence: R = ∅ (empty function).
    /// Represents the initial state before any random choices are made.
    pub fn new() -> Self {
        Self {
            name_to_address: FxHashMap::default(),
            address_to_value: FxHashMap::default(),
        }
    }

    /// Check if name is in domain of R.
    ///
    /// Mathematical correspondence: name ∈ dom(R).
    /// Used to implement Property 1 (Randomness Persistence) by checking
    /// if a value has already been sampled.
    pub fn contains(&self, name: &'static str) -> bool {
        self.name_to_address.contains_key(name)
    }

    /// Get value by semantic name.
    ///
    /// Mathematical correspondence: Evaluate R(name).
    /// Returns None if name ∉ dom(R), which indicates this random
    /// variable has not yet been sampled in the current execution.
    ///
    /// Used primarily for mathematical operations that need semantic
    /// identity, such as counterfactual queries and result extraction.
    pub fn get(&self, name: &'static str) -> Option<F> {
        self.name_to_address
            .get(name)
            .and_then(|&addr| self.address_to_value.get(&addr))
            .copied()
    }

    /// Get value by address for performance-critical operations.
    ///
    /// Used by MCMC trace replay where address-based lookup provides
    /// better performance characteristics than name-based lookup.
    /// This is the "fast path" for inference algorithms.
    pub fn get_by_address(&self, address: Address) -> Option<F> {
        self.address_to_value.get(&address).copied()
    }

    /// Set value with both name and address association.
    ///
    /// Mathematical correspondence: R' = R[name := value].
    ///
    /// Design rationale: Maintains both semantic identity (name) and
    /// performance identity (address) to support the full range of
    /// operations from mathematical reasoning to efficient inference.
    ///
    /// # Errors
    /// Returns error if randomness persistence is violated (Property 1).
    /// This indicates a programming error where the same semantic name
    /// is being used for multiple distinct random variables.
    pub fn set(&mut self, name: &'static str, address: Address, value: F) -> Result<(), String> {
        // Enforce Property 1: Randomness Persistence
        if self.name_to_address.contains_key(name) {
            return Err(format!(
                "Randomness persistence violation: attempted to overwrite R[{name:?}]. \
                 Each semantic name must correspond to exactly one random variable."
            ));
        }

        // Store both mappings for dual-access pattern
        self.name_to_address.insert(name, address);
        self.address_to_value.insert(address, value);

        Ok(())
    }

    /// Set value by address only for trace replay.
    ///
    /// Used when replaying Address-based traces without semantic names.
    /// This is the path taken during MCMC chain execution where performance
    /// is critical and semantic identity is not needed.
    pub fn set_by_address(&mut self, address: Address, value: F) {
        self.address_to_value.insert(address, value);
    }

    /// Create deep copy for counterfactual forking.
    ///
    /// Mathematical correspondence: Create R' = R for counterfactual contexts.
    /// This is essential for Property 5 (Counterfactual Consistency) - the
    /// same randomness must be preserved across different counterfactual worlds.
    ///
    /// Design rationale: Deep copy ensures that modifications to the forked
    /// context don't affect the original, enabling safe exploration of
    /// counterfactual scenarios.
    #[must_use]
    pub fn fork(&self) -> Self {
        Self {
            name_to_address: self.name_to_address.clone(),
            address_to_value: self.address_to_value.clone(),
        }
    }
}

impl<F> Default for Randomness<F>
where
    F: Float + Send + Sync + 'static,
{
    fn default() -> Self {
        Self::new()
    }
}

/// Interventions storage implementing I: Name ⇀ Float.
///
/// Mathematical correspondence: Implements the I mapping (partial function)
/// from semantic requirements. Represents Pearl's do-operator applications
/// that override natural randomness with forced values.
///
/// Design rationale: Interventions are simpler than randomness because they
/// only need semantic identity - no address-based performance optimization
/// is needed since interventions are typically sparse and not performance-critical.
pub struct Interventions<F> {
    /// Direct name to value mapping
    ///
    /// Simple storage since interventions are typically few and don't
    /// require the dual-access pattern needed for randomness.
    overrides: FxHashMap<&'static str, F>,
}

impl<F> Interventions<F>
where
    F: Float + Send + Sync + 'static,
{
    /// Create empty intervention set.
    ///
    /// Mathematical correspondence: I = ∅ (empty partial function).
    /// Represents the factual world with no interventions - the natural
    /// execution of the probabilistic program.
    pub fn new() -> Self {
        Self {
            overrides: FxHashMap::default(),
        }
    }

    /// Check if name is in domain of I.
    ///
    /// Mathematical correspondence: name ∈ dom(I).
    /// Used to implement Property 2 (Intervention Priority) by checking
    /// if a variable has been intervened upon before consulting randomness.
    pub fn contains(&self, name: &'static str) -> bool {
        self.overrides.contains_key(name)
    }

    /// Get intervened value.
    ///
    /// Mathematical correspondence: Evaluate I(name).
    /// Returns None if name ∉ dom(I), indicating this variable follows
    /// its natural distribution rather than being forced to a specific value.
    pub fn get(&self, name: &'static str) -> Option<F> {
        self.overrides.get(name).copied()
    }

    /// Add or update intervention.
    ///
    /// Mathematical correspondence: I' = I[name := value].
    ///
    /// Design rationale: Unlike randomness, interventions can be overwritten
    /// because counterfactual queries may need to explore different
    /// intervention scenarios. This flexibility is essential for causal reasoning.
    pub fn set(&mut self, name: &'static str, value: F) {
        self.overrides.insert(name, value);
    }

    /// Remove intervention.
    ///
    /// Mathematical correspondence: I' = I \ {name} (remove name from domain).
    /// Returns the variable to its natural distribution by removing the
    /// forced value constraint.
    pub fn remove(&mut self, name: &'static str) {
        self.overrides.remove(name);
    }

    /// Clear all interventions.
    ///
    /// Mathematical correspondence: I' = ∅ (reset to factual world).
    /// Returns to the natural execution without any do-operator applications.
    pub fn clear(&mut self) {
        self.overrides.clear();
    }
}

impl<F> Default for Interventions<F>
where
    F: Float + Send + Sync + 'static,
{
    fn default() -> Self {
        Self::new()
    }
}
