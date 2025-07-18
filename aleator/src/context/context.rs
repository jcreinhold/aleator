//! Core execution context implementation.

use super::distribution::Distribution;
use super::error::ContextError;
use super::parameter_store::ParameterStore;
use super::trace::{ExecutionTrace, SampleSite};
use aleator_core::backend::ComputationBackend;
use rand::rngs::StdRng;
use rand::{RngCore, SeedableRng};
use std::sync::{Arc, RwLock};

/// Program state encapsulating trace and random number generation.
///
/// The `Context` manages the execution state of a probabilistic program,
/// including:
/// - Recording sample sites in an execution trace
/// - Managing hierarchical addresses for nested model components
/// - Providing deterministic random number generation
/// - Supporting trace replay for MCMC algorithms
pub struct Context<B: ComputationBackend + Clone> {
    /// The execution trace, wrapped in `Arc<RwLock<...>>` for thread-safe access.
    trace: Arc<RwLock<ExecutionTrace<B>>>,

    /// Random number generator.
    rng: Box<dyn RngCore + Send>,

    /// Stack of address components for hierarchical naming.
    address_stack: Vec<String>,

    /// Optional trace to replay for deterministic execution.
    replay_trace: Option<ExecutionTrace<B>>,

    /// Optional parameter store for injected values.
    parameter_store: Option<ParameterStore<B>>,
}

impl<B: ComputationBackend + Clone> Context<B> {
    /// Creates a new context with a default RNG.
    pub fn new() -> Self {
        Self {
            trace: Arc::new(RwLock::new(ExecutionTrace::new())),
            rng: Box::new(StdRng::from_rng(&mut rand::rng())),
            address_stack: Vec::new(),
            replay_trace: None,
            parameter_store: None,
        }
    }

    /// Creates a new context with a seeded RNG.
    pub fn with_seed(seed: u64) -> Self {
        Self {
            trace: Arc::new(RwLock::new(ExecutionTrace::new())),
            rng: Box::new(StdRng::seed_from_u64(seed)),
            address_stack: Vec::new(),
            replay_trace: None,
            parameter_store: None,
        }
    }

    /// Creates a new context with a custom RNG.
    pub fn with_rng<R: RngCore + Send + 'static>(rng: R) -> Self {
        Self {
            trace: Arc::new(RwLock::new(ExecutionTrace::new())),
            rng: Box::new(rng),
            address_stack: Vec::new(),
            replay_trace: None,
            parameter_store: None,
        }
    }

    /// Creates a new context for trace replay.
    ///
    /// This is used by MCMC algorithms to replay a trace with proposed values.
    pub fn with_trace_replay(replay_trace: ExecutionTrace<B>) -> Self {
        Self {
            trace: Arc::new(RwLock::new(ExecutionTrace::new())),
            rng: Box::new(StdRng::from_rng(&mut rand::rng())),
            address_stack: Vec::new(),
            replay_trace: Some(replay_trace),
            parameter_store: None,
        }
    }

    /// Creates a new context with injected parameters and a seeded RNG.
    ///
    /// This is used by HMC for evaluating the program with specific parameter values.
    pub fn with_parameters_and_seed(parameter_store: ParameterStore<B>, seed: u64) -> Self {
        Self {
            trace: Arc::new(RwLock::new(ExecutionTrace::new())),
            rng: Box::new(StdRng::seed_from_u64(seed)),
            address_stack: Vec::new(),
            replay_trace: None,
            parameter_store: Some(parameter_store),
        }
    }

    /// Creates a new context with parameter store and gradient tracking.
    ///
    /// This is used by the gradient computer for autodiff-enabled evaluation.
    ///
    /// # Errors
    ///
    /// This function is currently infallible but returns a Result for future compatibility.
    pub fn with_parameters(mut store: ParameterStore<B>, gradient_mode: bool) -> Result<Self, ContextError> {
        // Set the gradient mode on the enhanced store
        store.set_gradient_mode(gradient_mode);

        Ok(Self {
            trace: Arc::new(RwLock::new(ExecutionTrace::new())),
            rng: Box::new(StdRng::seed_from_u64(42)), // Fixed seed for determinism
            address_stack: Vec::new(),
            replay_trace: None,
            parameter_store: Some(store),
        })
    }

    /// Samples from a distribution and records it in the trace.
    ///
    /// # Arguments
    ///
    /// * `name` - Local name for this sample site
    /// * `distribution` - The distribution to sample from
    ///
    /// # Returns
    ///
    /// The sampled value
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - The address already exists in the trace
    /// - The log probability is invalid (NaN or -inf)
    pub fn sample<D>(&mut self, name: &str, distribution: &D) -> Result<B::Scalar, ContextError>
    where
        D: Distribution<B>,
    {
        let address = self.make_address(name);

        // Check if we have an injected parameter value
        if let Some(ref parameter_store) = self.parameter_store {
            if let Some(value) = parameter_store.get(&address) {
                let log_prob = distribution.log_prob(&value);

                // Validate log probability
                if !B::is_finite(&log_prob) || B::to_f64(&log_prob) == f64::NEG_INFINITY {
                    return Err(ContextError::InvalidLogProb(B::to_f64(&log_prob)));
                }

                // Record in current trace
                let site = SampleSite::new(address, value.clone(), log_prob, distribution.dist_info(), false);

                self.trace
                    .write()
                    .map_err(|_| ContextError::InvalidState("Failed to acquire write lock".to_string()))?
                    .add_site(site)?;

                return Ok(value);
            }
        }

        // Check if we're in replay mode
        if let Some(ref replay_trace) = self.replay_trace {
            if let Some(site) = replay_trace.get_site(&address) {
                // Use the value from the replay trace
                let value = site.value.clone();
                let log_prob = distribution.log_prob(&value);

                // Validate log probability
                if !B::is_finite(&log_prob) || B::to_f64(&log_prob) == f64::NEG_INFINITY {
                    return Err(ContextError::InvalidLogProb(B::to_f64(&log_prob)));
                }

                // Record in current trace
                let new_site = SampleSite::new(address, value.clone(), log_prob, distribution.dist_info(), false);

                self.trace
                    .write()
                    .map_err(|_| ContextError::InvalidState("Failed to acquire write lock".to_string()))?
                    .add_site(new_site)?;

                return Ok(value);
            }
        }

        // Normal sampling mode
        let value = distribution.sample(&mut self.rng);
        let log_prob = distribution.log_prob(&value);

        // Validate log probability
        if !B::is_finite(&log_prob) || B::to_f64(&log_prob) == f64::NEG_INFINITY {
            return Err(ContextError::InvalidLogProb(B::to_f64(&log_prob)));
        }

        let site = SampleSite::new(address, value.clone(), log_prob, distribution.dist_info(), false);

        self.trace
            .write()
            .map_err(|_| ContextError::InvalidState("Failed to acquire write lock".to_string()))?
            .add_site(site)?;

        Ok(value)
    }

    /// Records an observed value (conditions on data).
    ///
    /// # Arguments
    ///
    /// * `name` - Local name for this observation site
    /// * `distribution` - The distribution the value is observed from
    /// * `observed` - The observed value
    ///
    /// # Errors
    ///
    /// Returns an error if the observed site cannot be added to the trace.
    pub fn observe<D>(&mut self, name: &str, distribution: &D, observed: f64) -> Result<(), ContextError>
    where
        D: Distribution<B>,
    {
        let address = self.make_address(name);
        let value = B::from_f64(observed);
        let log_prob = distribution.log_prob(&value);

        // Validate log probability
        if !B::is_finite(&log_prob) || B::to_f64(&log_prob) == f64::NEG_INFINITY {
            return Err(ContextError::InvalidLogProb(B::to_f64(&log_prob)));
        }

        let site = SampleSite::new(address, value, log_prob, distribution.dist_info(), true);

        self.trace
            .write()
            .map_err(|_| ContextError::InvalidState("Failed to acquire write lock".to_string()))?
            .add_site(site)?;

        Ok(())
    }

    /// Enters a new scope, pushing a component onto the address stack.
    ///
    /// This is used to create hierarchical addresses like "model.layer1.weight".
    ///
    /// # Example
    ///
    /// ```
    /// # use aleator::context::Context;
    /// # use aleator_core::backend::SimpleBackend;
    /// # let mut ctx = Context::<SimpleBackend>::new();
    /// ctx.enter_scope("layer1");
    /// // Samples here will have addresses like "layer1.weight"
    /// ctx.exit_scope();
    /// ```
    pub fn enter_scope(&mut self, name: &str) {
        self.address_stack.push(name.to_string());
    }

    /// Exits the current scope, popping from the address stack.
    ///
    /// # Panics
    ///
    /// Panics if called when not in a scope.
    pub fn exit_scope(&mut self) {
        self.address_stack
            .pop()
            .expect("exit_scope called without matching enter_scope");
    }

    /// Creates a hierarchical address from the current scope and a local name.
    fn make_address(&self, name: &str) -> String {
        if self.address_stack.is_empty() {
            name.to_string()
        } else {
            format!("{}.{}", self.address_stack.join("."), name)
        }
    }

    /// Gets a clone of the current execution trace.
    ///
    /// # Errors
    ///
    /// Returns an error if the lock is poisoned.
    pub fn trace(&self) -> Result<ExecutionTrace<B>, ContextError> {
        self.trace
            .read()
            .map_err(|_| ContextError::InvalidState("Failed to acquire read lock".to_string()))
            .map(|guard| guard.clone())
    }

    /// Gets the current total log probability.
    ///
    /// # Errors
    ///
    /// Returns an error if the lock is poisoned.
    pub fn log_prob(&self) -> Result<B::Scalar, ContextError> {
        self.trace
            .read()
            .map_err(|_| ContextError::InvalidState("Failed to acquire read lock".to_string()))
            .map(|guard| guard.total_log_prob())
    }

    /// Clears the execution trace.
    ///
    /// # Errors
    ///
    /// Returns an error if the lock is poisoned.
    pub fn clear_trace(&mut self) -> Result<(), ContextError> {
        self.trace
            .write()
            .map_err(|_| ContextError::InvalidState("Failed to acquire write lock".to_string()))?
            .clear();
        Ok(())
    }

    /// Executes a function within a named scope.
    ///
    /// This is a convenience method that ensures proper scope cleanup.
    ///
    /// # Example
    ///
    /// ```
    /// # use aleator::context::Context;
    /// # use aleator_core::backend::SimpleBackend;
    /// # let mut ctx = Context::<SimpleBackend>::new();
    /// let result = ctx.with_scope("layer1", |ctx| {
    ///     // All samples here will be prefixed with "layer1."
    ///     Ok(42)
    /// });
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an error if the function `f` returns an error.
    pub fn with_scope<T, F>(&mut self, name: &str, f: F) -> Result<T, ContextError>
    where
        F: FnOnce(&mut Self) -> Result<T, ContextError>,
    {
        self.enter_scope(name);
        let result = f(self);
        self.exit_scope();
        result
    }

    /// Validates the current trace for numerical stability.
    ///
    /// # Errors
    ///
    /// Returns an error if any values or log probabilities are invalid.
    pub fn validate(&self) -> Result<(), ContextError> {
        self.trace
            .read()
            .map_err(|_| ContextError::InvalidState("Failed to acquire read lock".to_string()))?
            .validate_numerical_stability()
    }
}

impl<B: ComputationBackend + Clone> Default for Context<B> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aleator_core::backend::SimpleBackend;

    #[test]
    fn test_context_creation() {
        let ctx = Context::<SimpleBackend>::new();
        assert!(ctx.trace().unwrap().is_empty());

        let ctx_seeded = Context::<SimpleBackend>::with_seed(42);
        assert!(ctx_seeded.trace().unwrap().is_empty());
    }

    #[test]
    fn test_context_sampling() {
        let mut ctx = Context::<SimpleBackend>::new();
        let dist = aleator_core::distributions::normal(0.0, 1.0);

        // Sample from distribution
        let result = ctx.sample("x", &dist);
        assert!(result.is_ok());

        // Check trace
        let trace = ctx.trace().unwrap();
        assert_eq!(trace.len(), 1);
        assert!(trace.get_site("x").is_some());
    }

    #[test]
    fn test_context_observe() {
        let mut ctx = Context::<SimpleBackend>::new();
        let dist = aleator_core::distributions::normal(0.0, 1.0);

        // Observe a value
        let result = ctx.observe("y", &dist, 1.5);
        assert!(result.is_ok());

        // Check trace
        let trace = ctx.trace().unwrap();
        assert_eq!(trace.len(), 1);
        let site = trace.get_site("y").unwrap();
        assert!(site.is_observed);
        assert!((site.value - 1.5).abs() < f64::EPSILON);
    }

    #[test]
    fn test_context_scoping() {
        let mut ctx = Context::<SimpleBackend>::new();
        let dist = aleator_core::distributions::normal(0.0, 1.0);

        // Sample in nested scopes
        ctx.enter_scope("model");
        ctx.enter_scope("layer1");
        let _ = ctx.sample("weight", &dist).unwrap();
        ctx.exit_scope();
        ctx.exit_scope();

        // Check address
        let trace = ctx.trace().unwrap();
        assert!(trace.get_site("model.layer1.weight").is_some());
    }

    #[test]
    fn test_context_with_scope() {
        let mut ctx = Context::<SimpleBackend>::new();
        let dist = aleator_core::distributions::normal(0.0, 1.0);

        let result = ctx.with_scope("model", |ctx| {
            ctx.with_scope("layer1", |ctx| ctx.sample("weight", &dist))
        });

        assert!(result.is_ok());
        let trace = ctx.trace().unwrap();
        assert!(trace.get_site("model.layer1.weight").is_some());
    }

    #[test]
    fn test_replay_mode() {
        let mut ctx = Context::<SimpleBackend>::new();
        let dist = aleator_core::distributions::normal(0.0, 1.0);

        // Create initial trace
        let value1 = ctx.sample("x", &dist).unwrap();
        let trace1 = ctx.trace().unwrap();

        // Create replay context
        let mut replay_ctx = Context::with_trace_replay(trace1);

        // Sample should return same value
        let value2 = replay_ctx.sample("x", &dist).unwrap();
        assert!((value1 - value2).abs() < f64::EPSILON);
    }
}
