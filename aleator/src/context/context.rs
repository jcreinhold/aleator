//! Core execution context implementation for scalar operations.

use super::error::ContextError;
use super::parameter_store::ParameterStore;
use super::trace::ExecutionTrace;
use super::types::SampleSite;
use crate::address::{Address, IntoAddress};
use aleator_core::distributions::Distribution;
use aleator_core::sampling::{new_rng, new_rng_seeded};
use std::sync::{Arc, RwLock};
use tracing::{debug, trace};

/// Program state for probabilistic execution with scalar values.
///
/// This context tracks random choices and provides reproducible sampling
/// for probabilistic programs working with f64 values directly.
pub struct Context {
    /// The execution trace for this program run.
    trace: Arc<RwLock<ExecutionTrace>>,

    /// Random number generator.
    rng: fastrand::Rng,

    /// Stack of address components for hierarchical naming.
    address_stack: Vec<Address>,

    /// Optional trace to replay for deterministic execution.
    replay_trace: Option<ExecutionTrace>,

    /// Optional parameter store for injected values.
    parameter_store: Option<ParameterStore>,
}

impl Context {
    /// Creates a new context with a default RNG.
    #[must_use]
    pub fn new() -> Self {
        Self {
            trace: Arc::new(RwLock::new(ExecutionTrace::new())),
            rng: new_rng(),
            address_stack: Vec::new(),
            replay_trace: None,
            parameter_store: None,
        }
    }

    /// Creates a new context with a seeded RNG for reproducibility.
    #[must_use]
    pub fn with_seed(seed: u64) -> Self {
        Self {
            trace: Arc::new(RwLock::new(ExecutionTrace::new())),
            rng: new_rng_seeded(seed),
            address_stack: Vec::new(),
            replay_trace: None,
            parameter_store: None,
        }
    }

    /// Sample from a distribution, returning f64 directly.
    ///
    /// # Performance
    /// - ~20ns for new sample
    /// - ~10ns for replayed sample
    ///
    /// # Errors
    ///
    /// Returns error if sampling fails due to invalid parameters
    ///
    /// # Panics
    ///
    /// May panic if the trace lock is poisoned
    #[inline]
    pub fn sample<A, D>(&mut self, address: A, distribution: &D) -> Result<f64, ContextError>
    where
        A: IntoAddress,
        D: Distribution,
    {
        let full_address = self.make_address_from_addr(address.into_address());

        // Fast path: check replay trace
        if let Some(replay) = &self.replay_trace {
            if let Some(site) = replay.get(&full_address) {
                let value = site.value;
                let log_prob = distribution.log_prob(value);

                trace!(
                    address = %full_address,
                    value = value,
                    log_prob = log_prob,
                    "Context: Replaying sample"
                );

                // Record in current trace
                let site = SampleSite {
                    address: full_address,
                    value,
                    log_prob,
                    distribution: crate::inference::mcmc::compact_distribution::CompactDistribution::from_distribution(
                        distribution,
                    ),
                    is_observed: false,
                };

                self.trace
                    .write()
                    .map_err(|_| ContextError::ConcurrencyError("Failed to acquire trace write lock".to_string()))?
                    .add(site);
                return Ok(value);
            }
        }

        // Check parameter store
        if let Some(store) = &self.parameter_store {
            if let Some(value) = store.get(&full_address) {
                let log_prob = distribution.log_prob(value);

                trace!(
                    address = %full_address,
                    value = value,
                    log_prob = log_prob,
                    "Context: Using stored parameter"
                );

                let site = SampleSite {
                    address: full_address,
                    value,
                    log_prob,
                    distribution: crate::inference::mcmc::compact_distribution::CompactDistribution::from_distribution(
                        distribution,
                    ),
                    is_observed: false,
                };

                self.trace
                    .write()
                    .map_err(|_| ContextError::ConcurrencyError("Failed to acquire trace write lock".to_string()))?
                    .add(site);
                return Ok(value);
            }
        }

        // Sample new value
        let value = distribution.sample(&mut self.rng);
        let log_prob = distribution.log_prob(value);

        debug!(
            address = %full_address,
            distribution = distribution.type_name(),
            value = value,
            log_prob = log_prob,
            "Context: Sampling new value"
        );

        // Record in trace
        let site = SampleSite {
            address: full_address,
            value,
            log_prob,
            distribution: crate::inference::mcmc::compact_distribution::CompactDistribution::from_distribution(
                distribution,
            ),
            is_observed: false,
        };

        self.trace
            .write()
            .map_err(|_| ContextError::ConcurrencyError("Failed to acquire trace write lock".to_string()))?
            .add(site);
        Ok(value)
    }

    /// Observe a value from a distribution.
    ///
    /// # Errors
    ///
    /// Returns error if observation fails due to invalid parameters
    ///
    /// # Panics
    ///
    /// May panic if the trace lock is poisoned
    #[inline]
    pub fn observe<A, D>(&mut self, address: A, distribution: &D, observed_value: f64) -> Result<(), ContextError>
    where
        A: IntoAddress,
        D: Distribution,
    {
        let full_address = self.make_address_from_addr(address.into_address());
        let log_prob = distribution.log_prob(observed_value);

        trace!(
            address = %full_address,
            distribution = distribution.type_name(),
            observed_value = observed_value,
            log_prob = log_prob,
            "Context: Observing"
        );

        let site = SampleSite {
            address: full_address,
            value: observed_value,
            log_prob,
            distribution: crate::inference::mcmc::compact_distribution::CompactDistribution::from_distribution(
                distribution,
            ),
            is_observed: true,
        };

        self.trace
            .write()
            .map_err(|_| ContextError::ConcurrencyError("Failed to acquire trace write lock".to_string()))?
            .add(site);
        Ok(())
    }

    /// Sample multiple values from a distribution.
    ///
    /// # Errors
    ///
    /// Returns error if any sample fails
    pub fn sample_n<A, D>(&mut self, address: A, distribution: &D, n: usize) -> Result<Vec<f64>, ContextError>
    where
        A: IntoAddress,
        D: Distribution,
    {
        let base_str = address.into_address().as_str();
        let mut samples = Vec::with_capacity(n);

        for i in 0..n {
            let indexed_addr = format!("{base_str}[{i}]");
            samples.push(self.sample(indexed_addr, distribution)?);
        }

        Ok(samples)
    }

    /// Get the current execution trace.
    ///
    /// # Errors
    ///
    /// Currently always returns Ok
    ///
    /// # Panics
    ///
    /// May panic if the trace lock is poisoned
    pub fn trace(&self) -> Result<ExecutionTrace, ContextError> {
        self.trace
            .read()
            .map_err(|_| ContextError::ConcurrencyError("Failed to acquire trace read lock".to_string()))
            .map(|guard| guard.clone())
    }

    /// Get total log probability of the current trace.
    ///
    /// # Panics
    ///
    /// May panic if the trace lock is poisoned
    pub fn log_prob(&self) -> f64 {
        self.trace
            .read()
            .map(|guard| guard.total_log_prob())
            .unwrap_or(f64::NEG_INFINITY)
    }

    /// Set a replay trace for deterministic execution.
    pub fn set_replay_trace(&mut self, trace: ExecutionTrace) {
        self.replay_trace = Some(trace);
    }

    /// Set parameter values for injection.
    pub fn set_parameters(&mut self, params: ParameterStore) {
        self.parameter_store = Some(params);
    }

    /// Enter a new address scope.
    pub fn enter_scope<A: IntoAddress>(&mut self, address: A) {
        self.address_stack.push(address.into_address());
    }

    /// Exit the current address scope.
    pub fn exit_scope(&mut self) {
        self.address_stack.pop();
    }

    /// Create a full address from components.
    fn make_address_from_addr(&self, addr: Address) -> Address {
        if let Some(first) = self.address_stack.first() {
            let mut result = *first;
            // Safe to slice from 1.. because we checked first() exists
            if self.address_stack.len() > 1 {
                for component in self.address_stack.get(1..).unwrap_or(&[]) {
                    // Concatenate addresses with / separator
                    let result_str = result.as_str();
                    let component_str = component.as_str();
                    let combined = format!("{result_str}/{component_str}");
                    result = combined.into_address();
                }
            }
            let result_str = result.as_str();
            let addr_str = addr.as_str();
            let combined = format!("{result_str}/{addr_str}");
            combined.into_address()
        } else {
            addr
        }
    }
}

impl Default for Context {
    fn default() -> Self {
        Self::new()
    }
}

// Implement the ProbabilisticContext trait for Context
impl super::traits::ProbabilisticContext for Context {
    fn sample<D>(&mut self, address: Address, distribution: &D) -> Result<f64, ContextError>
    where
        D: Distribution,
    {
        self.sample(address, distribution)
    }

    fn observe<D>(&mut self, address: Address, distribution: &D, observed_value: f64) -> Result<(), ContextError>
    where
        D: Distribution,
    {
        self.observe(address, distribution, observed_value)
    }

    fn enter_scope(&mut self, scope: Address) {
        self.enter_scope(scope);
    }

    fn exit_scope(&mut self) {
        self.exit_scope();
    }

    fn with_scope<T, F>(&mut self, scope: Address, f: F) -> Result<T, ContextError>
    where
        F: FnOnce(&mut Self) -> Result<T, ContextError>,
    {
        self.enter_scope(scope);
        let result = f(self);
        self.exit_scope();
        result
    }

    fn execution_trace(&self) -> ExecutionTrace {
        self.trace
            .read()
            .map_or_else(|_| ExecutionTrace::new(), |guard| guard.clone())
    }

    fn log_prob(&self) -> f64 {
        self.trace
            .read()
            .map(|guard| guard.total_log_prob())
            .unwrap_or(f64::NEG_INFINITY)
    }

    fn clear_trace(&mut self) -> Result<(), ContextError> {
        *self
            .trace
            .write()
            .map_err(|_| ContextError::ConcurrencyError("Failed to acquire trace write lock".to_string()))? =
            ExecutionTrace::new();
        Ok(())
    }
}
