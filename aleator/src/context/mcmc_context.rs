//! Specialized Context optimized for MCMC algorithms.
//!
//! This module provides `MCMCContext`, a high-performance alternative to the standard
//! `Context` that is specifically optimized for MCMC sampling loops.

use super::cow_trace::CowExecutionTrace;
use super::error::ContextError;
use super::trace::{ExecutionTrace, SampleSite};
use super::traits::ProbabilisticContext;
use aleator_core::backend::ComputeBackend;
use aleator_core::distributions::Distribution;
use rand::rngs::StdRng;
use rand::{RngCore, SeedableRng};
use std::collections::HashMap;

/// High-performance Context optimized specifically for MCMC algorithms.
///
/// `MCMCContext` provides the same interface as `Context` but with optimizations for
/// single-threaded MCMC usage:
/// - No `Arc<RwLock<...>>` overhead (direct trace access)
/// - Pre-allocated address strings for common patterns
/// - Optimized for trace replay scenarios
/// - Zero-allocation mode for repeated operations
pub struct MCMCContext<B: ComputeBackend + Clone> {
    /// The backend instance
    backend: B,

    /// Direct execution trace using copy-on-write optimization.
    trace: CowExecutionTrace<B>,

    /// Random number generator.
    rng: Box<dyn RngCore + Send>,

    /// Stack of address components for hierarchical naming.
    address_stack: Vec<String>,

    /// Optional trace to replay for deterministic execution.
    replay_trace: Option<CowExecutionTrace<B>>,

    /// Pre-allocated address cache to avoid string allocations.
    address_cache: HashMap<String, String>,

    /// Reusable string buffer for address construction.
    address_buffer: String,
}

impl<B: ComputeBackend + Clone> MCMCContext<B> {
    /// Creates a new MCMC-optimized context.
    pub fn new(backend: B) -> Self {
        let trace = CowExecutionTrace::new(&backend);
        Self {
            backend,
            trace,
            rng: Box::new(StdRng::from_os_rng()),
            address_stack: Vec::new(),
            replay_trace: None,
            address_cache: HashMap::new(),
            address_buffer: String::new(),
        }
    }

    /// Creates a new context with a seeded RNG.
    pub fn with_seed(backend: B, seed: u64) -> Self {
        let trace = CowExecutionTrace::new(&backend);
        Self {
            backend,
            trace,
            rng: Box::new(StdRng::seed_from_u64(seed)),
            address_stack: Vec::new(),
            replay_trace: None,
            address_cache: HashMap::new(),
            address_buffer: String::new(),
        }
    }

    /// Creates a new context with pre-allocated capacity.
    ///
    /// Use this when you know the approximate number of sample sites to avoid
    /// repeated allocations during MCMC.
    pub fn with_capacity(backend: B, capacity: usize) -> Self {
        let trace = CowExecutionTrace::new(&backend);
        Self {
            backend,
            trace,
            rng: Box::new(StdRng::from_os_rng()),
            address_stack: Vec::with_capacity(4), // Most models have shallow hierarchies
            replay_trace: None,
            address_cache: HashMap::with_capacity(capacity),
            address_buffer: String::with_capacity(64), // Pre-allocate for typical address lengths
        }
    }

    /// Get a reference to the backend.
    pub const fn backend(&self) -> &B {
        &self.backend
    }

    /// Sample from a distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if the sampling process fails.
    pub fn sample<D>(&mut self, address: &str, distribution: &D) -> Result<B::Tensor, ContextError>
    where
        D: Distribution<B>,
    {
        let full_address = self.make_address_optimized(address);

        // Check replay trace first
        if let Some(replay) = &self.replay_trace {
            if let Some(site) = replay.get(&full_address) {
                let value = site.value.clone();
                let log_prob = distribution.log_prob(&value);

                // Record in current trace
                let dist_info = distribution.dist_info();
                let site = SampleSite {
                    address: full_address,
                    value: value.clone(),
                    log_prob,
                    distribution_type: dist_info.type_name,
                    is_observed: false,
                };
                self.trace.add(site, &self.backend);

                return Ok(value);
            }
        }

        // Sample new value
        let value = distribution.sample(&mut self.rng);
        let log_prob = distribution.log_prob(&value);

        // Record in trace
        let dist_info = distribution.dist_info();
        let site = SampleSite {
            address: full_address,
            value: value.clone(),
            log_prob,
            distribution_type: dist_info.type_name,
            is_observed: false,
        };
        self.trace.add(site, &self.backend);

        Ok(value)
    }

    /// Observe a value from a distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if the observation process fails.
    pub fn observe<D>(&mut self, address: &str, distribution: &D, observed_value: B::Tensor) -> Result<(), ContextError>
    where
        D: Distribution<B>,
    {
        let full_address = self.make_address_optimized(address);
        let log_prob = distribution.log_prob(&observed_value);

        // Record observation in trace
        let dist_info = distribution.dist_info();
        let site = SampleSite {
            address: full_address,
            value: observed_value,
            log_prob,
            distribution_type: dist_info.type_name,
            is_observed: true,
        };
        self.trace.add(site, &self.backend);

        Ok(())
    }

    /// Optimized address creation that reuses string buffers and caches results.
    fn make_address_optimized(&mut self, name: &str) -> String {
        // Check cache first
        if self.address_stack.is_empty() {
            // Simple case: no hierarchy
            if let Some(cached) = self.address_cache.get(name) {
                return cached.clone();
            }
            let address = name.to_string();
            self.address_cache.insert(name.to_string(), address.clone());
            return address;
        }

        // Hierarchical case: use buffer to avoid allocations
        self.address_buffer.clear();
        for (i, component) in self.address_stack.iter().enumerate() {
            if i > 0 {
                self.address_buffer.push('/');
            }
            self.address_buffer.push_str(component);
        }
        self.address_buffer.push('/');
        self.address_buffer.push_str(name);

        // Check cache for the full address
        if let Some(cached) = self.address_cache.get(&self.address_buffer) {
            return cached.clone();
        }

        let address = self.address_buffer.clone();
        self.address_cache.insert(address.clone(), address.clone());
        address
    }

    /// Get the current trace (direct access).
    pub const fn trace(&self) -> &CowExecutionTrace<B> {
        &self.trace
    }

    /// Get mutable access to the trace.
    pub const fn trace_mut(&mut self) -> &mut CowExecutionTrace<B> {
        &mut self.trace
    }

    /// Get the trace as a regular `ExecutionTrace` (for compatibility).
    pub fn execution_trace(&self) -> ExecutionTrace<B> {
        self.trace.to_trace(&self.backend)
    }

    /// Create a new context with trace replay.
    pub fn with_trace_replay(backend: B, replay_trace: CowExecutionTrace<B>) -> Self {
        let trace = CowExecutionTrace::new(&backend);
        Self {
            backend,
            trace,
            rng: Box::new(StdRng::from_os_rng()),
            address_stack: Vec::new(),
            replay_trace: Some(replay_trace),
            address_cache: HashMap::new(),
            address_buffer: String::new(),
        }
    }

    /// Create a new context with trace replay from a regular `ExecutionTrace`.
    pub fn with_execution_trace_replay(backend: B, replay_trace: &ExecutionTrace<B>) -> Self {
        let cow_trace = CowExecutionTrace::from_trace(replay_trace);
        Self::with_trace_replay(backend, cow_trace)
    }

    /// Enter a new scope.
    pub fn enter_scope(&mut self, name: &str) {
        self.address_stack.push(name.to_string());
    }

    /// Exit the current scope.
    pub fn exit_scope(&mut self) {
        self.address_stack.pop();
    }

    /// Execute within a scope.
    ///
    /// # Errors
    ///
    /// Returns an error if the closure returns an error.
    pub fn with_scope<T, F>(&mut self, name: &str, f: F) -> Result<T, ContextError>
    where
        F: FnOnce(&mut Self) -> Result<T, ContextError>,
    {
        self.enter_scope(name);
        let result = f(self);
        self.exit_scope();
        result
    }

    /// Clear the trace and caches.
    pub fn clear_trace(&mut self) {
        self.trace.clear(&self.backend);
        self.address_cache.clear();
    }

    /// Pre-warm the address cache with expected addresses.
    pub fn prewarm_cache(&mut self, expected_addresses: &[&str]) {
        for &addr in expected_addresses {
            self.address_cache.insert(addr.to_string(), addr.to_string());
        }
    }

    /// Returns cache hit ratio for performance monitoring.
    #[allow(clippy::cast_precision_loss)] // Acceptable for performance metrics
    pub fn cache_hit_ratio(&self) -> f64 {
        if self.address_cache.is_empty() {
            0.0
        } else {
            // This is a simplified metric; in practice, you'd track hits vs misses
            1.0 - (self.trace.len() as f64 / self.address_cache.len() as f64).min(1.0)
        }
    }

    /// Create a lightweight copy for proposal generation.
    ///
    /// This method now uses copy-on-write semantics for the trace,
    /// making it extremely efficient for MCMC proposals.
    #[must_use]
    pub fn propose_copy(&self) -> Self {
        // Use COW to create a cheap copy of the current trace
        let proposed_trace = self.trace.propose_copy();

        Self {
            backend: self.backend.clone(),
            trace: CowExecutionTrace::new(&self.backend),
            rng: Box::new(StdRng::from_os_rng()),
            address_stack: self.address_stack.clone(),
            replay_trace: Some(proposed_trace),
            address_cache: self.address_cache.clone(),
            address_buffer: String::new(),
        }
    }

    /// Gets the current total log probability.
    pub fn log_prob(&self) -> B::Tensor {
        self.trace.total_log_prob().clone()
    }

    /// Validates the current trace for numerical stability.
    ///
    /// # Errors
    ///
    /// Returns an error if any values or log probabilities are invalid.
    pub fn validate(&self) -> Result<(), ContextError> {
        self.trace
            .validate_numerical_stability(&self.backend)
            .map_err(ContextError::NumericalInstability)
    }
}

impl<B: ComputeBackend + Clone> ProbabilisticContext<B> for MCMCContext<B> {
    fn sample<D>(&mut self, address: &str, distribution: &D) -> Result<B::Tensor, ContextError>
    where
        D: Distribution<B>,
    {
        self.sample(address, distribution)
    }

    fn observe<D>(&mut self, address: &str, distribution: &D, observed_value: B::Tensor) -> Result<(), ContextError>
    where
        D: Distribution<B>,
    {
        self.observe(address, distribution, observed_value)
    }

    fn backend(&self) -> &B {
        self.backend()
    }

    fn enter_scope(&mut self, name: &str) {
        self.enter_scope(name);
    }

    fn exit_scope(&mut self) {
        self.exit_scope();
    }

    fn with_scope<T, F>(&mut self, name: &str, f: F) -> Result<T, ContextError>
    where
        F: FnOnce(&mut Self) -> Result<T, ContextError>,
    {
        self.with_scope(name, f)
    }

    fn execution_trace(&self) -> ExecutionTrace<B> {
        self.execution_trace()
    }

    fn log_prob(&self) -> Result<B::Tensor, ContextError> {
        Ok(self.log_prob())
    }

    fn clear_trace(&mut self) -> Result<(), ContextError> {
        self.clear_trace();
        Ok(())
    }
}
