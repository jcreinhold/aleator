//! Core execution context implementation.

use super::error::ContextError;
use super::parameter_store::ParameterStore;
use super::trace::{ExecutionTrace, SampleSite};
use super::traits::ProbabilisticContext;
use crate::address::{Address, AddressInterner};
use aleator_core::backend::ComputeBackend;
use aleator_core::distributions::Distribution;
use rand::rngs::StdRng;
use rand::{RngCore, SeedableRng};
use std::sync::{Arc, RwLock};

/// Program state encapsulating trace and random number generation.
///
/// IMPORTANT: Must be thread-safe for parallel inference!
pub struct Context<B: ComputeBackend + Clone> {
    /// The backend instance
    backend: B,

    /// The execution trace, wrapped for thread-safe access.
    trace: Arc<RwLock<ExecutionTrace<B>>>,

    /// Random number generator (each thread gets its own).
    rng: Box<dyn RngCore + Send>,

    /// Stack of address components for hierarchical naming.
    address_stack: Vec<Address>,

    /// Optional trace to replay for deterministic execution.
    replay_trace: Option<ExecutionTrace<B>>,

    /// Optional parameter store for injected values.
    parameter_store: Option<ParameterStore<B>>,

    /// Address interner for dynamic addresses.
    interner: AddressInterner,
}

// Ensure Context is Send + Sync
unsafe impl<B: ComputeBackend + Clone + Send + Sync> Send for Context<B> where B::Tensor: Send + Sync {}

unsafe impl<B: ComputeBackend + Clone + Send + Sync> Sync for Context<B> where B::Tensor: Send + Sync {}

impl<B: ComputeBackend + Clone> Context<B> {
    /// Creates a new context with a default RNG.
    pub fn new(backend: B) -> Self {
        let trace = ExecutionTrace::new(&backend);
        Self {
            backend,
            trace: Arc::new(RwLock::new(trace)),
            rng: Box::new(StdRng::from_os_rng()),
            address_stack: Vec::new(),
            replay_trace: None,
            parameter_store: None,
            interner: AddressInterner::new(),
        }
    }

    /// Creates a new context with a seeded RNG.
    pub fn with_seed(backend: B, seed: u64) -> Self {
        let trace = ExecutionTrace::new(&backend);
        Self {
            backend,
            trace: Arc::new(RwLock::new(trace)),
            rng: Box::new(StdRng::seed_from_u64(seed)),
            address_stack: Vec::new(),
            replay_trace: None,
            parameter_store: None,
            interner: AddressInterner::new(),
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
    ///
    /// # Panics
    ///
    /// May panic if the trace lock is poisoned.
    pub fn sample<D>(&mut self, address: &str, distribution: &D) -> Result<B::Tensor, ContextError>
    where
        D: Distribution<B>,
    {
        let full_address = self.make_address(address);

        // Check replay trace first
        if let Some(replay) = &self.replay_trace {
            if let Some(site) = replay.get(&full_address) {
                let value = site.value.clone();
                let log_prob = distribution.log_prob(&value);

                // Record in current trace
                let dist_info = distribution.dist_info();
                let site = SampleSite {
                    address: full_address.clone(),
                    value: value.clone(),
                    log_prob,
                    distribution_type: dist_info.type_name,
                    is_observed: false,
                };

                self.trace.write().unwrap().add(site, &self.backend);

                return Ok(value);
            }
        }

        // Check parameter store
        if let Some(store) = &self.parameter_store {
            let address_str = format!("{full_address}");
            if let Some(value) = store.get(&address_str) {
                let log_prob = distribution.log_prob(value);

                // Record in trace
                let dist_info = distribution.dist_info();
                let site = SampleSite {
                    address: full_address,
                    value: value.clone(),
                    log_prob,
                    distribution_type: dist_info.type_name,
                    is_observed: false,
                };

                self.trace.write().unwrap().add(site, &self.backend);

                return Ok(value.clone());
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

        self.trace.write().unwrap().add(site, &self.backend);

        Ok(value)
    }

    /// Observe a value from a distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if the observation process fails.
    ///
    /// # Panics
    ///
    /// May panic if the trace lock is poisoned.
    pub fn observe<D>(&mut self, address: &str, distribution: &D, observed_value: B::Tensor) -> Result<(), ContextError>
    where
        D: Distribution<B>,
    {
        let full_address = self.make_address(address);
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

        self.trace.write().unwrap().add(site, &self.backend);

        Ok(())
    }

    /// Zero-allocation sampling for static addresses.
    ///
    /// This method avoids string allocation by using a compile-time static string.
    ///
    /// # Errors
    ///
    /// Returns an error if the sampling process fails.
    ///
    /// # Panics
    ///
    /// May panic if the trace lock is poisoned.
    pub fn sample_static<D>(&mut self, address: &'static str, distribution: &D) -> Result<B::Tensor, ContextError>
    where
        D: Distribution<B>,
    {
        // Use the static address directly for zero allocation
        let addr = Address::static_addr(address);
        let full_address = self.make_address_from_addr(addr);

        // Check replay trace first
        if let Some(replay) = &self.replay_trace {
            if let Some(site) = replay.get(&full_address) {
                let value = site.value.clone();
                let log_prob = distribution.log_prob(&value);

                // Record in current trace
                let dist_info = distribution.dist_info();
                let site = SampleSite {
                    address: full_address.clone(),
                    value: value.clone(),
                    log_prob,
                    distribution_type: dist_info.type_name,
                    is_observed: false,
                };

                self.trace.write().unwrap().add(site, &self.backend);

                return Ok(value);
            }
        }

        // Check parameter store
        if let Some(store) = &self.parameter_store {
            let address_str = format!("{full_address}");
            if let Some(value) = store.get(&address_str) {
                let log_prob = distribution.log_prob(value);

                // Record in trace
                let dist_info = distribution.dist_info();
                let site = SampleSite {
                    address: full_address,
                    value: value.clone(),
                    log_prob,
                    distribution_type: dist_info.type_name,
                    is_observed: false,
                };

                self.trace.write().unwrap().add(site, &self.backend);

                return Ok(value.clone());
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

        self.trace.write().unwrap().add(site, &self.backend);

        Ok(value)
    }

    /// Efficient indexed sampling for loops.
    ///
    /// This method avoids string allocation by using a base address and numeric index.
    ///
    /// # Errors
    ///
    /// Returns an error if the sampling process fails.
    ///
    /// # Panics
    ///
    /// May panic if the trace lock is poisoned.
    pub fn sample_indexed<D>(
        &mut self,
        base: &'static str,
        index: u32,
        distribution: &D,
    ) -> Result<B::Tensor, ContextError>
    where
        D: Distribution<B>,
    {
        // Create indexed address directly for zero allocation
        let base_addr = Address::static_addr(base);
        let full_base = self.make_address_from_addr(base_addr);
        let indexed_addr = Address::indexed(full_base, index);

        // Check replay trace first
        if let Some(replay) = &self.replay_trace {
            if let Some(site) = replay.get(&indexed_addr) {
                let value = site.value.clone();
                let log_prob = distribution.log_prob(&value);

                // Record in current trace
                let dist_info = distribution.dist_info();
                let site = SampleSite {
                    address: indexed_addr.clone(),
                    value: value.clone(),
                    log_prob,
                    distribution_type: dist_info.type_name,
                    is_observed: false,
                };

                self.trace.write().unwrap().add(site, &self.backend);

                return Ok(value);
            }
        }

        // Check parameter store
        if let Some(store) = &self.parameter_store {
            let address_str = format!("{indexed_addr}");
            if let Some(value) = store.get(&address_str) {
                let log_prob = distribution.log_prob(value);

                // Record in trace
                let dist_info = distribution.dist_info();
                let site = SampleSite {
                    address: indexed_addr,
                    value: value.clone(),
                    log_prob,
                    distribution_type: dist_info.type_name,
                    is_observed: false,
                };

                self.trace.write().unwrap().add(site, &self.backend);

                return Ok(value.clone());
            }
        }

        // Sample new value
        let value = distribution.sample(&mut self.rng);
        let log_prob = distribution.log_prob(&value);

        // Record in trace
        let dist_info = distribution.dist_info();
        let site = SampleSite {
            address: indexed_addr,
            value: value.clone(),
            log_prob,
            distribution_type: dist_info.type_name,
            is_observed: false,
        };

        self.trace.write().unwrap().add(site, &self.backend);

        Ok(value)
    }

    /// Zero-allocation observation for static addresses.
    ///
    /// This method avoids string allocation by using a compile-time static string.
    ///
    /// # Errors
    ///
    /// Returns an error if the observation process fails.
    ///
    /// # Panics
    ///
    /// May panic if the trace lock is poisoned.
    pub fn observe_static<D>(
        &mut self,
        address: &'static str,
        distribution: &D,
        observed_value: B::Tensor,
    ) -> Result<(), ContextError>
    where
        D: Distribution<B>,
    {
        // Use the static address directly for zero allocation
        let addr = Address::static_addr(address);
        let full_address = self.make_address_from_addr(addr);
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

        self.trace.write().unwrap().add(site, &self.backend);

        Ok(())
    }

    /// Efficient indexed observation for loops.
    ///
    /// This method avoids string allocation by using a base address and numeric index.
    ///
    /// # Errors
    ///
    /// Returns an error if the observation process fails.
    ///
    /// # Panics
    ///
    /// May panic if the trace lock is poisoned.
    pub fn observe_indexed<D>(
        &mut self,
        base: &'static str,
        index: u32,
        distribution: &D,
        observed_value: B::Tensor,
    ) -> Result<(), ContextError>
    where
        D: Distribution<B>,
    {
        // Create indexed address directly for zero allocation
        let base_addr = Address::static_addr(base);
        let full_base = self.make_address_from_addr(base_addr);
        let indexed_addr = Address::indexed(full_base, index);
        let log_prob = distribution.log_prob(&observed_value);

        // Record observation in trace
        let dist_info = distribution.dist_info();
        let site = SampleSite {
            address: indexed_addr,
            value: observed_value,
            log_prob,
            distribution_type: dist_info.type_name,
            is_observed: true,
        };

        self.trace.write().unwrap().add(site, &self.backend);

        Ok(())
    }

    /// Get the current trace.
    pub fn trace(&self) -> Arc<RwLock<ExecutionTrace<B>>> {
        Arc::clone(&self.trace)
    }

    /// Create a new context with trace replay.
    pub fn with_trace_replay(backend: B, replay_trace: ExecutionTrace<B>) -> Self {
        let trace = ExecutionTrace::new(&backend);
        Self {
            backend,
            trace: Arc::new(RwLock::new(trace)),
            rng: Box::new(StdRng::from_os_rng()),
            address_stack: Vec::new(),
            replay_trace: Some(replay_trace),
            parameter_store: None,
            interner: AddressInterner::new(),
        }
    }

    /// Create a new context with parameter store.
    pub fn with_parameters(backend: B, parameter_store: ParameterStore<B>) -> Self {
        let trace = ExecutionTrace::new(&backend);
        Self {
            backend,
            trace: Arc::new(RwLock::new(trace)),
            rng: Box::new(StdRng::from_os_rng()),
            address_stack: Vec::new(),
            replay_trace: None,
            parameter_store: Some(parameter_store),
            interner: AddressInterner::new(),
        }
    }

    /// Enter a new scope.
    pub fn enter_scope(&mut self, name: &str) {
        let interned_id = self.interner.intern(name);
        let addr = Address::Interned(interned_id);
        self.address_stack.push(addr);
    }

    /// Exit the current scope.
    pub fn exit_scope(&mut self) {
        self.address_stack.pop();
    }

    /// Execute within a scope.
    ///
    /// # Errors
    ///
    /// Returns an error if the closure execution fails.
    pub fn with_scope<T, F>(&mut self, name: &str, f: F) -> Result<T, ContextError>
    where
        F: FnOnce(&mut Self) -> Result<T, ContextError>,
    {
        self.enter_scope(name);
        let result = f(self);
        self.exit_scope();
        result
    }

    /// Clears the execution trace.
    ///
    /// # Errors
    ///
    /// Returns an error if the lock is poisoned.
    pub fn clear_trace(&mut self) -> Result<(), ContextError> {
        let backend = self.backend.clone();
        self.trace
            .write()
            .map_err(|_| ContextError::InvalidState("Failed to acquire write lock".to_string()))?
            .clear(&backend);
        Ok(())
    }

    /// Gets the current total log probability.
    ///
    /// # Errors
    ///
    /// Returns an error if the lock is poisoned.
    pub fn log_prob(&self) -> Result<B::Tensor, ContextError> {
        self.trace
            .read()
            .map_err(|_| ContextError::InvalidState("Failed to acquire read lock".to_string()))
            .map(|guard| guard.total_log_prob().clone())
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
            .validate_numerical_stability(&self.backend)
            .map_err(ContextError::NumericalInstability)
    }

    // Helper to build hierarchical addresses from strings (backward compatibility)
    fn make_address(&mut self, local: &str) -> Address {
        let local_interned = self.interner.intern(local);
        let local_addr = Address::Interned(local_interned);
        self.make_address_from_addr(local_addr)
    }

    // Helper to build hierarchical addresses from Address types
    fn make_address_from_addr(&self, local: Address) -> Address {
        if self.address_stack.is_empty() {
            local
        } else {
            // Build hierarchical address from stack
            let mut result = local;
            for parent in self.address_stack.iter().rev() {
                result = Address::hierarchical(parent.clone(), result);
            }
            result
        }
    }
}

impl<B: ComputeBackend + Clone> ProbabilisticContext<B> for Context<B> {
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
        self.trace.read().unwrap().clone()
    }

    fn log_prob(&self) -> Result<B::Tensor, ContextError> {
        self.log_prob()
    }

    fn clear_trace(&mut self) -> Result<(), ContextError> {
        self.clear_trace()
    }
}
