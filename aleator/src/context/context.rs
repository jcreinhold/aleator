//! Core execution context implementation.

use super::error::ContextError;
use super::parameter_store::ParameterStore;
use super::trace::{ExecutionTrace, SampleSite};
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
    address_stack: Vec<String>,

    /// Optional trace to replay for deterministic execution.
    replay_trace: Option<ExecutionTrace<B>>,

    /// Optional parameter store for injected values.
    parameter_store: Option<ParameterStore<B>>,
}

// Ensure Context is Send + Sync
impl<B: ComputeBackend + Clone + Send + Sync> Send for Context<B> 
where B::Tensor: Send + Sync {}

impl<B: ComputeBackend + Clone + Send + Sync> Sync for Context<B> 
where B::Tensor: Send + Sync {}

impl<B: ComputeBackend + Clone> Context<B> {
    /// Creates a new context with a default RNG.
    pub fn new(backend: B) -> Self {
        Self {
            backend,
            trace: Arc::new(RwLock::new(ExecutionTrace::new())),
            rng: Box::new(StdRng::from_rng(&mut rand::thread_rng()).unwrap()),
            address_stack: Vec::new(),
            replay_trace: None,
            parameter_store: None,
        }
    }
    
    /// Get a reference to the backend.
    pub fn backend(&self) -> &B {
        &self.backend
    }
    
    /// Sample from a distribution.
    pub fn sample<D>(&mut self, address: &str, distribution: &D) -> Result<B::Tensor, ContextError>
    where
        D: Distribution<B>,
    {
        let full_address = self.make_address(address);
        
        // Check replay trace first
        if let Some(replay) = &self.replay_trace {
            if let Some(site) = replay.get(&full_address) {
                return Ok(site.value.clone());
            }
        }
        
        // Check parameter store
        if let Some(store) = &self.parameter_store {
            if let Some(value) = store.get(&full_address) {
                return Ok(value.clone());
            }
        }
        
        // Sample new value
        let value = distribution.sample(&mut self.rng);
        
        // Record in trace
        let site = SampleSite {
            address: full_address.clone(),
            value: value.clone(),
            distribution_type: std::any::type_name::<D>().to_string(),
        };
        
        self.trace.write().unwrap().add(site);
        
        Ok(value)
    }
    
    /// Observe a value from a distribution.
    pub fn observe<D>(
        &mut self,
        address: &str,
        distribution: &D,
        observed_value: B::Tensor,
    ) -> Result<(), ContextError>
    where
        D: Distribution<B>,
    {
        let full_address = self.make_address(address);
        
        // Record observation in trace
        let site = SampleSite {
            address: full_address,
            value: observed_value,
            distribution_type: std::any::type_name::<D>().to_string(),
        };
        
        self.trace.write().unwrap().add(site);
        
        Ok(())
    }
    
    /// Get the current trace.
    pub fn trace(&self) -> Arc<RwLock<ExecutionTrace<B>>> {
        Arc::clone(&self.trace)
    }
    
    /// Create a new context with trace replay.
    pub fn with_trace_replay(backend: B, replay_trace: ExecutionTrace<B>) -> Self {
        Self {
            backend,
            trace: Arc::new(RwLock::new(ExecutionTrace::new())),
            rng: Box::new(StdRng::from_rng(&mut rand::thread_rng()).unwrap()),
            address_stack: Vec::new(),
            replay_trace: Some(replay_trace),
            parameter_store: None,
        }
    }
    
    /// Create a new context with parameter store.
    pub fn with_parameters(backend: B, parameter_store: ParameterStore<B>) -> Self {
        Self {
            backend,
            trace: Arc::new(RwLock::new(ExecutionTrace::new())),
            rng: Box::new(StdRng::from_rng(&mut rand::thread_rng()).unwrap()),
            address_stack: Vec::new(),
            replay_trace: None,
            parameter_store: Some(parameter_store),
        }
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
    pub fn with_scope<T, F>(&mut self, name: &str, f: F) -> Result<T, ContextError>
    where
        F: FnOnce(&mut Self) -> Result<T, ContextError>,
    {
        self.enter_scope(name);
        let result = f(self);
        self.exit_scope();
        result
    }
    
    // Helper to build hierarchical addresses
    fn make_address(&self, local: &str) -> String {
        if self.address_stack.is_empty() {
            local.to_string()
        } else {
            format!("{}/{}", self.address_stack.join("/"), local)
        }
    }
}