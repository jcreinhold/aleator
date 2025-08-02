//! Trait abstraction for SMC trace backends.
//!
//! This module provides a common interface for different trace implementations,
//! allowing the SMC algorithm to work with either the original `CompactSMCTrace`
//! or the new `CowTrace` without code duplication.

use super::compact_trace::CompactSite;
use super::trace_generator::TraceGenerator;
use aleator_core::{Address, ContextError};
use std::fmt::Debug;
use std::sync::Arc;

/// Common interface for SMC trace implementations.
///
/// This trait defines the minimal set of operations required by the SMC
/// algorithm, allowing different backend implementations to be swapped
/// transparently.
pub trait TraceBackend: Clone + Debug + Send + 'static {
    /// Add a sample site to the trace.
    ///
    /// # Errors
    ///
    /// Returns an error if the address already exists in the trace.
    fn add_sample(&mut self, address: Address, value: f64, log_prob: f64) -> Result<(), ContextError>;

    /// Add an observation site to the trace.
    ///
    /// # Errors
    ///
    /// Returns an error if the address already exists in the trace.
    fn add_observation(&mut self, address: Address, value: f64, log_prob: f64) -> Result<(), ContextError>;

    /// Get the value at an address if it exists.
    fn get(&self, address: &Address) -> Option<f64>;

    /// Get the total log probability.
    fn total_log_prob(&self) -> f64;

    /// Get the observation log probability.
    fn observation_log_prob(&self) -> f64;

    /// Get the number of sites in the trace.
    fn len(&self) -> usize;

    /// Check if the trace is empty.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Clear the trace for reuse.
    fn clear(&mut self);

    /// Set a trace generator for dynamic models (optional).
    ///
    /// Not all backends may support this feature.
    fn set_generator(&mut self, _generator: Box<dyn TraceGenerator>) {
        // Default: no-op for backends that don't support generators
    }

    /// Get site data by address (optional).
    ///
    /// This is used for more detailed trace inspection.
    fn get_site(&self, _address: &Address) -> Option<CompactSite> {
        None
    }

    /// Create a new empty trace of this type.
    fn new() -> Self;
}

/// Extension trait for trace backends that support efficient cloning.
///
/// This trait can be used to optimize resampling for backends that
/// provide O(1) cloning, like `CowTrace`.
pub trait EfficientClone: TraceBackend {
    /// Returns true if this backend supports O(1) cloning.
    ///
    /// This hint allows the resampling algorithm to choose
    /// optimal strategies.
    fn has_efficient_clone() -> bool {
        false
    }
}

/// Factory trait for creating trace backends.
///
/// This allows the SMC algorithm to create new traces without
/// knowing the concrete type at compile time.
pub trait TraceFactory: Send + Sync + 'static {
    /// The concrete trace type produced by this factory.
    type Trace: TraceBackend;

    /// Create a new empty trace.
    fn create(&self) -> Self::Trace;

    /// Create a trace with pre-allocated capacity.
    fn create_with_capacity(&self, _capacity: usize) -> Self::Trace {
        // Default implementation ignores capacity
        self.create()
    }
}

// Re-export for convenience
pub use super::compact_trace::CompactSMCTrace;
pub use super::cow_trace::CowTrace;

/// Implementation of `TraceBackend` for `CompactSMCTrace`
impl TraceBackend for CompactSMCTrace {
    fn add_sample(&mut self, address: Address, value: f64, log_prob: f64) -> Result<(), ContextError> {
        self.add_sample(address, value, log_prob)
    }

    fn add_observation(&mut self, address: Address, value: f64, log_prob: f64) -> Result<(), ContextError> {
        self.add_observation(address, value, log_prob)
    }

    fn get(&self, address: &Address) -> Option<f64> {
        self.get(address)
    }

    fn total_log_prob(&self) -> f64 {
        self.total_log_prob()
    }

    fn observation_log_prob(&self) -> f64 {
        self.observation_log_prob()
    }

    fn len(&self) -> usize {
        self.len()
    }

    fn clear(&mut self) {
        self.clear();
    }

    fn set_generator(&mut self, generator: Box<dyn TraceGenerator>) {
        self.set_generator(generator);
    }

    fn get_site(&self, address: &Address) -> Option<CompactSite> {
        self.get_site(address)
    }

    fn new() -> Self {
        Self::new()
    }
}

/// Factory for `CompactSMCTrace`
pub struct CompactTraceFactory;

impl TraceFactory for CompactTraceFactory {
    type Trace = CompactSMCTrace;

    fn create(&self) -> Self::Trace {
        CompactSMCTrace::new()
    }

    fn create_with_capacity(&self, capacity: usize) -> Self::Trace {
        CompactSMCTrace::with_capacity(capacity)
    }
}

use super::cow_trace::TraceArena;

/// Implementation of `TraceBackend` for `CowTrace`
impl TraceBackend for CowTrace {
    fn add_sample(&mut self, address: Address, value: f64, log_prob: f64) -> Result<(), ContextError> {
        self.add_sample(address, value, log_prob)
    }

    fn add_observation(&mut self, address: Address, value: f64, log_prob: f64) -> Result<(), ContextError> {
        self.add_observation(address, value, log_prob)
    }

    fn get(&self, address: &Address) -> Option<f64> {
        self.get(address)
    }

    fn total_log_prob(&self) -> f64 {
        self.total_log_prob()
    }

    fn observation_log_prob(&self) -> f64 {
        self.observation_log_prob()
    }

    fn len(&self) -> usize {
        self.len()
    }

    fn clear(&mut self) {
        self.clear();
    }

    fn set_generator(&mut self, generator: Box<dyn TraceGenerator>) {
        self.set_generator(generator);
    }

    fn get_site(&self, address: &Address) -> Option<CompactSite> {
        self.get_site(address)
    }

    fn new() -> Self {
        Self::new()
    }
}

/// `CowTrace` supports efficient O(1) cloning
impl EfficientClone for CowTrace {
    fn has_efficient_clone() -> bool {
        true
    }
}

/// Factory for `CowTrace` with shared arena
pub struct CowTraceFactory {
    arena: Arc<TraceArena>,
}

impl CowTraceFactory {
    /// Create a new factory with a default arena.
    pub fn new() -> Self {
        Self {
            arena: Arc::new(TraceArena::new()),
        }
    }

    /// Create a new factory with a specific arena capacity.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            arena: Arc::new(TraceArena::with_capacity(capacity)),
        }
    }
}

impl Default for CowTraceFactory {
    fn default() -> Self {
        Self::new()
    }
}

impl TraceFactory for CowTraceFactory {
    type Trace = CowTrace;

    fn create(&self) -> Self::Trace {
        CowTrace::new_with_arena(Arc::clone(&self.arena))
    }

    fn create_with_capacity(&self, _capacity: usize) -> Self::Trace {
        // CowTrace doesn't need per-trace capacity since it uses the arena
        self.create()
    }
}
