//! SMC trace implementations and utilities.
//!
//! This module provides various trace implementations optimized for different use cases
//! in Sequential Monte Carlo algorithms:
//!
//! - `CompactSMCTrace`: Memory-efficient trace with inline storage for small models
//! - `CowTrace`: Copy-on-Write trace for efficient particle resampling
//! - `ImmutableTraceData`: Immutable trace storage for sharing between particles
//! - Trace generators for dynamic model support
//!
//! # Architecture
//!
//! The trace system is designed with performance as the primary goal:
//!
//! 1. **Memory efficiency**: Compact storage with inline capacity avoids allocations
//! 2. **Resampling optimization**: `CoW` traces enable O(1) cloning during resampling
//! 3. **Cache locality**: Related data is stored contiguously
//! 4. **Zero-copy operations**: Arena-based storage allows sharing without copying
//!
//! # SMC-Specific Trace Implementation
//!
//! ## Design Philosophy
//!
//! Unlike MCMC which modifies parameters in-place, SMC maintains populations
//! of particles that are frequently cloned during resampling. This trace is
//! optimized for:
//!
//! - Efficient cloning during resampling operations
//! - Complete state storage (both parameters and observations)
//! - Memory efficiency for large particle populations
//! - Fast lookup of parameter values during program execution
//!
//! ## Key Differences from MCMC `ExecutionTrace`
//!
//! 1. **Complete State**: Stores both parameters and observations since particles
//!    represent complete execution paths through the probabilistic program.
//!
//! 2. **Simpler Storage**: No need for proposal distributions or sophisticated
//!    update mechanisms - particles are immutable between resampling steps.
//!
//! 3. **Clone Optimization**: Designed for efficient cloning as this is the
//!    primary operation during resampling.

pub mod arena;
pub mod compact_trace;
pub mod cow_trace;
pub mod immutable_trace;
pub mod trace_backend;
pub mod trace_generator;

// Re-export main types
pub use arena::{ArenaRef, GenerationalArena};
pub use compact_trace::{CompactSMCTrace, CompactSite};
pub use cow_trace::{CowTrace, TraceArena};
pub use immutable_trace::{ImmutableTraceBuilder, ImmutableTraceData};
pub use trace_backend::TraceBackend;
pub use trace_generator::{EmptyGenerator, TimeIndexedGenerator, TraceGenerator};

use aleator_core::{Address, ContextError};
use fxhash::FxHashMap;
use std::cell::RefCell;

/// A recorded sample or observation in the execution trace.
#[derive(Clone, Debug)]
pub struct TraceSite {
    /// The address where this value was recorded
    pub address: Address,
    /// The sampled or observed value
    pub value: f64,
    /// Log probability contribution of this site
    pub log_prob: f64,
    /// Whether this is an observation (true) or sample (false)
    pub is_observation: bool,
}

/// Default generator that provides no values.
#[derive(Debug, Clone)]
struct NullGenerator;

impl TraceGenerator for NullGenerator {
    fn generate(&self, _: &Address) -> Option<(f64, f64)> {
        None
    }

    fn clone_box(&self) -> Box<dyn TraceGenerator> {
        Box::new(self.clone())
    }
}

/// SMC execution trace optimized for particle filtering with dynamic model support.
///
/// This trace uses lazy evaluation to support dynamic models where addresses
/// appear at different time steps. All traces are lazy by default for simplicity
/// and performance consistency.
#[derive(Debug)]
pub struct SMCTrace {
    /// Materialized values (explicitly sampled or observed).
    materialized: FxHashMap<Address, TraceSite>,

    /// Generator for addresses not yet materialized.
    generator: Box<dyn TraceGenerator>,

    /// Cache for generated values to avoid recomputation.
    /// Uses interior mutability for lazy evaluation.
    cache: RefCell<FxHashMap<Address, TraceSite>>,

    /// Total log probability of this trace.
    ///
    /// Sum of all site log probabilities for efficient weight calculation.
    total_log_prob: f64,
}

impl SMCTrace {
    /// Create a new empty trace.
    #[must_use]
    pub fn new() -> Self {
        Self::with_generator(Box::new(NullGenerator))
    }

    /// Create a trace with pre-allocated capacity.
    ///
    /// Use when the number of sites is known to avoid reallocation.
    #[must_use]
    #[allow(clippy::default_trait_access)]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            materialized: FxHashMap::with_capacity_and_hasher(capacity, Default::default()),
            generator: Box::new(NullGenerator),
            cache: RefCell::new(FxHashMap::default()),
            total_log_prob: 0.0,
        }
    }

    /// Create a new trace with a generator.
    ///
    /// The generator will be called to provide values for addresses not
    /// materialized in the trace.
    pub fn with_generator(generator: Box<dyn TraceGenerator>) -> Self {
        Self {
            materialized: FxHashMap::default(),
            generator,
            cache: RefCell::new(FxHashMap::default()),
            total_log_prob: 0.0,
        }
    }

    /// Set a new generator for this trace.
    ///
    /// This replaces the existing generator and clears the cache.
    pub fn set_generator(&mut self, generator: Box<dyn TraceGenerator>) {
        self.generator = generator;
        self.cache.borrow_mut().clear();
    }

    /// Add a sample site to the trace.
    ///
    /// # Errors
    ///
    /// Returns error if the address already exists in the trace.
    pub fn add_sample(&mut self, address: Address, value: f64, log_prob: f64) -> Result<(), ContextError> {
        if self.materialized.contains_key(&address) {
            return Err(ContextError::AddressReuse(address));
        }

        self.materialized.insert(
            address,
            TraceSite {
                address,
                value,
                log_prob,
                is_observation: false,
            },
        );
        self.total_log_prob += log_prob;

        Ok(())
    }

    /// Add an observation site to the trace.
    ///
    /// # Errors
    ///
    /// Returns error if the address already exists in the trace.
    pub fn add_observation(&mut self, address: Address, value: f64, log_prob: f64) -> Result<(), ContextError> {
        if self.materialized.contains_key(&address) {
            return Err(ContextError::AddressReuse(address));
        }

        self.materialized.insert(
            address,
            TraceSite {
                address,
                value,
                log_prob,
                is_observation: true,
            },
        );
        self.total_log_prob += log_prob;

        Ok(())
    }

    /// Get the value at an address if it exists.
    #[must_use]
    pub fn get(&self, address: &Address) -> Option<f64> {
        // Check materialized first
        if let Some(site) = self.materialized.get(address) {
            return Some(site.value);
        }

        // Check cache
        let mut cache_mut = self.cache.borrow_mut();
        if let Some(site) = cache_mut.get(address) {
            return Some(site.value);
        }

        // Try to generate
        if let Some((value, log_prob)) = self.generator.generate(address) {
            let site = TraceSite {
                address: *address,
                value,
                log_prob,
                is_observation: false,
            };
            cache_mut.insert(*address, site);
            Some(value)
        } else {
            None
        }
    }

    /// Get a site by address.
    #[must_use]
    pub fn get_site(&self, address: &Address) -> Option<&TraceSite> {
        self.materialized.get(address)
    }

    /// Get the total log probability.
    #[must_use]
    pub const fn total_log_prob(&self) -> f64 {
        self.total_log_prob
    }

    /// Get the number of materialized sites in the trace.
    #[must_use]
    pub fn len(&self) -> usize {
        self.materialized.len()
    }

    /// Check if the trace has no materialized sites.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.materialized.is_empty()
    }

    /// Iterate over all materialized sites.
    pub fn sites(&self) -> impl Iterator<Item = &TraceSite> {
        self.materialized.values()
    }

    /// Clear the trace for reuse.
    ///
    /// Retains allocated capacity to avoid reallocation.
    pub fn clear(&mut self) {
        self.materialized.clear();
        self.cache.borrow_mut().clear();
        self.total_log_prob = 0.0;
    }
}

impl Clone for SMCTrace {
    fn clone(&self) -> Self {
        Self {
            materialized: self.materialized.clone(),
            generator: self.generator.clone_box(),
            cache: RefCell::new(self.cache.borrow().clone()),
            total_log_prob: self.total_log_prob,
        }
    }
}

impl Default for SMCTrace {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::indexing_slicing, clippy::unwrap_used)]

    use super::*;
    use aleator_core::{IntoAddress, auto};

    #[test]
    fn test_trace_operations() {
        let mut trace = SMCTrace::new();

        // Add sample
        trace.add_sample(auto().into_address(), 1.5, -0.5).unwrap();
        assert_eq!(trace.len(), 1);
        assert!((trace.total_log_prob() - (-0.5)).abs() < f64::EPSILON);

        // Add observation
        trace.add_observation(auto().into_address(), 2.0, -1.0).unwrap();
        assert_eq!(trace.len(), 2);
        assert!((trace.total_log_prob() - (-1.5)).abs() < f64::EPSILON);

        // Verify sites
        let sites: Vec<_> = trace.sites().collect();
        assert_eq!(sites.len(), 2);
        assert!(!sites[0].is_observation);
        assert!(sites[1].is_observation);
    }

    #[test]
    fn test_address_reuse_error() {
        let mut trace = SMCTrace::new();
        let addr = auto().into_address();

        trace.add_sample(addr, 1.0, 0.0).unwrap();

        // Should error on reuse
        let result = trace.add_sample(addr, 2.0, 0.0);
        assert!(matches!(result, Err(ContextError::AddressReuse(_))));
    }

    #[test]
    fn test_efficient_cloning() {
        let mut trace = SMCTrace::new();

        // Add multiple sites
        for i in 0..10 {
            trace
                .add_sample(format!("x{i}").into_address(), f64::from(i), -0.1)
                .unwrap();
        }

        // Clone should be efficient
        let cloned = trace.clone();
        assert_eq!(cloned.len(), trace.len());
        assert!((cloned.total_log_prob() - trace.total_log_prob()).abs() < f64::EPSILON);
    }
}
