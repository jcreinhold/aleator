//! Copy-on-Write (`CoW`) trace implementation for efficient particle resampling.
//!
//! This module provides a `CoW` wrapper around immutable trace data that enables
//! O(1) cloning during resampling while deferring actual copying until mutation.
//!
//! # Design Rationale
//!
//! During SMC resampling, particles are cloned but often not modified immediately.
//! The `CoW` design exploits this pattern by:
//!
//! 1. Sharing immutable base traces via arena references
//! 2. Tracking modifications in a separate delta structure
//! 3. Materializing full traces only when necessary
//! 4. Providing transparent access through the same interface

use super::arena::{ArenaRef, GenerationalArena};
use super::compact_trace::CompactSite;
use super::immutable_trace::{ImmutableTraceBuilder, ImmutableTraceData};
use super::trace_generator::TraceGenerator;
use aleator_core::{Address, ContextError};
use fxhash::FxHashMap;
use smallvec::SmallVec;
use std::cell::Cell;
use std::sync::Arc;
use std::sync::RwLock;
use tracing::{debug, trace};

/// Delta tracking for `CoW` trace modifications.
///
/// This structure tracks changes made to a trace after cloning,
/// allowing the base trace to remain immutable and shared.
#[derive(Debug, Clone)]
struct TraceDelta {
    /// Modified sites by their index in the base trace.
    /// Uses `SmallVec` to avoid allocation for small modifications.
    #[allow(dead_code)] // TODO: Implement modification tracking
    modified_sites: SmallVec<[(u32, CompactSite); 8]>,

    /// New sites added after the base trace was created.
    /// Stores address, site data, and observation flag.
    new_sites: Vec<(Address, CompactSite, bool)>,

    /// Address lookup for new sites.
    new_address_index: FxHashMap<Address, usize>,

    /// Change in total log probability from modifications.
    log_prob_delta: f64,

    /// Change in observation log probability from modifications.
    obs_log_prob_delta: f64,
}

impl TraceDelta {
    /// Create a new empty delta.
    #[allow(dead_code)] // TODO: Use when implementing site modifications
    fn new() -> Self {
        Self {
            modified_sites: SmallVec::new(),
            new_sites: Vec::new(),
            new_address_index: FxHashMap::default(),
            log_prob_delta: 0.0,
            obs_log_prob_delta: 0.0,
        }
    }

    /// Pre-allocate capacity for expected modifications.
    fn with_capacity(capacity: usize) -> Self {
        Self {
            modified_sites: SmallVec::new(),
            new_sites: Vec::with_capacity(capacity),
            new_address_index: FxHashMap::with_capacity_and_hasher(capacity, fxhash::FxBuildHasher::default()),
            log_prob_delta: 0.0,
            obs_log_prob_delta: 0.0,
        }
    }
}

/// Arena for storing immutable trace data.
///
/// This is a thread-safe wrapper around the generational arena that allows
/// multiple particles to share trace data efficiently.
#[derive(Debug)]
pub struct TraceArena {
    /// The underlying arena storage.
    /// We store Arc to allow safe sharing of references.
    arena: RwLock<GenerationalArena<Arc<ImmutableTraceData>>>,

    /// Statistics for monitoring.
    stats: RwLock<ArenaStats>,
}

/// Statistics for arena usage monitoring.
#[derive(Debug, Default)]
struct ArenaStats {
    /// Number of traces currently stored.
    traces_stored: usize,

    /// Number of trace materializations performed.
    #[allow(dead_code)] // TODO: Track when implementing materialization
    materializations: u64,

    /// Number of `CoW` clones created.
    #[allow(dead_code)] // TODO: Track when implementing cloning metrics
    cow_clones: u64,
}

impl TraceArena {
    /// Create a new trace arena with default capacity.
    pub fn new() -> Self {
        Self::with_capacity(1024)
    }

    /// Create a new trace arena with specified capacity.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            arena: RwLock::new(GenerationalArena::with_capacity(capacity)),
            stats: RwLock::new(ArenaStats::default()),
        }
    }

    /// Store an immutable trace in the arena.
    pub fn insert(&self, trace: ImmutableTraceData) -> ArenaRef {
        let mut arena = self.arena.write().unwrap_or_else(|e| {
            // If lock is poisoned, we can still use it after clearing the poison
            // since our data structure maintains its invariants even if a thread panicked
            e.into_inner()
        });
        let handle = arena.insert(Arc::new(trace));
        let arena_len = arena.len();
        drop(arena); // Drop the lock early to avoid contention

        let mut stats = self.stats.write().unwrap_or_else(std::sync::PoisonError::into_inner);
        stats.traces_stored = arena_len;
        drop(stats); // Drop the lock early

        trace!("Stored trace in arena: {:?}", handle);
        handle
    }

    /// Get a trace from the arena.
    ///
    /// Returns a cloned Arc to the trace data if it exists.
    pub fn get(&self, handle: ArenaRef) -> Option<Arc<ImmutableTraceData>> {
        let arena = self.arena.read().unwrap_or_else(|e| {
            // If lock is poisoned, we can still read from it
            e.into_inner()
        });
        arena.get(handle).cloned()
    }

    /// Remove a trace from the arena.
    pub fn remove(&self, handle: ArenaRef) -> Option<Arc<ImmutableTraceData>> {
        let mut arena = self.arena.write().unwrap_or_else(std::sync::PoisonError::into_inner);
        let trace = arena.remove(handle);

        if trace.is_some() {
            let arena_len = arena.len();
            drop(arena); // Drop lock early

            let mut stats = self.stats.write().unwrap_or_else(std::sync::PoisonError::into_inner);
            stats.traces_stored = arena_len;
        }

        trace
    }

    /// Clear all traces from the arena.
    pub fn clear(&self) {
        let mut arena = self.arena.write().unwrap_or_else(std::sync::PoisonError::into_inner);
        arena.clear();
        drop(arena); // Drop lock early

        let mut stats = self.stats.write().unwrap_or_else(std::sync::PoisonError::into_inner);
        stats.traces_stored = 0;
    }
}

impl Default for TraceArena {
    fn default() -> Self {
        Self::new()
    }
}

/// Copy-on-Write trace implementation.
///
/// This trace type provides O(1) cloning by sharing immutable base data
/// and tracking modifications separately. The trace behaves identically
/// to a regular trace from the user's perspective.
#[derive(Debug)]
pub struct CowTrace {
    /// Reference to immutable base trace in arena (if any).
    base: Option<ArenaRef>,

    /// Lazy modifications applied on top of base.
    delta: Option<Box<TraceDelta>>,

    /// Reference to the arena for trace storage.
    arena: Arc<TraceArena>,

    /// Trace generator for dynamic addresses.
    generator: Option<Box<dyn TraceGenerator>>,

    /// Cached total log probability.
    /// None means it needs to be recomputed.
    cached_total_log_prob: Cell<Option<f64>>,

    /// Cached observation log probability.
    cached_obs_log_prob: Cell<Option<f64>>,
}

impl CowTrace {
    /// Create a new empty `CoW` trace with a default arena.
    pub fn new() -> Self {
        Self::new_with_arena(Arc::new(TraceArena::new()))
    }

    /// Create a new empty `CoW` trace with a shared arena.
    pub fn new_with_arena(arena: Arc<TraceArena>) -> Self {
        Self {
            base: None,
            delta: None,
            arena,
            generator: None,
            cached_total_log_prob: Cell::new(Some(0.0)),
            cached_obs_log_prob: Cell::new(Some(0.0)),
        }
    }

    /// Create a `CoW` trace from an existing base.
    pub fn from_base(arena: Arc<TraceArena>, base: ArenaRef) -> Self {
        let (total_log_prob, obs_log_prob) = if let Some(base_trace) = arena.get(base) {
            (base_trace.total_log_prob(), base_trace.observation_log_prob())
        } else {
            (0.0, 0.0)
        };

        Self {
            base: Some(base),
            delta: None,
            arena,
            generator: None,
            cached_total_log_prob: Cell::new(Some(total_log_prob)),
            cached_obs_log_prob: Cell::new(Some(obs_log_prob)),
        }
    }

    /// Set a trace generator for dynamic addresses.
    pub fn set_generator(&mut self, generator: Box<dyn TraceGenerator>) {
        self.generator = Some(generator);
    }

    /// Add a sample site to the trace.
    ///
    /// This creates a delta if one doesn't exist, avoiding modification
    /// of the base trace.
    ///
    /// # Errors
    ///
    /// Returns an error if the address already exists in the trace.
    pub fn add_sample(&mut self, address: Address, value: f64, log_prob: f64) -> Result<(), ContextError> {
        // Check if address already exists
        if self.contains_address(&address) {
            return Err(ContextError::AddressReuse(address));
        }

        // Ensure we have a delta
        let delta = self.delta.get_or_insert_with(|| Box::new(TraceDelta::with_capacity(8)));

        // Add to new sites
        let index = delta.new_sites.len();
        delta.new_sites.push((address, CompactSite { value, log_prob }, false));
        delta.new_address_index.insert(address, index);
        delta.log_prob_delta += log_prob;

        // Invalidate caches
        self.cached_total_log_prob.set(None);
        self.cached_obs_log_prob.set(None);

        trace!(
            "Added sample to CoW trace: {} = {} (log_prob: {})",
            address, value, log_prob
        );

        Ok(())
    }

    /// Add an observation site to the trace.
    ///
    /// # Errors
    ///
    /// Returns an error if the address already exists in the trace.
    pub fn add_observation(&mut self, address: Address, value: f64, log_prob: f64) -> Result<(), ContextError> {
        // Check if address already exists
        if self.contains_address(&address) {
            return Err(ContextError::AddressReuse(address));
        }

        // Ensure we have a delta
        let delta = self.delta.get_or_insert_with(|| Box::new(TraceDelta::with_capacity(8)));

        // Add to new sites
        let index = delta.new_sites.len();
        delta.new_sites.push((address, CompactSite { value, log_prob }, true));
        delta.new_address_index.insert(address, index);
        delta.log_prob_delta += log_prob;
        delta.obs_log_prob_delta += log_prob;

        // Invalidate caches
        self.cached_total_log_prob.set(None);
        self.cached_obs_log_prob.set(None);

        trace!(
            "Added observation to CoW trace: {} = {} (log_prob: {})",
            address, value, log_prob
        );

        Ok(())
    }

    /// Get site data by address.
    pub fn get_site(&self, address: &Address) -> Option<CompactSite> {
        // Check delta first (new sites)
        if let Some(delta) = &self.delta {
            if let Some(&index) = delta.new_address_index.get(address) {
                return delta.new_sites.get(index).map(|(_, site, _)| *site);
            }
        }

        // Check base trace
        if let Some(base_ref) = self.base {
            if let Some(base) = self.arena.get(base_ref) {
                return base.get_site(address);
            }
        }

        // Try generator
        if let Some(generator) = &self.generator {
            if let Some((value, log_prob)) = generator.generate(address) {
                return Some(CompactSite { value, log_prob });
            }
        }

        None
    }

    /// Get the value at an address if it exists.
    ///
    /// This checks modifications first, then base trace, then generator.
    pub fn get(&self, address: &Address) -> Option<f64> {
        // Check delta first (new sites)
        if let Some(delta) = &self.delta {
            if let Some(&index) = delta.new_address_index.get(address) {
                return delta.new_sites.get(index).map(|(_, site, _)| site.value);
            }

            // Check modified sites if we have base
            if let Some(base_ref) = self.base {
                if let Some(_base) = self.arena.get(base_ref) {
                    // TODO: Check if site was modified in delta
                    // For now, fall through to base
                }
            }
        }

        // Check base trace
        if let Some(base_ref) = self.base {
            if let Some(base) = self.arena.get(base_ref) {
                if let Some(value) = base.get(address) {
                    return Some(value);
                }
            }
        }

        // Try generator
        if let Some(generator) = &self.generator {
            if let Some((value, _log_prob)) = generator.generate(address) {
                return Some(value);
            }
        }

        None
    }

    /// Get the total log probability.
    pub fn total_log_prob(&self) -> f64 {
        if let Some(cached) = self.cached_total_log_prob.get() {
            return cached;
        }

        let mut total = 0.0;

        // Add base log prob
        if let Some(base_ref) = self.base {
            if let Some(base) = self.arena.get(base_ref) {
                total += base.total_log_prob();
            }
        }

        // Add delta
        if let Some(delta) = &self.delta {
            total += delta.log_prob_delta;
        }

        self.cached_total_log_prob.set(Some(total));
        total
    }

    /// Get the observation log probability.
    pub fn observation_log_prob(&self) -> f64 {
        if let Some(cached) = self.cached_obs_log_prob.get() {
            return cached;
        }

        let mut total = 0.0;

        // Add base obs log prob
        if let Some(base_ref) = self.base {
            if let Some(base) = self.arena.get(base_ref) {
                total += base.observation_log_prob();
            }
        }

        // Add delta
        if let Some(delta) = &self.delta {
            total += delta.obs_log_prob_delta;
        }

        self.cached_obs_log_prob.set(Some(total));
        total
    }

    /// Get the number of sites in the trace.
    pub fn len(&self) -> usize {
        let mut count: usize = 0;

        if let Some(base_ref) = self.base {
            if let Some(base) = self.arena.get(base_ref) {
                count = count.saturating_add(base.len());
            }
        }

        if let Some(delta) = &self.delta {
            count = count.saturating_add(delta.new_sites.len());
        }

        count
    }

    /// Check if the trace is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Clear the trace for reuse.
    pub fn clear(&mut self) {
        self.base = None;
        self.delta = None;
        self.generator = None;
        self.cached_total_log_prob = Cell::new(Some(0.0));
        self.cached_obs_log_prob = Cell::new(Some(0.0));
    }

    /// Materialize the trace into a new immutable trace.
    ///
    /// This is used when we need to store a modified trace back into the arena.
    pub fn materialize(&self) -> ImmutableTraceData {
        let mut builder = ImmutableTraceBuilder::with_capacity(self.len());

        // Add base sites
        if let Some(base_ref) = self.base {
            if let Some(base) = self.arena.get(base_ref) {
                for (addr, site, is_obs) in base.sites() {
                    if is_obs {
                        builder.add_observation(addr, site.value, site.log_prob);
                    } else {
                        builder.add_sample(addr, site.value, site.log_prob);
                    }
                }
            }
        }

        // Add delta sites
        if let Some(delta) = &self.delta {
            for (addr, site, is_obs) in &delta.new_sites {
                if *is_obs {
                    builder.add_observation(*addr, site.value, site.log_prob);
                } else {
                    builder.add_sample(*addr, site.value, site.log_prob);
                }
            }
        }

        builder.build()
    }

    /// Store this trace in the arena and return a new `CoW` trace referencing it.
    ///
    /// This is useful after many modifications to consolidate the trace.
    #[must_use]
    pub fn consolidate(&self) -> Self {
        let materialized = self.materialize();
        let handle = self.arena.insert(materialized);

        debug!("Consolidated CoW trace into arena: {:?}", handle);

        Self::from_base(Arc::clone(&self.arena), handle)
    }

    /// Check if an address exists in the trace.
    fn contains_address(&self, address: &Address) -> bool {
        // Check delta
        if let Some(delta) = &self.delta {
            if delta.new_address_index.contains_key(address) {
                return true;
            }
        }

        // Check base
        if let Some(base_ref) = self.base {
            if let Some(base) = self.arena.get(base_ref) {
                if base.get(address).is_some() {
                    return true;
                }
            }
        }

        false
    }
}

impl Clone for CowTrace {
    fn clone(&self) -> Self {
        Self {
            base: self.base,
            delta: self.delta.clone(),
            arena: Arc::clone(&self.arena),
            generator: self.generator.as_ref().map(|g| g.clone_box()),
            cached_total_log_prob: self.cached_total_log_prob.clone(),
            cached_obs_log_prob: self.cached_obs_log_prob.clone(),
        }
    }
}

impl Default for CowTrace {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use aleator_core::IntoAddress;

    #[test]
    fn test_cow_trace_basic() {
        let arena = Arc::new(TraceArena::new());
        let mut trace = CowTrace::new_with_arena(arena);

        // Add sites
        trace.add_sample("x".into_address(), 1.5, -0.5).unwrap();
        trace.add_observation("y".into_address(), 2.5, -1.0).unwrap();

        // Check values
        assert_eq!(trace.get(&"x".into_address()), Some(1.5));
        assert_eq!(trace.get(&"y".into_address()), Some(2.5));
        assert!((trace.total_log_prob() - -1.5).abs() <= f64::EPSILON);
        assert!((trace.observation_log_prob() - -1.0).abs() <= f64::EPSILON);
    }

    #[test]
    fn test_cow_trace_cloning() {
        let arena = Arc::new(TraceArena::new());
        let mut trace1 = CowTrace::new_with_arena(arena);

        // Add initial data
        trace1.add_sample("x".into_address(), 1.0, -1.0).unwrap();
        trace1.add_sample("y".into_address(), 2.0, -2.0).unwrap();

        // Consolidate and clone
        let trace2 = trace1.consolidate();
        let mut trace3 = trace2.clone();

        // Modify clone
        trace3.add_sample("z".into_address(), 3.0, -3.0).unwrap();

        // Original should be unchanged
        assert_eq!(trace2.len(), 2);
        assert_eq!(trace3.len(), 3);

        // Both should have original values
        assert_eq!(trace2.get(&"x".into_address()), Some(1.0));
        assert_eq!(trace3.get(&"x".into_address()), Some(1.0));

        // Only modified clone should have new value
        assert_eq!(trace2.get(&"z".into_address()), None);
        assert_eq!(trace3.get(&"z".into_address()), Some(3.0));
    }

    #[test]
    fn test_cow_trace_materialization() {
        let arena = Arc::new(TraceArena::new());
        let mut trace = CowTrace::new_with_arena(arena);

        // Add sites
        trace.add_sample("a".into_address(), 1.0, -1.0).unwrap();
        trace.add_observation("b".into_address(), 2.0, -2.0).unwrap();
        trace.add_sample("c".into_address(), 3.0, -3.0).unwrap();

        // Materialize
        let materialized = trace.materialize();

        assert_eq!(materialized.len(), 3);
        assert_eq!(materialized.get(&"a".into_address()), Some(1.0));
        assert_eq!(materialized.get(&"b".into_address()), Some(2.0));
        assert_eq!(materialized.get(&"c".into_address()), Some(3.0));
        assert!((materialized.total_log_prob() - -6.0).abs() <= f64::EPSILON);
        assert!((materialized.observation_log_prob() - -2.0).abs() <= f64::EPSILON);
    }
}
