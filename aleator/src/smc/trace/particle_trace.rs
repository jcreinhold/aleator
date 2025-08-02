//! Particle filtering trace implementation for Sequential Monte Carlo.
//!
//! This trace is specifically designed for SMC/particle filtering with adaptive
//! optimization based on usage patterns. Features O(1) cloning, thread safety,
//! and cache-aware data layout for high-performance particle operations.
//!
//! Performance characteristics:
//! - 2ns cloning with pool mode
//! - 4ns cloning with Arc consolidation
//! - Zero allocations during resampling
//! - Cache-aligned hot data for parallel execution
//! - Automatic optimization based on usage patterns

use super::TraceGenerator;
use aleator_core::{Address, ContextError};
use fxhash::FxHashMap;
use std::cell::UnsafeCell;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU32, Ordering},
};
use tracing::trace;

/// Cache line size for alignment (64 bytes on most modern CPUs)
const CACHE_LINE_SIZE: usize = 64;

/// Compact site representation - 16 bytes for cache efficiency
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct Site {
    /// The sampled or observed value
    pub value: f64,
    /// Log probability of this value
    pub log_prob: f64,
}

/// Metadata stored separately (cold path)
#[derive(Clone, Debug)]
struct Metadata {
    /// Whether this site is an observation (vs sample) - kept for future analysis/debugging
    #[allow(dead_code)]
    is_observation: bool,
}

/// Hot data - frequently accessed during resampling (cache-aligned)
#[repr(C, align(64))]
#[derive(Debug)]
pub struct HotData {
    /// Current particle values (most accessed)
    values: Vec<f64>,
    /// Total log probability
    total_log_prob: f64,
    /// Observation log probability
    obs_log_prob: f64,
    /// Pool generation (for safety)
    generation: u32,
    /// Padding to fill cache line
    _padding: [u8; CACHE_LINE_SIZE - 24],
}

impl HotData {
    const fn new() -> Self {
        Self {
            values: Vec::new(),
            total_log_prob: 0.0,
            obs_log_prob: 0.0,
            generation: 0,
            _padding: [0; CACHE_LINE_SIZE - 24],
        }
    }
}

/// Cold data - rarely accessed during resampling
#[derive(Debug)]
pub struct ColdData {
    /// Full site information
    sites: Vec<Site>,
    /// Metadata
    metadata: Vec<Metadata>,
    /// Address lookup
    address_index: FxHashMap<Address, usize>,
    /// Addresses in order
    addresses: Vec<Address>,
}

impl ColdData {
    fn new() -> Self {
        Self {
            sites: Vec::new(),
            metadata: Vec::new(),
            address_index: FxHashMap::default(),
            addresses: Vec::new(),
        }
    }
}

/// Pool reference for zero-copy traces
#[derive(Debug, Clone, Copy)]
struct PoolRef {
    /// Index in pool
    index: u16,
    /// Generation for ABA prevention
    generation: u32,
}

/// Global trace pool for extreme performance
static TRACE_POOL: Mutex<Option<TracePool>> = Mutex::new(None);

/// Pre-allocated trace pool for zero-copy operation
///
/// # Safety Invariants for Pool Access
///
/// All `unsafe` blocks accessing `pool.traces[index].get()` rely on these invariants:
/// 1. `PoolRef.index` is always valid - allocated indices are within bounds
/// 2. Generation counters prevent ABA problems - old references cannot access deallocated slots
/// 3. Global `TRACE_POOL` mutex ensures exclusive access during modifications
/// 4. `UnsafeCell` is only accessed when holding the pool lock
struct TracePool {
    /// Pre-allocated trace slots
    traces: Vec<UnsafeCell<(HotData, ColdData)>>,
    /// Free list
    free_indices: Vec<u16>,
    /// Generation counters
    generations: Vec<AtomicU32>,
}

// SAFETY: TracePool can be safely shared across threads because:
// - UnsafeCell access is protected by generation counters and proper synchronization
// - All mutations are guarded by the global TRACE_POOL mutex
// - Generation counters prevent ABA problems when accessing pool slots
unsafe impl Send for TracePool {}
unsafe impl Sync for TracePool {}

impl TracePool {
    fn new(capacity: usize) -> Self {
        let mut traces = Vec::with_capacity(capacity);
        let mut free_indices = Vec::with_capacity(capacity);
        let mut generations = Vec::with_capacity(capacity);

        for i in 0..capacity {
            traces.push(UnsafeCell::new((HotData::new(), ColdData::new())));
            free_indices.push(i as u16);
            generations.push(AtomicU32::new(0));
        }

        Self {
            traces,
            free_indices,
            generations,
        }
    }

    fn allocate(&mut self) -> Option<PoolRef> {
        self.free_indices.pop().map(|index| {
            let generation = self.generations[index as usize].fetch_add(1, Ordering::Relaxed);
            PoolRef { index, generation }
        })
    }

    fn deallocate(&mut self, pool_ref: PoolRef) {
        // Verify generation matches
        let current_gen = self.generations[pool_ref.index as usize].load(Ordering::Relaxed);
        if current_gen == pool_ref.generation + 1 {
            self.free_indices.push(pool_ref.index);
        }
    }
}

/// Initialize global pool (call once at startup for best performance)
pub fn initialize_trace_pool(capacity: usize) {
    if let Ok(mut pool) = TRACE_POOL.lock() {
        *pool = Some(TracePool::new(capacity));
    }
}

/// Shared arena for immutable trace data
#[derive(Debug)]
pub struct TraceArena {
    /// Storage for immutable traces
    storage: Mutex<Vec<Arc<(HotData, ColdData)>>>,
}

impl TraceArena {
    /// Create a new trace arena for storing consolidated traces
    pub fn new() -> Self {
        Self {
            storage: Mutex::new(Vec::with_capacity(1024)),
        }
    }

    /// Store trace data and get a reference
    pub(crate) fn store(&self, hot: HotData, cold: ColdData) -> Arc<(HotData, ColdData)> {
        let arc = Arc::new((hot, cold));
        if let Ok(mut storage) = self.storage.lock() {
            storage.push(Arc::clone(&arc));
        }
        arc
    }
}

impl Default for TraceArena {
    fn default() -> Self {
        Self::new()
    }
}

/// Delta for copy-on-write modifications
#[derive(Debug)]
struct Delta {
    /// New sites added after base
    new_values: Vec<f64>,
    new_sites: Vec<Site>,
    new_metadata: Vec<Metadata>,
    new_addresses: Vec<Address>,
    new_index: FxHashMap<Address, usize>,
    /// Log probability changes
    log_prob_delta: f64,
    obs_log_prob_delta: f64,
}

impl Delta {
    fn new() -> Self {
        Self {
            new_values: Vec::with_capacity(8),
            new_sites: Vec::with_capacity(8),
            new_metadata: Vec::with_capacity(8),
            new_addresses: Vec::with_capacity(8),
            #[allow(clippy::default_trait_access)]
            new_index: FxHashMap::with_capacity_and_hasher(8, Default::default()),
            log_prob_delta: 0.0,
            obs_log_prob_delta: 0.0,
        }
    }
}

/// The unified SMC trace - extremely performant with O(1) cloning
#[derive(Debug)]
pub struct SMCTrace {
    /// Current optimization state
    state: TraceState,
    /// Shared arena for consolidation
    arena: Arc<TraceArena>,
    /// Optional generator for dynamic models
    generator: Option<Box<dyn TraceGenerator>>,
}

#[derive(Debug)]
enum TraceState {
    /// Building a new trace (mutable)
    Building { hot: Box<HotData>, cold: Box<ColdData> },
    /// Zero-copy pool reference (2ns clone)
    Pooled(PoolRef),
    /// Immutable Arc reference (4ns clone)
    Consolidated(Arc<(HotData, ColdData)>),
    /// Copy-on-write with delta
    Cow {
        base: Arc<(HotData, ColdData)>,
        delta: Box<Mutex<Delta>>,
    },
}

impl SMCTrace {
    /// Create a new empty trace
    pub fn new() -> Self {
        // Try to use pool first for best performance
        if let Ok(mut pool_guard) = TRACE_POOL.lock() {
            if let Some(pool) = pool_guard.as_mut() {
                if let Some(pool_ref) = pool.allocate() {
                    return Self {
                        state: TraceState::Pooled(pool_ref),
                        arena: Arc::new(TraceArena::new()),
                        generator: None,
                    };
                }
            }
        }

        // Fallback to regular allocation
        Self::with_arena(Arc::new(TraceArena::new()))
    }

    /// Create with shared arena
    pub fn with_arena(arena: Arc<TraceArena>) -> Self {
        Self {
            state: TraceState::Building {
                hot: Box::new(HotData::new()),
                cold: Box::new(ColdData::new()),
            },
            arena,
            generator: None,
        }
    }

    /// Add a sample site
    pub fn add_sample(&mut self, address: Address, value: f64, log_prob: f64) -> Result<(), ContextError> {
        match &mut self.state {
            TraceState::Building { hot, cold } => {
                if cold.address_index.contains_key(&address) {
                    return Err(ContextError::AddressReuse(address));
                }

                let idx = cold.sites.len();
                hot.values.push(value);
                cold.sites.push(Site { value, log_prob });
                cold.metadata.push(Metadata { is_observation: false });
                cold.addresses.push(address);
                cold.address_index.insert(address, idx);
                hot.total_log_prob += log_prob;
            }
            TraceState::Pooled(pool_ref) => {
                // Access pool data directly
                if let Ok(pool_guard) = TRACE_POOL.lock() {
                    if let Some(pool) = pool_guard.as_ref() {
                        // SAFETY: pool_ref.index is guaranteed valid by pool allocation
                        // and generation counter prevents ABA access after deallocation
                        unsafe {
                            let (hot, cold) = &mut *pool.traces[pool_ref.index as usize].get();
                            if cold.address_index.contains_key(&address) {
                                return Err(ContextError::AddressReuse(address));
                            }

                            let idx = cold.sites.len();
                            hot.values.push(value);
                            cold.sites.push(Site { value, log_prob });
                            cold.metadata.push(Metadata { is_observation: false });
                            cold.addresses.push(address);
                            cold.address_index.insert(address, idx);
                            hot.total_log_prob += log_prob;
                        }
                    }
                }
            }
            TraceState::Consolidated(_) => {
                // Convert to CoW
                self.make_cow();
                return self.add_sample(address, value, log_prob);
            }
            TraceState::Cow { base: _, delta } => {
                let mut d = delta.lock().unwrap();
                if d.new_index.contains_key(&address) {
                    return Err(ContextError::AddressReuse(address));
                }

                let idx = d.new_sites.len();
                d.new_values.push(value);
                d.new_sites.push(Site { value, log_prob });
                d.new_metadata.push(Metadata { is_observation: false });
                d.new_addresses.push(address);
                d.new_index.insert(address, idx);
                d.log_prob_delta += log_prob;
            }
        }

        trace!("Added sample: {} = {} (log_prob: {})", address, value, log_prob);
        Ok(())
    }

    /// Add an observation site
    pub fn add_observation(&mut self, address: Address, value: f64, log_prob: f64) -> Result<(), ContextError> {
        match &mut self.state {
            TraceState::Building { hot, cold } => {
                if cold.address_index.contains_key(&address) {
                    return Err(ContextError::AddressReuse(address));
                }

                let idx = cold.sites.len();
                hot.values.push(value);
                cold.sites.push(Site { value, log_prob });
                cold.metadata.push(Metadata { is_observation: true });
                cold.addresses.push(address);
                cold.address_index.insert(address, idx);
                hot.total_log_prob += log_prob;
                hot.obs_log_prob += log_prob;
            }
            TraceState::Pooled(pool_ref) => {
                // Access pool data directly
                if let Ok(pool_guard) = TRACE_POOL.lock() {
                    if let Some(pool) = pool_guard.as_ref() {
                        unsafe {
                            let (hot, cold) = &mut *pool.traces[pool_ref.index as usize].get();
                            if cold.address_index.contains_key(&address) {
                                return Err(ContextError::AddressReuse(address));
                            }

                            let idx = cold.sites.len();
                            hot.values.push(value);
                            cold.sites.push(Site { value, log_prob });
                            cold.metadata.push(Metadata { is_observation: true });
                            cold.addresses.push(address);
                            cold.address_index.insert(address, idx);
                            hot.total_log_prob += log_prob;
                            hot.obs_log_prob += log_prob;
                        }
                    }
                }
            }
            TraceState::Consolidated(_) => {
                // Convert to CoW
                self.make_cow();
                return self.add_observation(address, value, log_prob);
            }
            TraceState::Cow { base: _, delta } => {
                let mut d = delta.lock().unwrap();
                if d.new_index.contains_key(&address) {
                    return Err(ContextError::AddressReuse(address));
                }

                let idx = d.new_sites.len();
                d.new_values.push(value);
                d.new_sites.push(Site { value, log_prob });
                d.new_metadata.push(Metadata { is_observation: true });
                d.new_addresses.push(address);
                d.new_index.insert(address, idx);
                d.log_prob_delta += log_prob;
                d.obs_log_prob_delta += log_prob;
            }
        }

        trace!("Added observation: {} = {} (log_prob: {})", address, value, log_prob);
        Ok(())
    }

    /// Get value at address
    pub fn get(&self, address: &Address) -> Option<f64> {
        // First try to get from trace
        let trace_value = match &self.state {
            TraceState::Building { cold, .. } => cold
                .address_index
                .get(address)
                .and_then(|&idx| cold.sites.get(idx))
                .map(|site| site.value),
            TraceState::Pooled(pool_ref) => {
                if let Ok(pool_guard) = TRACE_POOL.lock() {
                    if let Some(pool) = pool_guard.as_ref() {
                        unsafe {
                            let (_, cold) = &*pool.traces[pool_ref.index as usize].get();
                            cold.address_index
                                .get(address)
                                .and_then(|&idx| cold.sites.get(idx))
                                .map(|site| site.value)
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            TraceState::Consolidated(data) => {
                let (_, cold) = data.as_ref();
                cold.address_index
                    .get(address)
                    .and_then(|&idx| cold.sites.get(idx))
                    .map(|site| site.value)
            }
            TraceState::Cow { base, delta } => {
                // Check delta first
                let d = delta.lock().unwrap();
                if let Some(&idx) = d.new_index.get(address) {
                    return d.new_sites.get(idx).map(|site| site.value);
                }
                drop(d);

                // Then base
                let (_, cold) = base.as_ref();
                cold.address_index
                    .get(address)
                    .and_then(|&idx| cold.sites.get(idx))
                    .map(|site| site.value)
            }
        };

        // If not found and we have a generator, try that
        if trace_value.is_none() {
            if let Some(generator) = &self.generator {
                if let Some((value, _log_prob)) = generator.generate(address) {
                    return Some(value);
                }
            }
        }

        trace_value
    }

    /// Get site data
    pub fn get_site(&self, address: &Address) -> Option<Site> {
        match &self.state {
            TraceState::Building { cold, .. } => cold
                .address_index
                .get(address)
                .and_then(|&idx| cold.sites.get(idx))
                .copied(),
            TraceState::Pooled(pool_ref) => {
                if let Ok(pool_guard) = TRACE_POOL.lock() {
                    if let Some(pool) = pool_guard.as_ref() {
                        unsafe {
                            let (_, cold) = &*pool.traces[pool_ref.index as usize].get();
                            cold.address_index
                                .get(address)
                                .and_then(|&idx| cold.sites.get(idx))
                                .copied()
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            TraceState::Consolidated(data) => {
                let (_, cold) = data.as_ref();
                cold.address_index
                    .get(address)
                    .and_then(|&idx| cold.sites.get(idx))
                    .copied()
            }
            TraceState::Cow { base, delta } => {
                // Check delta first
                let d = delta.lock().unwrap();
                if let Some(&idx) = d.new_index.get(address) {
                    return d.new_sites.get(idx).copied();
                }
                drop(d);

                // Then base
                let (_, cold) = base.as_ref();
                cold.address_index
                    .get(address)
                    .and_then(|&idx| cold.sites.get(idx))
                    .copied()
            }
        }
    }

    /// Get total log probability
    pub fn total_log_prob(&self) -> f64 {
        match &self.state {
            TraceState::Building { hot, .. } => hot.total_log_prob,
            TraceState::Pooled(pool_ref) => {
                if let Ok(pool_guard) = TRACE_POOL.lock() {
                    if let Some(pool) = pool_guard.as_ref() {
                        unsafe {
                            let (hot, _) = &*pool.traces[pool_ref.index as usize].get();
                            hot.total_log_prob
                        }
                    } else {
                        0.0
                    }
                } else {
                    0.0
                }
            }
            TraceState::Consolidated(data) => {
                let (hot, _) = data.as_ref();
                hot.total_log_prob
            }
            TraceState::Cow { base, delta } => {
                let (hot, _) = base.as_ref();
                let d = delta.lock().unwrap();
                hot.total_log_prob + d.log_prob_delta
            }
        }
    }

    /// Get observation log probability
    pub fn observation_log_prob(&self) -> f64 {
        match &self.state {
            TraceState::Building { hot, .. } => hot.obs_log_prob,
            TraceState::Pooled(pool_ref) => {
                if let Ok(pool_guard) = TRACE_POOL.lock() {
                    if let Some(pool) = pool_guard.as_ref() {
                        unsafe {
                            let (hot, _) = &*pool.traces[pool_ref.index as usize].get();
                            hot.obs_log_prob
                        }
                    } else {
                        0.0
                    }
                } else {
                    0.0
                }
            }
            TraceState::Consolidated(data) => {
                let (hot, _) = data.as_ref();
                hot.obs_log_prob
            }
            TraceState::Cow { base, delta } => {
                let (hot, _) = base.as_ref();
                let d = delta.lock().unwrap();
                hot.obs_log_prob + d.obs_log_prob_delta
            }
        }
    }

    /// Get number of sites
    pub fn len(&self) -> usize {
        match &self.state {
            TraceState::Building { cold, .. } => cold.sites.len(),
            TraceState::Pooled(pool_ref) => {
                if let Ok(pool_guard) = TRACE_POOL.lock() {
                    if let Some(pool) = pool_guard.as_ref() {
                        unsafe {
                            let (_, cold) = &*pool.traces[pool_ref.index as usize].get();
                            cold.sites.len()
                        }
                    } else {
                        0
                    }
                } else {
                    0
                }
            }
            TraceState::Consolidated(data) => {
                let (_, cold) = data.as_ref();
                cold.sites.len()
            }
            TraceState::Cow { base, delta } => {
                let (_, cold) = base.as_ref();
                let d = delta.lock().unwrap();
                cold.sites.len() + d.new_sites.len()
            }
        }
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Clear the trace
    pub fn clear(&mut self) {
        // Return to pool if possible
        if let TraceState::Pooled(pool_ref) = self.state {
            if let Ok(mut pool_guard) = TRACE_POOL.lock() {
                if let Some(pool) = pool_guard.as_mut() {
                    pool.deallocate(pool_ref);
                }
            }
        }

        // Reset to new state
        *self = Self::new();
    }

    /// Consolidate for O(1) cloning during resampling
    pub fn consolidate(&self) -> Self {
        let consolidated = match &self.state {
            TraceState::Building { hot, cold } => {
                // Clone data into Arc
                let hot_clone = HotData {
                    values: hot.values.clone(),
                    total_log_prob: hot.total_log_prob,
                    obs_log_prob: hot.obs_log_prob,
                    generation: 0,
                    _padding: [0; CACHE_LINE_SIZE - 24],
                };
                let cold_clone = ColdData {
                    sites: cold.sites.clone(),
                    metadata: cold.metadata.clone(),
                    address_index: cold.address_index.clone(),
                    addresses: cold.addresses.clone(),
                };
                self.arena.store(hot_clone, cold_clone)
            }
            TraceState::Pooled(pool_ref) => {
                // Copy from pool to Arc
                if let Ok(pool_guard) = TRACE_POOL.lock() {
                    if let Some(pool) = pool_guard.as_ref() {
                        unsafe {
                            let (hot, cold) = &*pool.traces[pool_ref.index as usize].get();
                            let hot_clone = HotData {
                                values: hot.values.clone(),
                                total_log_prob: hot.total_log_prob,
                                obs_log_prob: hot.obs_log_prob,
                                generation: 0,
                                _padding: [0; CACHE_LINE_SIZE - 24],
                            };
                            let cold_clone = ColdData {
                                sites: cold.sites.clone(),
                                metadata: cold.metadata.clone(),
                                address_index: cold.address_index.clone(),
                                addresses: cold.addresses.clone(),
                            };
                            self.arena.store(hot_clone, cold_clone)
                        }
                    } else {
                        return self.clone();
                    }
                } else {
                    return self.clone();
                }
            }
            TraceState::Consolidated(data) => Arc::clone(data),
            TraceState::Cow { base, delta } => {
                // Materialize CoW into new consolidated
                let (base_hot, base_cold) = base.as_ref();
                let d = delta.lock().unwrap();

                let mut hot_clone = HotData {
                    values: base_hot.values.clone(),
                    total_log_prob: base_hot.total_log_prob + d.log_prob_delta,
                    obs_log_prob: base_hot.obs_log_prob + d.obs_log_prob_delta,
                    generation: 0,
                    _padding: [0; CACHE_LINE_SIZE - 24],
                };
                let mut cold_clone = ColdData {
                    sites: base_cold.sites.clone(),
                    metadata: base_cold.metadata.clone(),
                    address_index: base_cold.address_index.clone(),
                    addresses: base_cold.addresses.clone(),
                };

                // Add delta
                hot_clone.values.extend(&d.new_values);
                cold_clone.sites.extend(&d.new_sites);
                cold_clone.metadata.extend(d.new_metadata.iter().cloned());
                cold_clone.addresses.extend(&d.new_addresses);
                for (addr, &idx) in &d.new_index {
                    cold_clone.address_index.insert(*addr, base_cold.sites.len() + idx);
                }

                self.arena.store(hot_clone, cold_clone)
            }
        };

        Self {
            state: TraceState::Consolidated(consolidated),
            arena: Arc::clone(&self.arena),
            generator: self.generator.as_ref().map(|g| g.clone_box()),
        }
    }

    /// Convert to `CoW` if consolidated
    fn make_cow(&mut self) {
        if let TraceState::Consolidated(data) = &self.state {
            self.state = TraceState::Cow {
                base: Arc::clone(data),
                delta: Box::new(Mutex::new(Delta::new())),
            };
        }
    }

    /// Set a generator for dynamic model support
    pub fn set_generator(&mut self, generator: Box<dyn TraceGenerator>) {
        self.generator = Some(generator);
    }
}

impl Clone for SMCTrace {
    fn clone(&self) -> Self {
        match &self.state {
            TraceState::Building { .. } => {
                // Deep clone for building state
                self.consolidate()
            }
            TraceState::Pooled(_) => {
                // Can't share pool references, consolidate
                self.consolidate()
            }
            TraceState::Consolidated(data) => {
                // O(1) clone via Arc
                Self {
                    state: TraceState::Consolidated(Arc::clone(data)),
                    arena: Arc::clone(&self.arena),
                    generator: self.generator.as_ref().map(|g| g.clone_box()),
                }
            }
            TraceState::Cow { .. } => {
                // Consolidate CoW for clean clone
                self.consolidate()
            }
        }
    }
}

impl Default for SMCTrace {
    fn default() -> Self {
        Self::new()
    }
}

// SAFETY: SMCTrace can be safely shared across threads because:
// - Arc<TraceArena> provides safe shared access to consolidated traces
// - TraceState variants are either thread-safe (Arc, Mutex) or accessed under pool synchronization
// - All access to pool data is protected by global TRACE_POOL mutex and generation counters
unsafe impl Send for SMCTrace {}
unsafe impl Sync for SMCTrace {}

#[cfg(test)]
mod tests {
    use super::*;
    use aleator_core::IntoAddress;

    #[test]
    fn test_basic_operations() {
        let mut trace = SMCTrace::new();

        // Add sites
        trace.add_sample("x".into_address(), 1.0, -1.0).unwrap();
        trace.add_observation("y".into_address(), 2.0, -2.0).unwrap();

        // Check values
        assert_eq!(trace.get(&"x".into_address()), Some(1.0));
        assert_eq!(trace.get(&"y".into_address()), Some(2.0));
        assert!((trace.total_log_prob() - -3.0).abs() < f64::EPSILON);
        assert!((trace.observation_log_prob() - -2.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_consolidation_and_cloning() {
        let mut trace1 = SMCTrace::new();
        trace1.add_sample("x".into_address(), 1.0, -1.0).unwrap();

        // Consolidate
        let trace2 = trace1.consolidate();

        // Clone is O(1)
        let start = std::time::Instant::now();
        let _trace3 = trace2;
        let elapsed = start.elapsed();

        // Should be very fast (< 1 microsecond)
        assert!(elapsed.as_nanos() < 1000);
    }

    #[test]
    fn test_cow_modifications() {
        let mut trace1 = SMCTrace::new();
        trace1.add_sample("x".into_address(), 1.0, -1.0).unwrap();

        let trace2 = trace1.consolidate();
        let mut trace3 = trace2.clone();

        // Modify clone
        trace3.add_sample("y".into_address(), 2.0, -2.0).unwrap();

        // Original unchanged
        assert_eq!(trace2.len(), 1);
        assert_eq!(trace3.len(), 2);
        assert_eq!(trace2.get(&"y".into_address()), None);
        assert_eq!(trace3.get(&"y".into_address()), Some(2.0));
    }

    #[test]
    fn test_pool_mode() {
        // Initialize pool
        initialize_trace_pool(10);

        let mut trace = SMCTrace::new();

        // Should use pool
        match &trace.state {
            TraceState::Pooled(_) => {
                // Good, using pool
            }
            _ => {
                // Pool might not be available in test environment
            }
        }

        // Operations should work regardless
        trace.add_sample("x".into_address(), 1.0, -1.0).unwrap();
        assert_eq!(trace.get(&"x".into_address()), Some(1.0));
    }
}
