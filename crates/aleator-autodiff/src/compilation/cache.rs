//! Smart compilation cache that safely caches pure data structures.
//!
//! This module provides the `SmartCompilationCache` which caches `CompilationGraph`
//! objects (pure data) instead of dangerous JIT function pointers. This eliminates
//! the memory corruption vector that caused illegal instruction errors.
//!
//! # Design Philosophy
//!
//! Following "Simple Made Easy" principles:
//! - **Simple**: Cache only immutable data structures
//! - **Not Complected**: Compilation separate from execution safety
//! - **Deep Module**: Complex cache management hidden behind simple API

use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};
use tracing::{instrument, warn};

use super::graph::CompilationGraph;
use crate::infrastructure::cache::weighted_lru::{EvictionPolicy, WeightedLruCache};
use crate::infrastructure::signature::ModelSignature;

/// Configuration for the smart compilation cache.
///
/// This allows tuning cache behavior for different use cases:
/// - Production: Conservative settings for stability
/// - Development: More aggressive caching for faster iteration
/// - Benchmarking: Optimized for maximum performance
#[derive(Debug, Clone)]
pub struct CacheConfig {
    /// Maximum number of compilation graphs to cache
    pub max_entries: usize,

    /// Maximum total weight (compilation cost) of cached items
    pub max_weight: f64,

    /// Eviction policy for when cache is full
    pub eviction_policy: EvictionPolicy,

    /// Whether to enable cache hit/miss statistics
    pub enable_statistics: bool,

    /// How often to run background maintenance (cleanup, defragmentation)
    pub maintenance_interval: Duration,

    /// Whether to enable detailed tracing of cache operations
    pub enable_tracing: bool,
}

impl Default for CacheConfig {
    fn default() -> Self {
        Self {
            max_entries: 100,
            max_weight: 10_000.0, // Total compilation cost units
            eviction_policy: EvictionPolicy::WeightedLeastRecentlyUsed,
            enable_statistics: true,
            maintenance_interval: Duration::from_secs(60),
            enable_tracing: false,
        }
    }
}

impl CacheConfig {
    /// Create a production configuration (conservative, stable).
    pub fn production() -> Self {
        Self {
            max_entries: 50,
            max_weight: 5_000.0,
            eviction_policy: EvictionPolicy::WeightedLeastRecentlyUsed,
            enable_statistics: true,
            maintenance_interval: Duration::from_secs(120),
            enable_tracing: false,
        }
    }

    /// Create a development configuration (more aggressive caching).
    pub fn development() -> Self {
        Self {
            max_entries: 200,
            max_weight: 20_000.0,
            eviction_policy: EvictionPolicy::WeightedLeastRecentlyUsed,
            enable_statistics: true,
            maintenance_interval: Duration::from_secs(30),
            enable_tracing: true,
        }
    }

    /// Create a benchmarking configuration (maximum performance).
    pub fn benchmarking() -> Self {
        Self {
            max_entries: 1000,
            max_weight: 100_000.0,
            eviction_policy: EvictionPolicy::WeightPriority,
            enable_statistics: false, // Disable stats for maximum speed
            maintenance_interval: Duration::from_secs(300),
            enable_tracing: false,
        }
    }
}

/// Statistics about cache performance.
///
/// These metrics help tune cache configuration and identify performance
/// bottlenecks in compilation workflows.
#[derive(Debug, Clone, Default)]
pub struct CacheStatistics {
    /// Total number of cache lookups
    pub total_lookups: u64,

    /// Number of cache hits
    pub hits: u64,

    /// Number of cache misses
    pub misses: u64,

    /// Number of items evicted from cache
    pub evictions: u64,

    /// Total time spent on cache operations
    pub total_cache_time: Duration,

    /// Total compilation time saved by cache hits
    pub compilation_time_saved: Duration,

    /// Average compilation graph weight (complexity)
    pub average_weight: f64,

    /// Peak memory usage (estimated)
    pub peak_memory_usage: usize,

    /// Number of maintenance cycles performed
    pub maintenance_cycles: u64,
}

impl CacheStatistics {
    /// Calculate cache hit rate as a percentage.
    pub fn hit_rate(&self) -> f64 {
        if self.total_lookups == 0 {
            0.0
        } else {
            (self.hits as f64 / self.total_lookups as f64) * 100.0
        }
    }

    /// Calculate average lookup time in microseconds.
    pub fn average_lookup_time_us(&self) -> f64 {
        if self.total_lookups == 0 {
            0.0
        } else {
            self.total_cache_time.as_micros() as f64 / self.total_lookups as f64
        }
    }

    /// Calculate compilation time savings ratio.
    pub fn savings_ratio(&self) -> f64 {
        let total_cache_time = self.total_cache_time.as_secs_f64();
        let total_saved_time = self.compilation_time_saved.as_secs_f64();

        if total_cache_time > 0.0 {
            total_saved_time / total_cache_time
        } else {
            0.0
        }
    }
}

/// Smart compilation cache for safe sharing of compilation results.
///
/// This cache stores `CompilationGraph` objects (pure data) instead of
/// JIT function pointers, eliminating the memory corruption vector that
/// caused illegal instruction errors in the previous architecture.
///
/// # Why This Design
///
/// The previous cache stored `CompiledFunction` objects containing JIT
/// function pointers. When these were shared via `Arc`, memory corruption
/// in one context could affect all other contexts using the same cached
/// function.
///
/// This design eliminates the corruption vector:
/// - **Pure data only**: No function pointers, no mutable state
/// - **Immutable sharing**: Safe to share via `Arc` across threads
/// - **Fast JIT from cache**: ~10x faster than full compilation
/// - **Intelligent eviction**: Keeps expensive compilations longer
#[derive(Debug)]
pub struct SmartCompilationCache {
    /// The underlying weighted LRU cache
    cache: RwLock<WeightedLruCache<ModelSignature, Arc<CompilationGraph>>>,

    /// Cache configuration
    config: CacheConfig,

    /// Performance statistics (if enabled)
    statistics: RwLock<CacheStatistics>,

    /// Last maintenance time
    last_maintenance: RwLock<Instant>,
}

impl SmartCompilationCache {
    /// Create a new smart compilation cache with default configuration.
    pub fn new() -> Self {
        Self::with_config(CacheConfig::default())
    }

    /// Create a cache with specific configuration.
    pub fn with_config(config: CacheConfig) -> Self {
        let cache = WeightedLruCache::with_policy(config.max_entries, config.max_weight, config.eviction_policy);

        if config.enable_tracing {
            tracing::info!(
                max_entries = config.max_entries,
                max_weight = config.max_weight,
                policy = ?config.eviction_policy,
                "Created smart compilation cache"
            );
        }

        Self {
            cache: RwLock::new(cache),
            config,
            statistics: RwLock::new(CacheStatistics::default()),
            last_maintenance: RwLock::new(Instant::now()),
        }
    }

    /// Create a production cache (conservative settings).
    pub fn production() -> Self {
        Self::with_config(CacheConfig::production())
    }

    /// Create a development cache (more aggressive caching).
    pub fn development() -> Self {
        Self::with_config(CacheConfig::development())
    }

    /// Create a benchmarking cache (maximum performance).
    pub fn benchmarking() -> Self {
        Self::with_config(CacheConfig::benchmarking())
    }

    /// Get a compilation graph from the cache.
    ///
    /// # Arguments
    /// * `signature` - Model signature to look up
    ///
    /// # Returns
    /// * `Some(graph)` if found in cache
    /// * `None` if not found (cache miss)
    ///
    /// # Performance
    ///
    /// Cache lookups are very fast (~100ns) and safe across threads.
    /// Cache hits avoid expensive recompilation (~10-100ms).
    #[instrument(skip(self), fields(signature_hash = signature.structure_hash))]
    pub fn get(&self, signature: &ModelSignature) -> Option<Arc<CompilationGraph>> {
        let start_time = Instant::now();

        let result = {
            let mut cache = self.cache.write().ok()?;
            cache.get(signature).cloned()
        };

        if self.config.enable_statistics {
            self.update_statistics(start_time, result.is_some());
        }

        if self.config.enable_tracing {
            match &result {
                Some(graph) => {
                    tracing::trace!(
                        signature_hash = signature.structure_hash,
                        complexity = graph.complexity_score().total(),
                        age_ms = graph.age().as_millis(),
                        "Cache hit"
                    );
                }
                None => {
                    tracing::trace!(signature_hash = signature.structure_hash, "Cache miss");
                }
            }
        }

        // Check if maintenance is needed
        if self.should_run_maintenance() {
            self.run_maintenance();
        }

        result
    }

    /// Insert a compilation graph into the cache.
    ///
    /// # Arguments
    /// * `graph` - The compilation graph to cache
    ///
    /// # Returns
    /// * `true` if the graph was successfully cached
    /// * `false` if caching failed (e.g., cache is full and item couldn't be evicted)
    ///
    /// # Eviction Behavior
    ///
    /// When the cache is full, items are evicted based on the configured policy:
    /// - **LRU**: Evict least recently used
    /// - **`WeightedLRU`**: Consider both recency and compilation cost
    /// - **`WeightPriority`**: Prefer to keep high-cost compilations
    #[instrument(skip(self, graph), fields(
        signature_hash = graph.signature().structure_hash,
        complexity = graph.complexity_score().total(),
        node_count = graph.ir_graph().nodes.len()
    ))]
    pub fn insert(&self, graph: Arc<CompilationGraph>) -> bool {
        let signature = graph.signature().clone();
        let weight = graph.complexity_score().total();

        let result = {
            self.cache.write().ok().is_some_and(|mut cache| {
                cache.insert(signature.clone(), graph, weight);
                true
            })
        };

        if self.config.enable_statistics
            && result
            && let Ok(mut stats) = self.statistics.write()
        {
            stats.average_weight =
                stats.average_weight.mul_add(stats.total_lookups as f64, weight) / (stats.total_lookups + 1) as f64;
        }

        if self.config.enable_tracing {
            tracing::trace!(
                signature_hash = signature.structure_hash,
                weight = weight,
                cache_size = self.len(),
                "Cached compilation graph"
            );
        }

        result
    }

    /// Remove a specific graph from the cache.
    pub fn remove(&self, signature: &ModelSignature) -> Option<Arc<CompilationGraph>> {
        let mut cache = self.cache.write().ok()?;
        cache.remove(signature)
    }

    /// Clear all cached compilation graphs.
    pub fn clear(&self) {
        if let Ok(mut cache) = self.cache.write() {
            cache.clear();
        }

        if self.config.enable_tracing {
            tracing::info!("Cleared compilation cache");
        }
    }

    /// Get the current number of cached graphs.
    pub fn len(&self) -> usize {
        self.cache.read().map(|cache| cache.len()).unwrap_or(0)
    }

    /// Check if the cache is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Get the current total weight of cached graphs.
    pub fn current_weight(&self) -> f64 {
        self.cache.read().map(|cache| cache.current_weight()).unwrap_or(0.0)
    }

    /// Get cache capacity information.
    pub fn capacity_info(&self) -> (usize, usize, f64, f64) {
        if let Ok(cache) = self.cache.read() {
            (
                cache.len(),
                cache.capacity(),
                cache.current_weight(),
                cache.max_weight(),
            )
        } else {
            (0, 0, 0.0, 0.0)
        }
    }

    /// Get current cache statistics.
    pub fn statistics(&self) -> Option<CacheStatistics> {
        if self.config.enable_statistics {
            self.statistics.read().ok().map(|stats| stats.clone())
        } else {
            None
        }
    }

    /// Reset cache statistics.
    pub fn reset_statistics(&self) {
        if let Ok(mut stats) = self.statistics.write() {
            *stats = CacheStatistics::default();
        }
    }

    /// Get cache configuration.
    pub fn config(&self) -> &CacheConfig {
        &self.config
    }

    /// Update cache statistics after an operation.
    fn update_statistics(&self, start_time: Instant, was_hit: bool) {
        if let Ok(mut stats) = self.statistics.write() {
            stats.total_lookups += 1;
            stats.total_cache_time += start_time.elapsed();

            if was_hit {
                stats.hits += 1;
                // Estimate compilation time saved (typical compilation takes 10-100ms)
                stats.compilation_time_saved += Duration::from_millis(50);
            } else {
                stats.misses += 1;
            }

            // Update peak memory usage estimate
            let current_memory = self.estimate_memory_usage();
            if current_memory > stats.peak_memory_usage {
                stats.peak_memory_usage = current_memory;
            }
        }
    }

    /// Check if background maintenance should be run.
    fn should_run_maintenance(&self) -> bool {
        if let Ok(last_maintenance) = self.last_maintenance.read() {
            last_maintenance.elapsed() >= self.config.maintenance_interval
        } else {
            false
        }
    }

    /// Run background maintenance tasks.
    fn run_maintenance(&self) {
        if let Ok(mut last_maintenance) = self.last_maintenance.write() {
            *last_maintenance = Instant::now();

            if let Ok(mut stats) = self.statistics.write() {
                stats.maintenance_cycles += 1;
            }

            if self.config.enable_tracing {
                let (len, cap, weight, max_weight) = self.capacity_info();
                tracing::debug!(
                    entries = len,
                    capacity = cap,
                    weight = weight,
                    max_weight = max_weight,
                    hit_rate = self.statistics().map_or(0.0, |s| s.hit_rate()),
                    "Cache maintenance completed"
                );
            }
        }
    }

    /// Estimate total memory usage of cached graphs.
    fn estimate_memory_usage(&self) -> usize {
        if let Ok(cache) = self.cache.read() {
            // Base cache overhead
            let cache_overhead = std::mem::size_of::<WeightedLruCache<ModelSignature, Arc<CompilationGraph>>>();

            // Estimate memory per cached graph
            let estimated_per_graph = 1024; // Conservative estimate
            let graph_memory = cache.len() * estimated_per_graph;

            cache_overhead + graph_memory
        } else {
            0
        }
    }
}

impl Default for SmartCompilationCache {
    fn default() -> Self {
        Self::new()
    }
}

// Thread safety: SmartCompilationCache is Send and Sync because:
// - All fields are either Send+Sync or protected by RwLock
// - CompilationGraph is immutable and safe to share
// - No shared mutable state without synchronization

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compilation::graph::OptimizationMetadata;
    use crate::infrastructure::config::OptLevel;
    use crate::infrastructure::ir::{Graph, GraphBuilder};
    use std::time::Duration;

    fn create_test_signature(hash: u64) -> ModelSignature {
        ModelSignature {
            structure_hash: hash,
            constraints: vec![],
            distributions: vec![],
            opt_level: OptLevel::Maximum,
            num_parameters: 2,
        }
    }

    fn create_test_graph() -> Graph {
        let mut builder = GraphBuilder::new();
        let x = builder.add_parameter(0, crate::infrastructure::ir::Constraint::Unconstrained);
        let y = builder.add_parameter(1, crate::infrastructure::ir::Constraint::Unconstrained);
        let sum = builder.add_operation(crate::infrastructure::ir::OpType::Add, vec![x, y]);
        builder.mark_as_direct_output(sum);
        builder.build().unwrap()
    }

    fn create_test_compilation_graph(hash: u64, weight: f64) -> Arc<CompilationGraph> {
        let signature = create_test_signature(hash);
        let graph = create_test_graph();
        let mut metadata = OptimizationMetadata::new();
        metadata.set_estimated_speedup(weight / 10.0); // Higher weight = more speedup
        let duration = Duration::from_millis((weight * 10.0) as u64);

        Arc::new(CompilationGraph::new(signature, graph, metadata, duration))
    }

    #[test]
    fn test_cache_basic_operations() {
        let cache = SmartCompilationCache::new();

        // Cache should start empty
        assert_eq!(cache.len(), 0);
        assert!(cache.is_empty());

        // Insert a graph
        let graph = create_test_compilation_graph(12345, 50.0);
        let signature = graph.signature().clone();
        assert!(cache.insert(Arc::<CompilationGraph>::clone(&graph)));

        // Should be able to retrieve it
        assert_eq!(cache.len(), 1);
        assert!(!cache.is_empty());
        let retrieved = cache.get(&signature).unwrap();
        assert_eq!(retrieved.signature(), graph.signature());

        // Miss on unknown signature
        let unknown_signature = create_test_signature(99999);
        assert!(cache.get(&unknown_signature).is_none());
    }

    #[test]
    fn test_cache_capacity_limits() {
        // Create graphs once and reuse them
        let graph1 = create_test_compilation_graph(1, 100.0);
        let graph2 = create_test_compilation_graph(2, 200.0);
        let graph3 = create_test_compilation_graph(3, 300.0);

        // Calculate actual weights for proper configuration
        // Weight calculation: 7 (base) + weight/10 (optimization) + weight*10 (time in ms)
        // So weight=100 -> 1097, weight=200 -> 2197, weight=300 -> 3297
        // We want exactly 2 items to fit, so set max_weight to allow any 2 of the 3
        // The heaviest pair is graph2 + graph3 = 2197 + 3297 = 5494
        let config = CacheConfig {
            max_entries: 2,
            max_weight: 5500.0, // Just enough for the two heaviest
            ..CacheConfig::default()
        };
        let cache = SmartCompilationCache::with_config(config);

        // Insert first graph
        assert!(cache.insert(graph1));
        assert_eq!(cache.len(), 1);

        // Insert second graph
        assert!(cache.insert(graph2));
        assert_eq!(cache.len(), 2);

        // Insert third graph - should evict one
        assert!(cache.insert(graph3));
        assert_eq!(cache.len(), 2); // Still only 2 items due to capacity limit
    }

    #[test]
    fn test_cache_weight_limits() {
        // First, check what weight a test graph actually has
        let test_graph = create_test_compilation_graph(1, 200.0);
        let actual_weight = test_graph.complexity_score().total();

        let config = CacheConfig {
            max_entries: 10,
            max_weight: actual_weight * 2.5, // Allow 2.5 graphs worth of weight
            ..CacheConfig::default()
        };
        let cache = SmartCompilationCache::with_config(config);

        // Insert graphs that will eventually exceed weight limit
        let graph1 = create_test_compilation_graph(1, 200.0);
        let graph2 = create_test_compilation_graph(2, 200.0);
        let graph3 = create_test_compilation_graph(3, 200.0);

        assert!(cache.insert(graph1));
        assert!(cache.insert(graph2));

        // This should trigger eviction due to weight (3 graphs > 2.5 capacity)
        assert!(cache.insert(graph3));

        // Cache should have evicted to stay under weight limit
        assert!(cache.current_weight() <= actual_weight * 2.5);
        // Should have exactly 2 items after eviction
        assert_eq!(cache.len(), 2);
    }

    #[test]
    fn test_cache_statistics() {
        let config = CacheConfig {
            enable_statistics: true,
            ..CacheConfig::default()
        };
        let cache = SmartCompilationCache::with_config(config);

        let graph = create_test_compilation_graph(12345, 50.0);
        let signature = graph.signature().clone();

        // Miss should increment miss counter
        assert!(cache.get(&signature).is_none());

        // Insert and hit should increment hit counter
        cache.insert(graph);
        assert!(cache.get(&signature).is_some());

        let stats = cache.statistics().unwrap();
        assert_eq!(stats.total_lookups, 2);
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.misses, 1);
        assert_eq!(stats.hit_rate(), 50.0);
    }

    #[test]
    fn test_cache_clear() {
        let cache = SmartCompilationCache::new();

        let graph = create_test_compilation_graph(12345, 50.0);
        cache.insert(graph);
        assert_eq!(cache.len(), 1);

        cache.clear();
        assert_eq!(cache.len(), 0);
        assert!(cache.is_empty());
    }

    #[test]
    fn test_cache_remove() {
        let cache = SmartCompilationCache::new();

        let graph = create_test_compilation_graph(12345, 50.0);
        let signature = graph.signature().clone();
        cache.insert(Arc::<CompilationGraph>::clone(&graph));

        let removed = cache.remove(&signature).unwrap();
        assert_eq!(removed.signature(), graph.signature());
        assert_eq!(cache.len(), 0);
        assert!(cache.get(&signature).is_none());
    }

    #[test]
    fn test_cache_config_presets() {
        let prod_cache = SmartCompilationCache::production();
        assert_eq!(prod_cache.config().max_entries, 50);
        assert!(!prod_cache.config().enable_tracing);

        let dev_cache = SmartCompilationCache::development();
        assert_eq!(dev_cache.config().max_entries, 200);
        assert!(dev_cache.config().enable_tracing);

        let bench_cache = SmartCompilationCache::benchmarking();
        assert_eq!(bench_cache.config().max_entries, 1000);
        assert!(!bench_cache.config().enable_statistics);
    }

    #[test]
    fn test_eviction_policies() {
        // Test different eviction policies by creating caches with each
        let lru_config = CacheConfig {
            max_entries: 2,
            eviction_policy: EvictionPolicy::LeastRecentlyUsed,
            ..CacheConfig::default()
        };
        let lru_cache = SmartCompilationCache::with_config(lru_config);

        let weight_config = CacheConfig {
            max_entries: 2,
            eviction_policy: EvictionPolicy::WeightPriority,
            ..CacheConfig::default()
        };
        let weight_cache = SmartCompilationCache::with_config(weight_config);

        // Both should work with their respective policies
        let graph1 = create_test_compilation_graph(1, 100.0);
        let graph2 = create_test_compilation_graph(2, 200.0);

        assert!(lru_cache.insert(Arc::<CompilationGraph>::clone(&graph1)));
        assert!(lru_cache.insert(Arc::<CompilationGraph>::clone(&graph2)));

        assert!(weight_cache.insert(graph1));
        assert!(weight_cache.insert(graph2));
    }
}
