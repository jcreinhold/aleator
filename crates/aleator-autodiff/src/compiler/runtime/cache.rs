//! Function caching for compiled autodiff functions.
//!
//! This module provides an LRU cache for compiled gradient functions,
//! avoiding expensive recompilation of frequently used models.

use fxhash::FxHasher;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

use lru::LruCache;

use crate::compiler::algorithms::reverse_mode::CompiledFunction;
use crate::infrastructure::errors::AutodiffError;

/// Cache for compiled gradient functions.
///
/// Uses LRU eviction with size tracking to manage memory usage.
/// Thread-safe for concurrent access from multiple chains.
pub struct FunctionCache {
    /// The LRU cache mapping signatures to compiled functions.
    cache: Arc<RwLock<LruCache<ModelSignature, Arc<CompiledFunction>>>>,
    /// Maximum size in bytes for all cached functions.
    max_size_bytes: usize,
    /// Current total size of cached functions.
    current_size_bytes: AtomicUsize,
    /// Statistics for monitoring cache performance.
    stats: CacheStats,
}

/// Unique signature identifying a model structure.
///
/// This serves as the cache key and must capture all aspects
/// that affect the compiled function.
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub struct ModelSignature {
    /// Number of parameters in the model.
    pub num_parameters: usize,
    /// Hash of the computation graph structure.
    pub graph_hash: u64,
    /// Optimization level used for compilation.
    pub optimization_level: String,
    /// Additional metadata affecting compilation.
    pub metadata: Vec<(String, String)>,
}

impl ModelSignature {
    /// Create a new model signature.
    pub fn new(num_parameters: usize, graph_hash: u64) -> Self {
        Self {
            num_parameters,
            graph_hash,
            optimization_level: "default".to_string(),
            metadata: Vec::new(),
        }
    }

    /// Create signature from a computation graph.
    pub fn from_graph(graph: &crate::compiler::shared::ir::Graph) -> Self {
        let mut hasher = FxHasher::default();

        // Hash the graph structure
        for (id, node) in &graph.nodes {
            id.hash(&mut hasher);
            match node {
                crate::compiler::shared::ir::Node::Parameter { index, constraint } => {
                    "param".hash(&mut hasher);
                    index.hash(&mut hasher);
                    format!("{constraint:?}").hash(&mut hasher);
                }
                crate::compiler::shared::ir::Node::Constant(value) => {
                    "const".hash(&mut hasher);
                    value.to_bits().hash(&mut hasher);
                }
                crate::compiler::shared::ir::Node::Operation { op, inputs } => {
                    "op".hash(&mut hasher);
                    format!("{op:?}").hash(&mut hasher);
                    for input in inputs {
                        input.hash(&mut hasher);
                    }
                }
            }
        }

        // Hash output nodes based on pattern
        match &graph.pattern {
            crate::compiler::shared::ir::ComputationPattern::DirectOutput { output_node } => {
                output_node.hash(&mut hasher);
            }
            crate::compiler::shared::ir::ComputationPattern::LogProbAccumulation { log_pdf_terms } => {
                for term in log_pdf_terms {
                    term.hash(&mut hasher);
                }
            }
        }

        Self {
            num_parameters: graph.num_parameters,
            graph_hash: hasher.finish(),
            optimization_level: "default".to_string(),
            metadata: Vec::new(),
        }
    }

    /// Set the optimization level.
    pub fn with_optimization_level(mut self, level: impl Into<String>) -> Self {
        self.optimization_level = level.into();
        self
    }

    /// Add metadata that affects compilation.
    pub fn with_metadata(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.metadata.push((key.into(), value.into()));
        self
    }
}

/// Statistics for cache performance monitoring.
#[derive(Debug, Default)]
pub struct CacheStats {
    /// Total number of cache hits.
    pub hits: AtomicUsize,
    /// Total number of cache misses.
    pub misses: AtomicUsize,
    /// Total number of evictions.
    pub evictions: AtomicUsize,
    /// Total bytes evicted.
    pub bytes_evicted: AtomicUsize,
}

impl CacheStats {
    /// Get the cache hit rate.
    pub fn hit_rate(&self) -> f64 {
        let hits = self.hits.load(Ordering::Relaxed) as f64;
        let misses = self.misses.load(Ordering::Relaxed) as f64;
        let total = hits + misses;
        if total > 0.0 { hits / total } else { 0.0 }
    }

    /// Reset all statistics.
    pub fn reset(&self) {
        self.hits.store(0, Ordering::Relaxed);
        self.misses.store(0, Ordering::Relaxed);
        self.evictions.store(0, Ordering::Relaxed);
        self.bytes_evicted.store(0, Ordering::Relaxed);
    }
}

impl FunctionCache {
    /// Create a new function cache with specified size limit.
    ///
    /// # Panics
    ///
    /// Panics if unable to create a non-zero capacity (internal error).
    pub fn new(max_size_bytes: usize) -> Self {
        // Calculate reasonable capacity based on typical function sizes
        // Assume average function is ~10KB
        let estimated_capacity = (max_size_bytes / 10_000).max(16);

        Self {
            cache: Arc::new(RwLock::new(LruCache::new(
                std::num::NonZeroUsize::new(estimated_capacity)
                    .unwrap_or(std::num::NonZeroUsize::new(100).expect("100 is non-zero")),
            ))),
            max_size_bytes,
            current_size_bytes: AtomicUsize::new(0),
            stats: CacheStats::default(),
        }
    }

    /// Get or compile a function for the given signature.
    ///
    /// If the function is already cached, returns it immediately.
    /// Otherwise, calls the compile function and caches the result.
    ///
    /// # Errors
    ///
    /// Returns an error if the compilation function fails.
    ///
    /// # Panics
    ///
    /// Panics if unable to acquire cache lock (poisoned mutex).
    #[allow(clippy::unwrap_in_result)]
    pub fn get_or_compile<F>(
        &self,
        signature: &ModelSignature,
        compile_fn: F,
    ) -> Result<Arc<CompiledFunction>, AutodiffError>
    where
        F: FnOnce() -> Result<CompiledFunction, AutodiffError>,
    {
        // Try to get from cache first (read lock)
        {
            let cache = self.cache.read().expect("cache lock should not be poisoned");
            if let Some(func) = cache.peek(signature) {
                self.stats.hits.fetch_add(1, Ordering::Relaxed);
                tracing::debug!(
                    "Cache hit for model with {} parameters (hash: {:x})",
                    signature.num_parameters,
                    signature.graph_hash
                );
                return Ok(Arc::clone(func));
            }
        }

        // Cache miss - need to compile
        self.stats.misses.fetch_add(1, Ordering::Relaxed);
        tracing::debug!(
            "Cache miss for model with {} parameters (hash: {:x})",
            signature.num_parameters,
            signature.graph_hash
        );

        // Compile the function
        let compiled = compile_fn()?;
        let compiled_arc = Arc::new(compiled);
        let func_size = compiled_arc.size_bytes();

        // Insert into cache (write lock)
        {
            let mut cache = self.cache.write().expect("cache lock should not be poisoned");

            // Check if we need to evict entries
            let mut current_size = self.current_size_bytes.load(Ordering::Relaxed);
            while current_size + func_size > self.max_size_bytes && !cache.is_empty() {
                // Evict LRU entry
                if let Some((_, evicted)) = cache.pop_lru() {
                    let evicted_size = evicted.size_bytes();
                    current_size = self.current_size_bytes.fetch_sub(evicted_size, Ordering::Relaxed) - evicted_size;
                    self.stats.evictions.fetch_add(1, Ordering::Relaxed);
                    self.stats.bytes_evicted.fetch_add(evicted_size, Ordering::Relaxed);

                    tracing::debug!("Evicted function of size {} bytes", evicted_size);
                }
            }

            // Insert new function
            cache.put(signature.clone(), Arc::clone(&compiled_arc));
            self.current_size_bytes.fetch_add(func_size, Ordering::Relaxed);
        }

        Ok(compiled_arc)
    }

    /// Get a function from cache without compiling.
    ///
    /// # Panics
    ///
    /// Panics if unable to acquire cache lock (poisoned mutex).
    #[allow(clippy::unwrap_in_result)]
    pub fn get(&self, signature: &ModelSignature) -> Option<Arc<CompiledFunction>> {
        let mut cache = self.cache.write().expect("cache lock should not be poisoned");
        let result = cache.get(signature).map(Arc::clone);

        if result.is_some() {
            self.stats.hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.stats.misses.fetch_add(1, Ordering::Relaxed);
        }

        result
    }

    /// Clear all cached functions.
    ///
    /// # Panics
    /// Panics if the cache lock is poisoned.
    pub fn clear(&self) {
        let mut cache = self.cache.write().expect("cache lock should not be poisoned");
        cache.clear();
        self.current_size_bytes.store(0, Ordering::Relaxed);
        tracing::info!("Cleared function cache");
    }

    /// Get cache statistics.
    pub fn stats(&self) -> &CacheStats {
        &self.stats
    }

    /// Get current cache size in bytes.
    ///
    /// # Panics
    /// Panics if the cache lock is poisoned.
    pub fn size_bytes(&self) -> usize {
        self.current_size_bytes.load(Ordering::Relaxed)
    }

    /// Get number of cached functions.
    ///
    /// # Panics
    /// Panics if the cache lock is poisoned.
    pub fn len(&self) -> usize {
        let cache = self.cache.read().unwrap();
        cache.len()
    }

    /// Check if cache is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Get cache capacity.
    ///
    /// # Panics
    ///
    /// Panics if the cache lock is poisoned.
    pub fn capacity(&self) -> usize {
        let cache = self.cache.read().unwrap();
        cache.cap().get()
    }
}

/// Global function cache instance.
///
/// This provides a shared cache across all gradient computations
/// in the process.
static GLOBAL_CACHE: std::sync::OnceLock<FunctionCache> = std::sync::OnceLock::new();

/// Get the global function cache.
///
/// Initializes with 100MB default size if not already initialized.
pub fn global_cache() -> &'static FunctionCache {
    GLOBAL_CACHE.get_or_init(|| {
        let size = std::env::var("ALEATOR_CACHE_SIZE_MB")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(100);
        FunctionCache::new(size * 1024 * 1024)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    // Note: Full integration tests with actual CompiledFunction instances
    // are in the integration test suite. These tests focus on the cache
    // mechanics themselves.

    #[test]
    fn test_model_signature() {
        let sig1 = ModelSignature::new(10, 12345);
        let sig2 = ModelSignature::new(10, 12345);
        let sig3 = ModelSignature::new(10, 54321);

        assert_eq!(sig1, sig2);
        assert_ne!(sig1, sig3);
    }

    #[test]
    fn test_cache_creation() {
        let cache = FunctionCache::new(1024 * 1024);
        assert_eq!(cache.len(), 0);
        assert!(cache.is_empty());
    }

    #[test]
    fn test_cache_stats() {
        let cache = FunctionCache::new(1024 * 1024);
        let sig = ModelSignature::new(10, 100);

        // First access should be a miss
        let result = cache.get(&sig);
        assert!(result.is_none());
        assert_eq!(cache.stats().misses.load(Ordering::Relaxed), 1);

        // Test hit rate calculation
        assert_eq!(cache.stats().hit_rate(), 0.0);
    }

    #[test]
    fn test_cache_clear() {
        let cache = FunctionCache::new(1024 * 1024);

        // Clear empty cache
        cache.clear();
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.size_bytes(), 0);
    }
}
