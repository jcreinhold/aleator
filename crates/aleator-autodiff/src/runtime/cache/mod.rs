//! Function caching infrastructure for compiled autodiff functions.
//!
//! This module provides an LRU cache for compiled functions to avoid
//! recompilation overhead, especially important for:
//! - Parallel chains running the same model
//! - Warm-start scenarios
//! - Hyperparameter tuning with similar models
//!
//! # Design Rationale
//!
//! We chose LRU caching because:
//! - Models tend to have temporal locality (same model used repeatedly)
//! - Memory is limited, so we need eviction
//! - Size-based eviction prevents memory bloat from large compiled functions
//!
//! The cache is thread-safe using `RwLock` for concurrent reads with exclusive writes.

mod signature;

use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

use fxhash::FxHashMap;
use lru::LruCache;
use tracing::{debug, instrument, trace};

pub use signature::{DistributionType, ModelSignature};

use crate::compiler::jit::ir_compiler::GraphCompiledGradient;
use crate::infrastructure::errors::AutodiffError;

/// Statistics for cache performance monitoring.
#[derive(Debug, Default, Clone)]
pub struct CacheStats {
    /// Total number of cache hits.
    pub hits: usize,
    /// Total number of cache misses.
    pub misses: usize,
    /// Number of evictions due to size limit.
    pub evictions: usize,
    /// Current size in bytes.
    pub current_size_bytes: usize,
    /// Peak size reached in bytes.
    pub peak_size_bytes: usize,
}

/// Configuration for the function cache.
#[derive(Debug, Clone)]
pub struct CacheConfig {
    /// Maximum cache size in bytes.
    pub max_size_bytes: usize,
    /// Maximum number of entries regardless of size.
    pub max_entries: usize,
    /// Whether to collect detailed statistics.
    pub enable_stats: bool,
}

impl Default for CacheConfig {
    fn default() -> Self {
        Self {
            // 100MB default cache size
            max_size_bytes: 100 * 1024 * 1024,
            // Maximum 1000 compiled functions
            max_entries: 1000,
            // Stats enabled by default for monitoring
            enable_stats: true,
        }
    }
}

/// Thread-safe LRU cache for compiled gradient functions.
///
/// # Why This Design
///
/// We use Arc<`RwLock`<>> for the cache because:
/// - Multiple threads need concurrent read access (parallel chains)
/// - Writes are infrequent (only on cache miss)
/// - Arc allows sharing the cache across threads
///
/// The inner `LruCache` provides O(1) access and automatic LRU eviction.
pub struct FunctionCache {
    /// The actual cache storage.
    cache: Arc<RwLock<LruCache<ModelSignature, Arc<CompiledFunction>>>>,
    /// Size tracking for eviction.
    size_map: Arc<RwLock<FxHashMap<ModelSignature, usize>>>,
    /// Current total size in bytes.
    current_size: Arc<AtomicUsize>,
    /// Configuration.
    config: CacheConfig,
    /// Statistics (if enabled).
    stats: Arc<RwLock<CacheStats>>,
}

/// A compiled function with size information.
pub struct CompiledFunction {
    /// The actual compiled gradient function.
    pub function: GraphCompiledGradient,
    /// Estimated size in bytes.
    pub size_bytes: usize,
}

impl FunctionCache {
    /// Create a new function cache with default configuration.
    pub fn new() -> Self {
        Self::with_config(CacheConfig::default())
    }

    /// Create a new function cache with specified configuration.
    ///
    /// # Panics
    ///
    /// Panics if cache configuration is invalid (though this should never happen with default config).
    pub fn with_config(config: CacheConfig) -> Self {
        let cache_size =
            NonZeroUsize::new(config.max_entries).unwrap_or(NonZeroUsize::new(1000).expect("1000 is non-zero"));
        let cache = LruCache::new(cache_size);

        Self {
            cache: Arc::new(RwLock::new(cache)),
            size_map: Arc::new(RwLock::new(FxHashMap::default())),
            current_size: Arc::new(AtomicUsize::new(0)),
            config,
            stats: Arc::new(RwLock::new(CacheStats::default())),
        }
    }

    /// Get or compile a function for the given model signature.
    ///
    /// This is the main entry point for the cache. It will:
    /// 1. Check if a compiled function exists for the signature
    /// 2. If not, call the compile function to create it
    /// 3. Insert the new function, potentially evicting old ones
    /// 4. Return the compiled function
    ///
    /// # Why This Design
    ///
    /// We use a closure for compilation to allow lazy evaluation - we only
    /// compile if we have a cache miss, avoiding unnecessary work.
    /// # Errors
    ///
    /// Returns an error if the compile function fails.
    ///
    /// # Panics
    ///
    /// Panics if the cache lock is poisoned.
    #[instrument(skip(self, compile_fn), level = "debug")]
    #[allow(clippy::unwrap_in_result)] // Poisoned lock is unrecoverable
    pub fn get_or_compile<F>(
        &self,
        signature: &ModelSignature,
        compile_fn: F,
    ) -> Result<Arc<CompiledFunction>, AutodiffError>
    where
        F: FnOnce() -> Result<CompiledFunction, AutodiffError>,
    {
        // Try to get with read lock first (common case - cache hit)
        {
            let mut cache = self.cache.write().expect("cache lock should not be poisoned");
            if let Some(func) = cache.get(signature) {
                debug!("Cache hit for model signature");
                self.record_hit();
                return Ok(Arc::clone(func));
            }
        }

        // Cache miss - need to compile
        debug!("Cache miss, compiling new function");
        self.record_miss();

        let compiled = compile_fn()?;
        let size = compiled.size_bytes;
        let func_arc = Arc::new(compiled);

        // Insert with write lock
        {
            let mut cache = self.cache.write().expect("cache lock should not be poisoned");
            let mut size_map = self.size_map.write().expect("size_map lock should not be poisoned");

            // Check if we need to evict entries
            self.evict_if_needed(&mut cache, &mut size_map, size);

            // Insert the new entry
            cache.put(signature.clone(), Arc::clone(&func_arc));
            size_map.insert(signature.clone(), size);
            self.current_size.fetch_add(size, Ordering::Relaxed);

            // Update peak size if needed
            if self.config.enable_stats {
                let current = self.current_size.load(Ordering::Relaxed);
                let mut stats = self.stats.write().expect("stats lock should not be poisoned");
                if current > stats.peak_size_bytes {
                    stats.peak_size_bytes = current;
                }
                stats.current_size_bytes = current;
            }
        }

        Ok(func_arc)
    }

    /// Evict entries if adding a new entry would exceed limits.
    fn evict_if_needed(
        &self,
        cache: &mut LruCache<ModelSignature, Arc<CompiledFunction>>,
        size_map: &mut FxHashMap<ModelSignature, usize>,
        new_size: usize,
    ) {
        let mut current = self.current_size.load(Ordering::Relaxed);

        // Check if we need to evict
        if current + new_size <= self.config.max_size_bytes {
            return;
        }

        trace!("Evicting entries to make room for {} bytes", new_size);

        // Evict LRU entries until we have enough space
        while current + new_size > self.config.max_size_bytes {
            if let Some((sig, _)) = cache.pop_lru() {
                if let Some(size) = size_map.remove(&sig) {
                    self.current_size.fetch_sub(size, Ordering::Relaxed);
                    current -= size; // Update loop variable
                    self.record_eviction();
                    trace!("Evicted entry of size {} bytes", size);
                }
            } else {
                // No more entries to evict
                break;
            }
        }
    }

    /// Clear the entire cache.
    ///
    /// # Panics
    ///
    /// Panics if the cache lock is poisoned.
    pub fn clear(&self) {
        let mut cache = self.cache.write().unwrap();
        let mut size_map = self.size_map.write().unwrap();

        cache.clear();
        size_map.clear();
        self.current_size.store(0, Ordering::Relaxed);

        debug!("Cache cleared");
    }

    /// Get current cache statistics.
    ///
    /// # Panics
    ///
    /// Panics if the stats lock is poisoned.
    pub fn stats(&self) -> CacheStats {
        if self.config.enable_stats {
            let stats = self.stats.read().expect("stats lock should not be poisoned");
            let mut result = stats.clone();
            result.current_size_bytes = self.current_size.load(Ordering::Relaxed);
            result
        } else {
            CacheStats::default()
        }
    }

    /// Record a cache hit.
    fn record_hit(&self) {
        if self.config.enable_stats {
            let mut stats = self.stats.write().unwrap();
            stats.hits += 1;
        }
    }

    /// Record a cache miss.
    fn record_miss(&self) {
        if self.config.enable_stats {
            let mut stats = self.stats.write().unwrap();
            stats.misses += 1;
        }
    }

    /// Record an eviction.
    fn record_eviction(&self) {
        if self.config.enable_stats {
            let mut stats = self.stats.write().unwrap();
            stats.evictions += 1;
        }
    }
}

impl Default for FunctionCache {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    #![allow(clippy::expect_used)]
    #![allow(clippy::indexing_slicing)]

    use super::*;

    #[test]
    fn test_cache_creation() {
        let cache = FunctionCache::new();
        let stats = cache.stats();
        assert_eq!(stats.hits, 0);
        assert_eq!(stats.misses, 0);
        assert_eq!(stats.evictions, 0);
    }

    #[test]
    fn test_cache_with_custom_config() {
        let config = CacheConfig {
            max_size_bytes: 1024,
            max_entries: 10,
            enable_stats: true,
        };
        let cache = FunctionCache::with_config(config);
        assert_eq!(cache.config.max_size_bytes, 1024);
        assert_eq!(cache.config.max_entries, 10);
    }
}
