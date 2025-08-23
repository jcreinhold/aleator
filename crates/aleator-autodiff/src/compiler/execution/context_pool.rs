//! Memory pool for efficient execution context allocation.
//!
//! This module provides pooling of execution contexts to reduce allocation
//! overhead when creating new JIT contexts from cached compilation graphs.

use super::isolated_context::MemoryGuard;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};
use tracing::{debug, instrument, warn};

/// Configuration for the execution context pool.
#[derive(Debug, Clone)]
pub struct PoolConfig {
    /// Minimum number of contexts to keep ready.
    pub min_size: usize,
    /// Maximum number of contexts to pool.
    pub max_size: usize,
    /// Maximum age for pooled contexts before recycling.
    pub max_age: Duration,
    /// Whether to pre-warm the pool on creation.
    pub pre_warm: bool,
    /// Enable NUMA-aware allocation if available.
    pub numa_aware: bool,
}

impl Default for PoolConfig {
    fn default() -> Self {
        Self {
            min_size: 2,
            max_size: 16,
            max_age: Duration::from_secs(300), // 5 minutes
            pre_warm: false,
            numa_aware: false,
        }
    }
}

impl PoolConfig {
    /// Create a production configuration optimized for throughput.
    pub fn production() -> Self {
        Self {
            min_size: 4,
            max_size: 32,
            max_age: Duration::from_secs(600),
            pre_warm: true,
            numa_aware: true,
        }
    }

    /// Create a development configuration with minimal resources.
    pub fn development() -> Self {
        Self {
            min_size: 1,
            max_size: 8,
            max_age: Duration::from_secs(60),
            pre_warm: false,
            numa_aware: false,
        }
    }
}

/// Pooled context wrapper with metadata.
struct PooledContext {
    /// The memory guard for this context.
    guard: MemoryGuard,
    /// When this context was created.
    created_at: Instant,
    /// Number of times this context has been reused.
    reuse_count: usize,
    /// Size of memory allocated.
    memory_size: usize,
}

impl PooledContext {
    fn new(memory_size: usize) -> Self {
        Self {
            guard: MemoryGuard::new(memory_size),
            created_at: Instant::now(),
            reuse_count: 0,
            memory_size,
        }
    }

    fn age(&self) -> Duration {
        self.created_at.elapsed()
    }

    fn is_expired(&self, max_age: Duration) -> bool {
        self.age() > max_age
    }

    fn mark_reused(&mut self) {
        self.reuse_count += 1;
    }
}

/// Statistics for pool performance monitoring.
#[derive(Debug, Default)]
pub struct PoolStatistics {
    /// Total contexts created.
    pub total_created: usize,
    /// Total contexts reused from pool.
    pub total_reused: usize,
    /// Current pool size.
    pub current_size: usize,
    /// Peak pool size observed.
    pub peak_size: usize,
    /// Number of expired contexts recycled.
    pub recycled_count: usize,
    /// Average reuse count per context.
    pub avg_reuse_count: f64,
}

/// Memory pool for execution contexts.
///
/// # Why This Design
///
/// Creating JIT contexts involves memory allocation and setup overhead.
/// By pooling and reusing memory guards, we amortize this cost across
/// multiple executions. The pool maintains pre-allocated contexts ready
/// for immediate use, significantly reducing latency for hot paths.
pub struct ExecutionContextPool {
    /// Available contexts ready for use.
    available: Arc<Mutex<VecDeque<PooledContext>>>,
    /// Pool configuration.
    config: PoolConfig,
    /// Usage statistics.
    statistics: Arc<RwLock<PoolStatistics>>,
    /// Default memory size for contexts.
    default_memory_size: usize,
}

impl ExecutionContextPool {
    /// Create a new execution context pool.
    pub fn new(config: &PoolConfig) -> Self {
        let pool = Self {
            available: Arc::new(Mutex::new(VecDeque::with_capacity(config.max_size))),
            config: config.clone(),
            statistics: Arc::new(RwLock::new(PoolStatistics::default())),
            default_memory_size: 4096, // 4KB default
        };

        if config.pre_warm {
            pool.pre_warm();
        }

        pool
    }

    /// Pre-warm the pool with minimum required contexts.
    #[instrument(skip(self))]
    fn pre_warm(&self) {
        if let Ok(mut available) = self.available.lock() {
            let to_create = self.config.min_size.saturating_sub(available.len());

            for _ in 0..to_create {
                available.push_back(PooledContext::new(self.default_memory_size));
            }

            if let Ok(mut stats) = self.statistics.write() {
                stats.total_created += to_create;
                stats.current_size = available.len();
                stats.peak_size = stats.peak_size.max(available.len());
            }

            debug!(
                created = to_create,
                pool_size = available.len(),
                "Pre-warmed context pool"
            );
        }
    }

    /// Acquire a context from the pool or create a new one.
    ///
    /// # Why This Algorithm
    ///
    /// We first try to get a pooled context, checking for expiration.
    /// If none are available or all are expired, we create a new one.
    /// This ensures fresh contexts while maximizing reuse.
    #[instrument(skip(self))]
    pub fn acquire(&self, memory_size: Option<usize>) -> MemoryGuard {
        let size = memory_size.unwrap_or(self.default_memory_size);

        // Try to get from pool
        if let Ok(mut available) = self.available.lock() {
            // Find a suitable non-expired context
            while let Some(mut ctx) = available.pop_front() {
                if !ctx.is_expired(self.config.max_age) && ctx.memory_size >= size {
                    ctx.mark_reused();

                    if let Ok(mut stats) = self.statistics.write() {
                        stats.total_reused += 1;
                        stats.current_size = available.len();
                    }

                    debug!(
                        reuse_count = ctx.reuse_count,
                        age_secs = ctx.age().as_secs(),
                        "Reused context from pool"
                    );

                    return ctx.guard;
                }
                // Context expired or too small, recycle it
                if let Ok(mut stats) = self.statistics.write() {
                    stats.recycled_count += 1;
                }
            }
        }

        // No suitable context in pool, create new one
        if let Ok(mut stats) = self.statistics.write() {
            stats.total_created += 1;
        }

        debug!(size = size, "Created new context");
        MemoryGuard::new(size)
    }

    /// Release a context back to the pool.
    ///
    /// # Why This Design
    ///
    /// Instead of destroying contexts, we return them to the pool
    /// for reuse. We check pool capacity and context age to decide
    /// whether to keep or discard the context.
    #[instrument(skip(self, guard))]
    pub fn release(&self, guard: MemoryGuard) {
        if let Ok(mut available) = self.available.lock() {
            // Check if we should keep this context
            if available.len() < self.config.max_size {
                let ctx = PooledContext {
                    guard,
                    created_at: Instant::now(),
                    reuse_count: 0,
                    memory_size: self.default_memory_size,
                };

                available.push_back(ctx);

                if let Ok(mut stats) = self.statistics.write() {
                    stats.current_size = available.len();
                    stats.peak_size = stats.peak_size.max(available.len());
                }

                debug!(pool_size = available.len(), "Released context to pool");
            } else {
                debug!("Pool at capacity, discarding context");
            }
        }
    }

    /// Clean up expired contexts from the pool.
    #[instrument(skip(self))]
    pub fn cleanup(&self) {
        if let Ok(mut available) = self.available.lock() {
            let initial_size = available.len();

            // Remove expired contexts
            available.retain(|ctx| !ctx.is_expired(self.config.max_age));

            let removed = initial_size - available.len();
            if removed > 0 {
                if let Ok(mut stats) = self.statistics.write() {
                    stats.recycled_count += removed;
                    stats.current_size = available.len();
                }

                debug!(
                    removed = removed,
                    remaining = available.len(),
                    "Cleaned up expired contexts"
                );
            }

            // Ensure minimum pool size
            if available.len() < self.config.min_size {
                let to_create = self.config.min_size - available.len();
                for _ in 0..to_create {
                    available.push_back(PooledContext::new(self.default_memory_size));
                }

                if let Ok(mut stats) = self.statistics.write() {
                    stats.total_created += to_create;
                    stats.current_size = available.len();
                }
            }
        }
    }

    /// Get current pool statistics.
    pub fn statistics(&self) -> PoolStatistics {
        self.statistics
            .read()
            .ok()
            .map(|stats| PoolStatistics {
                total_created: stats.total_created,
                total_reused: stats.total_reused,
                current_size: stats.current_size,
                peak_size: stats.peak_size,
                recycled_count: stats.recycled_count,
                avg_reuse_count: if stats.total_created > 0 {
                    stats.total_reused as f64 / stats.total_created as f64
                } else {
                    0.0
                },
            })
            .unwrap_or_default()
    }

    /// Resize the pool based on usage patterns.
    ///
    /// # Why This Design
    ///
    /// Adaptive sizing based on actual usage patterns improves
    /// memory efficiency while maintaining performance.
    pub fn adapt_size(&self, target_size: usize) {
        let new_size = target_size.clamp(self.config.min_size, self.config.max_size);

        if let Ok(mut available) = self.available.lock() {
            while available.len() > new_size {
                available.pop_back();
            }

            while available.len() < new_size {
                available.push_back(PooledContext::new(self.default_memory_size));
            }

            if let Ok(mut stats) = self.statistics.write() {
                stats.current_size = available.len();
            }

            debug!(target = target_size, actual = new_size, "Adapted pool size");
        }
    }
}

impl Default for ExecutionContextPool {
    fn default() -> Self {
        Self::new(&PoolConfig::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pool_creation() {
        let config = PoolConfig {
            min_size: 2,
            max_size: 10,
            pre_warm: true,
            ..Default::default()
        };

        let pool = ExecutionContextPool::new(&config);
        let stats = pool.statistics();

        assert_eq!(stats.total_created, 2);
        assert_eq!(stats.current_size, 2);
    }

    #[test]
    fn test_acquire_and_release() {
        let pool = ExecutionContextPool::default();

        // Acquire a context
        let guard1 = pool.acquire(None);
        assert!(guard1.is_valid());

        // Release it back
        pool.release(guard1);

        // Acquire again - should reuse
        let _guard2 = pool.acquire(None);

        let stats = pool.statistics();
        assert!(stats.total_reused > 0);
    }

    #[test]
    fn test_pool_capacity() {
        let config = PoolConfig {
            min_size: 1,
            max_size: 2,
            pre_warm: false,
            ..Default::default()
        };

        let pool = ExecutionContextPool::new(&config);

        // Fill pool to capacity
        let guard1 = pool.acquire(None);
        let guard2 = pool.acquire(None);

        pool.release(guard1);
        pool.release(guard2);

        // Try to add one more
        let guard3 = pool.acquire(None);
        pool.release(guard3);

        let stats = pool.statistics();
        assert!(stats.current_size <= 2);
    }

    #[test]
    fn test_cleanup_expired() {
        let config = PoolConfig {
            min_size: 0,
            max_size: 10,
            max_age: Duration::from_millis(10),
            pre_warm: false,
            ..Default::default()
        };

        let pool = ExecutionContextPool::new(&config);

        // Create and release a context
        let guard = pool.acquire(None);
        pool.release(guard);

        // Wait for expiration
        std::thread::sleep(Duration::from_millis(20));

        // Cleanup should remove expired context
        pool.cleanup();

        let stats = pool.statistics();
        assert!(stats.recycled_count > 0);
    }

    #[test]
    fn test_adaptive_sizing() {
        let pool = ExecutionContextPool::default();

        // Adapt to larger size
        pool.adapt_size(5);
        let stats = pool.statistics();
        assert_eq!(stats.current_size, 5);

        // Adapt to smaller size
        pool.adapt_size(2);
        let stats = pool.statistics();
        assert_eq!(stats.current_size, 2);
    }
}
