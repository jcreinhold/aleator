//! CPU affinity and NUMA awareness for optimal HMC performance
//!
//! This module provides utilities for binding threads to CPU cores and
//! allocating memory on the appropriate NUMA nodes for maximum performance.

use core_affinity::{self, CoreId};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Strategy for assigning threads to CPU cores
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AffinityStrategy {
    /// Pack threads on the same NUMA node for cache sharing
    /// Best for small models where cache efficiency matters most
    Compact,

    /// Distribute threads across NUMA nodes for memory bandwidth
    /// Best for large models that are memory bandwidth limited
    Scatter,

    /// Let the OS scheduler decide (no affinity)
    None,
}

/// NUMA memory allocation policy
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NumaPolicy {
    /// Allocate on the local NUMA node where thread runs
    LocalAlloc,

    /// Interleave allocations across NUMA nodes
    Interleave,

    /// No NUMA-specific allocation policy
    None,
}

/// Configuration for performance optimization
#[derive(Clone, Debug)]
pub struct PerformanceConfig {
    /// CPU affinity strategy
    pub affinity: AffinityStrategy,
    /// NUMA memory policy
    pub numa_policy: NumaPolicy,
    /// Memory pool chunk size (bytes)
    pub chunk_size: usize,
}

impl Default for PerformanceConfig {
    fn default() -> Self {
        Self::auto_detect()
    }
}

impl PerformanceConfig {
    /// Auto-detect optimal configuration based on system
    ///
    /// # Design Rationale
    ///
    /// The optimal configuration depends on:
    /// - Number of CPU cores and NUMA nodes
    /// - Model size (parameters)
    /// - Cache sizes
    ///
    /// This provides reasonable defaults that work well in most cases.
    pub fn auto_detect() -> Self {
        let num_cores = get_physical_cores();
        let l3_cache_size = estimate_l3_cache_size();

        Self {
            affinity: if num_cores <= 8 {
                AffinityStrategy::Compact // Single socket, share cache
            } else {
                AffinityStrategy::Scatter // Multi-socket, maximize bandwidth
            },
            numa_policy: NumaPolicy::LocalAlloc,
            chunk_size: l3_cache_size / num_cores / 4, // 1/4 L3 per thread
        }
    }

    /// Configuration for small models (< 100 parameters)
    pub fn small_model() -> Self {
        Self {
            affinity: AffinityStrategy::Compact,
            numa_policy: NumaPolicy::LocalAlloc,
            chunk_size: 256 * 1024, // 256KB chunks
        }
    }

    /// Configuration for large models (> 1000 parameters)
    pub fn large_model() -> Self {
        Self {
            affinity: AffinityStrategy::Scatter,
            numa_policy: NumaPolicy::LocalAlloc,
            chunk_size: 4 * 1024 * 1024, // 4MB chunks
        }
    }
}

/// Set CPU affinity for the current thread
///
/// # Arguments
/// * `thread_id` - Thread identifier (0-based)
/// * `strategy` - Affinity strategy to use
///
/// # Returns
/// The core ID that was assigned, or None if affinity wasn't set
pub fn set_thread_affinity(thread_id: usize, strategy: AffinityStrategy) -> Option<CoreId> {
    match strategy {
        AffinityStrategy::None => None,
        AffinityStrategy::Compact | AffinityStrategy::Scatter => {
            let core_ids = core_affinity::get_core_ids()?;

            // Select core based on strategy
            let core_idx = match strategy {
                AffinityStrategy::Compact => {
                    // Pack threads together (sequential assignment)
                    thread_id % core_ids.len()
                }
                AffinityStrategy::Scatter => {
                    // Distribute threads (round-robin across sockets)
                    // This is a simplified scatter - ideally we'd know socket topology
                    let stride = core_ids.len() / get_thread_count();
                    (thread_id * stride.max(1)) % core_ids.len()
                }
                AffinityStrategy::None => unreachable!(),
            };

            let core_id = core_ids[core_idx];

            // Set affinity
            if core_affinity::set_for_current(core_id) {
                Some(core_id)
            } else {
                None
            }
        }
    }
}

/// Get the number of physical CPU cores
fn get_physical_cores() -> usize {
    core_affinity::get_core_ids().map_or(1, |ids| ids.len())
}

/// Track number of threads for scatter strategy
static THREAD_COUNT: AtomicUsize = AtomicUsize::new(0);

fn get_thread_count() -> usize {
    THREAD_COUNT.load(Ordering::Relaxed).max(1)
}

/// Set the total number of threads (call before creating thread pool)
pub fn set_thread_count(count: usize) {
    THREAD_COUNT.store(count, Ordering::Relaxed);
}

/// Estimate L3 cache size (fallback if system info unavailable)
fn estimate_l3_cache_size() -> usize {
    // Common L3 cache sizes
    // TODO: Use system info crate for accurate detection
    8 * 1024 * 1024 // 8MB default
}

/// Apply NUMA memory policy (Linux-specific)
///
/// # Design Note
///
/// NUMA support requires platform-specific code. This is a placeholder
/// that could be extended with libnuma bindings on Linux.
#[cfg(target_os = "linux")]
pub fn set_numa_policy(_policy: NumaPolicy) {
    // TODO: Implement with libnuma bindings
    // For now, rely on first-touch policy
}

#[cfg(not(target_os = "linux"))]
pub fn set_numa_policy(_policy: NumaPolicy) {
    // NUMA is primarily a Linux concern
}

/// Information about thread placement
#[derive(Debug)]
pub struct ThreadPlacement {
    pub thread_id: usize,
    pub core_id: Option<CoreId>,
    pub numa_node: Option<usize>,
}

impl ThreadPlacement {
    /// Create placement info for current thread
    pub fn current(thread_id: usize) -> Self {
        Self {
            thread_id,
            core_id: get_current_core(),
            numa_node: get_current_numa_node(),
        }
    }
}

/// Get current thread's core ID
fn get_current_core() -> Option<CoreId> {
    // This would need platform-specific implementation
    // For now, we can't query current affinity portably
    None
}

/// Get current thread's NUMA node
fn get_current_numa_node() -> Option<usize> {
    // This would need platform-specific implementation
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_affinity_strategy() {
        // Just test that strategies are defined correctly
        assert_ne!(AffinityStrategy::Compact, AffinityStrategy::Scatter);
    }

    #[test]
    fn test_performance_config() {
        let config = PerformanceConfig::auto_detect();
        assert!(config.chunk_size > 0);

        let small = PerformanceConfig::small_model();
        assert_eq!(small.affinity, AffinityStrategy::Compact);

        let large = PerformanceConfig::large_model();
        assert_eq!(large.affinity, AffinityStrategy::Scatter);
    }

    #[test]
    fn test_thread_count() {
        set_thread_count(4);
        assert_eq!(get_thread_count(), 4);

        set_thread_count(8);
        assert_eq!(get_thread_count(), 8);
    }

    #[test]
    fn test_physical_cores() {
        let cores = get_physical_cores();
        assert!(cores > 0);
    }
}
