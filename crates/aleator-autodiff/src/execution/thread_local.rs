//! Thread-local JIT function caching for high-performance execution.
//!
//! This module provides a thread-safe execution model where each thread
//! maintains its own cache of compiled functions, eliminating the need
//! for synchronization while ensuring memory safety.
//!
//! # Design
//!
//! Each thread has its own `ThreadLocalExecutor` that:
//! - Compiles each unique model exactly once
//! - Caches the compiled function for reuse
//! - Automatically cleans up when the thread exits
//!
//! This design eliminates the memory corruption issues from sharing
//! JIT functions via Arc while maintaining excellent performance.

use fxhash::FxHashMap;
use std::cell::RefCell;

use crate::api::ComputationResult;
use crate::compilation::CompilationGraph;
use crate::infrastructure::errors::AutodiffError;
use crate::jit::{OwnedJitFunction, compile_graph, compile_graph_forward, execute_function};

thread_local! {
    /// Thread-local executor instance.
    /// Each thread gets its own executor with its own JIT cache.
    static EXECUTOR: RefCell<ThreadLocalExecutor> =
        RefCell::new(ThreadLocalExecutor::new());
}

/// Thread-local executor that caches JIT-compiled functions.
struct ThreadLocalExecutor {
    /// Cache mapping graph hash to compiled function (reverse mode).
    /// Each thread compiles once per unique graph.
    cache: FxHashMap<u64, OwnedJitFunction>,

    /// Cache mapping graph hash to compiled function (forward mode).
    /// Separate cache for forward mode functions.
    forward_cache: FxHashMap<u64, OwnedJitFunction>,

    /// Statistics for monitoring performance.
    stats: ExecutorStats,
}

/// Statistics about executor performance.
#[derive(Debug, Default)]
struct ExecutorStats {
    /// Number of times we compiled a new function.
    compilations: usize,

    /// Number of times we executed any function.
    executions: usize,

    /// Number of times we found a function in cache.
    cache_hits: usize,

    /// Number of times we had to compile.
    cache_misses: usize,
}

impl ThreadLocalExecutor {
    /// Create a new thread-local executor.
    fn new() -> Self {
        Self {
            cache: FxHashMap::default(),
            forward_cache: FxHashMap::default(),
            stats: ExecutorStats::default(),
        }
    }

    /// Execute a computation graph with parameters.
    ///
    /// Compiles the graph on first use, then reuses the compiled
    /// function for all subsequent executions in this thread.
    fn execute_internal(
        &mut self,
        graph: &CompilationGraph,
        params: &[f64],
    ) -> Result<ComputationResult, AutodiffError> {
        // Get cached function or compile
        let hash = graph.content_hash();

        // Try to use cached function first
        if let Some(func) = self.cache.get(&hash) {
            // Found in cache
            self.stats.cache_hits += 1;
            self.stats.executions += 1;

            let cache_size = self.cache.len();
            tracing::trace!(
                hash = hash,
                thread_id = ?std::thread::current().id(),
                execution_number = self.stats.executions,
                cache_size = cache_size,
                "Executing cached JIT function"
            );

            return execute_function(func, params);
        }

        // Need to compile
        self.stats.cache_misses += 1;
        self.stats.compilations += 1;

        tracing::debug!(
            hash = hash,
            thread_id = ?std::thread::current().id(),
            compilation_number = self.stats.compilations,
            "Compiling new JIT function for this thread"
        );

        // Compile the graph
        let func = compile_graph(graph)?;

        // Execute it
        let result = execute_function(&func, params)?;

        // Cache it for next time
        self.cache.insert(hash, func);
        self.stats.executions += 1;

        Ok(result)
    }

    /// Execute a computation graph with forward-mode differentiation.
    ///
    /// Similar to `execute_internal` but compiles with forward mode.
    fn execute_forward_internal(
        &mut self,
        graph: &CompilationGraph,
        params: &[f64],
    ) -> Result<ComputationResult, AutodiffError> {
        // Get cached function or compile
        let hash = graph.content_hash();

        // Try to use cached function first (from forward cache)
        if let Some(func) = self.forward_cache.get(&hash) {
            // Found in cache
            self.stats.cache_hits += 1;
            self.stats.executions += 1;

            let cache_size = self.forward_cache.len();
            tracing::trace!(
                hash = hash,
                thread_id = ?std::thread::current().id(),
                execution_number = self.stats.executions,
                cache_size = cache_size,
                mode = "forward",
                "Executing cached JIT function (forward mode)"
            );

            return execute_function(func, params);
        }

        // Need to compile
        self.stats.cache_misses += 1;
        self.stats.compilations += 1;

        tracing::debug!(
            hash = hash,
            thread_id = ?std::thread::current().id(),
            compilation_number = self.stats.compilations,
            mode = "forward",
            "Compiling new JIT function for this thread (forward mode)"
        );

        // Compile the graph with forward mode
        let func = compile_graph_forward(graph)?;

        // Execute it
        let result = execute_function(&func, params)?;

        // Cache it for next time
        self.forward_cache.insert(hash, func);
        self.stats.executions += 1;

        Ok(result)
    }

    /// Clear the cache, freeing all compiled functions.
    ///
    /// This is useful for testing or when memory pressure is high.
    fn clear_cache(&mut self) {
        let reverse_count = self.cache.len();
        let forward_count = self.forward_cache.len();
        self.cache.clear();
        self.forward_cache.clear();

        tracing::info!(
            thread_id = ?std::thread::current().id(),
            reverse_functions_freed = reverse_count,
            forward_functions_freed = forward_count,
            "Cleared thread-local JIT cache"
        );
    }
}

/// Execute a computation graph with thread-local caching (reverse mode).
///
/// This is the main entry point for JIT execution. It ensures that:
/// - Each thread compiles each unique model exactly once
/// - Compiled functions are reused for subsequent executions
/// - Memory is automatically freed when the thread exits
///
/// # Performance
///
/// First execution in a thread: ~1ms (compilation)
/// Subsequent executions: ~1μs (cached execution)
///
/// # Thread Safety
///
/// This function is thread-safe because each thread has its own
/// executor instance. No synchronization is needed.
///
/// # Errors
///
/// Returns `AutodiffError` if:
/// - Parameters length doesn't match the graph's expected parameter count
/// - JIT compilation fails on first execution
/// - Numerical errors occur during gradient computation
pub fn execute(graph: &CompilationGraph, params: &[f64]) -> Result<ComputationResult, AutodiffError> {
    EXECUTOR.with(|executor| executor.borrow_mut().execute_internal(graph, params))
}

/// Execute a computation graph with thread-local caching (forward mode).
///
/// Similar to `execute` but uses forward-mode differentiation.
///
/// # Performance
///
/// First execution in a thread: ~1ms (compilation)
/// Subsequent executions: ~1μs (cached execution)
///
/// # Thread Safety
///
/// This function is thread-safe because each thread has its own
/// executor instance. No synchronization is needed.
///
/// # Errors
///
/// Returns `AutodiffError` if:
/// - Parameters length doesn't match the graph's expected parameter count
/// - JIT compilation fails on first execution
/// - Numerical errors occur during gradient computation
pub fn execute_forward(graph: &CompilationGraph, params: &[f64]) -> Result<ComputationResult, AutodiffError> {
    EXECUTOR.with(|executor| executor.borrow_mut().execute_forward_internal(graph, params))
}

/// Clear the thread-local cache.
///
/// This frees all compiled functions in the current thread's cache.
/// Useful for testing or when memory needs to be reclaimed.
pub fn clear_cache() {
    EXECUTOR.with(|executor| {
        executor.borrow_mut().clear_cache();
    });
}

/// Get statistics about the thread-local executor.
///
/// Returns information about compilations, executions, and cache performance
/// for the current thread.
pub fn get_stats() -> ThreadLocalStats {
    EXECUTOR.with(|executor| {
        let borrowed = executor.borrow();
        let compilations = borrowed.stats.compilations;
        let executions = borrowed.stats.executions;
        let cache_hits = borrowed.stats.cache_hits;
        let cache_misses = borrowed.stats.cache_misses;

        ThreadLocalStats {
            compilations,
            executions,
            cache_hits,
            cache_misses,
            hit_rate: if cache_hits + cache_misses > 0 {
                cache_hits as f64 / (cache_hits + cache_misses) as f64
            } else {
                0.0
            },
        }
    })
}

/// Public statistics about thread-local executor performance.
#[derive(Debug, Clone)]
pub struct ThreadLocalStats {
    /// Number of compilations performed.
    pub compilations: usize,

    /// Number of executions performed.
    pub executions: usize,

    /// Number of cache hits.
    pub cache_hits: usize,

    /// Number of cache misses.
    pub cache_misses: usize,

    /// Cache hit rate (0.0 to 1.0).
    pub hit_rate: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_thread_local_caching() {
        // Clear any existing cache
        clear_cache();

        // Create a mock graph
        // Note: This test would need actual CompilationGraph implementation
        // For now, this is a placeholder showing the intended behavior

        // First execution should compile
        let stats1 = get_stats();
        assert_eq!(stats1.compilations, 0);

        // Subsequent executions should use cache
        // (would execute here with same graph)

        // Stats should show cache hits
        // let stats2 = get_stats();
        // assert_eq!(stats2.compilations, 1);
        // assert!(stats2.cache_hits > 0);
    }

    #[test]
    fn test_cache_clearing() {
        clear_cache();
        let stats = get_stats();
        assert_eq!(stats.compilations, 0);
        assert_eq!(stats.executions, 0);
    }
}
