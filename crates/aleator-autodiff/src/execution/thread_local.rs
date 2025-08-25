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

use crate::api::{AutodiffError, ComputationResult};
use crate::compilation::CompilationGraph;
use crate::jit::{OwnedJitFunction, compile_graph, compile_graph_forward, execute_function};

#[cfg(debug_assertions)]
use crate::infrastructure::debug::ErrorContext;

thread_local! {
    /// Thread-local executor instance.
    /// Each thread gets its own executor with its own JIT cache.
    static EXECUTOR: RefCell<ThreadLocalExecutor> =
        RefCell::new(ThreadLocalExecutor::new());

    /// Thread-local error context for debugging (debug builds only).
    #[cfg(debug_assertions)]
    pub(crate) static ERROR_CONTEXT: RefCell<ErrorContext> = const { RefCell::new(ErrorContext::new()) };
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

/// Get the current error context for debugging (debug builds only).
///
/// This provides access to any mathematical errors that occurred during
/// the last gradient computation in this thread.
///
/// # Returns
///
/// A formatted string describing any errors, or None if no errors occurred.
#[cfg(debug_assertions)]
pub fn get_error_context() -> Option<String> {
    ERROR_CONTEXT.with(|ctx| {
        let context = ctx.borrow();
        if context.has_errors() {
            Some(context.format_errors())
        } else {
            None
        }
    })
}

/// Clear the error context (debug builds only).
#[cfg(debug_assertions)]
pub fn clear_error_context() {
    ERROR_CONTEXT.with(|ctx| {
        *ctx.borrow_mut() = ErrorContext::new();
    });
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
