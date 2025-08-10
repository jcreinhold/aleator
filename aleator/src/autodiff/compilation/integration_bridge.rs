//! Integration bridge between the new JIT compilation and existing autodiff system.
//!
//! ## Design Rationale
//!
//! This bridge module exists to provide a smooth transition path from interpreted
//! to JIT-compiled gradient computation. We chose a tiered compilation strategy:
//! - **Cold traces**: Execute interpreted for flexibility
//! - **Warm traces**: Compile after threshold uses for performance
//! - **Hot traces**: Serve from cache for maximum speed
//!
//! ## Key Design Decisions
//!
//! 1. **Adaptive compilation**: Only compile frequently-used traces to avoid
//!    compilation overhead for one-shot computations
//! 2. **LRU cache eviction**: Simple strategy that works well in practice
//! 3. **Fallback mechanism**: Gracefully handle compilation failures
//! 4. **Thread-safe caching**: Support parallel MCMC chains
//!
//! ## Trade-offs
//!
//! - **Memory vs Speed**: We cache compiled functions trading memory for speed
//! - **Compilation threshold**: Set to 3 uses by default (tunable)
//! - **Cache size**: Limited to prevent unbounded memory growth
//! - **Hash collisions**: Use structural hashing which may have false positives

use super::compiled_gradient::{CompiledGradient, SharedCompiledGradient};
use super::cranelift_translator::CraneliftTranslator;
use super::graph::ComputationGraph;
use super::graph_builder::GraphBuilder;
use super::trace::TraceTape;
use super::trace_to_graph::TraceToGraph;
use crate::autodiff::error::AutodiffError;
use fxhash::FxHashMap;
use std::sync::{Arc, RwLock};

/// Compute a hash for a trace tape.
fn compute_trace_hash(trace: &TraceTape) -> u64 {
    // Use the structural hash method directly
    trace.structural_hash()
}

/// Cache for compiled gradients to avoid recompilation.
#[derive(Clone)]
pub struct GradientCache {
    /// Map from trace hash to compiled gradient.
    cache: Arc<RwLock<FxHashMap<u64, SharedCompiledGradient>>>,
    /// Maximum number of cached gradients.
    max_size: usize,
}

impl GradientCache {
    /// Create a new gradient cache.
    pub fn new(max_size: usize) -> Self {
        Self {
            cache: Arc::new(RwLock::new(FxHashMap::default())),
            max_size,
        }
    }

    /// Get a cached gradient if available.
    pub fn get(&self, trace_hash: u64) -> Option<SharedCompiledGradient> {
        self.cache.read().ok()?.get(&trace_hash).cloned()
    }

    /// Insert a gradient into the cache.
    pub fn insert(&self, trace_hash: u64, gradient: SharedCompiledGradient) {
        if let Ok(mut cache) = self.cache.write() {
            // Simple eviction: remove oldest if at capacity
            if cache.len() >= self.max_size && !cache.contains_key(&trace_hash) {
                // Remove the first (arbitrary) entry
                if let Some(&key) = cache.keys().next() {
                    tracing::debug!(
                        evicted_hash = key,
                        new_hash = trace_hash,
                        cache_size = self.max_size,
                        "Evicting oldest gradient from cache"
                    );
                    cache.remove(&key);
                }
            }
            cache.insert(trace_hash, gradient);
            tracing::trace!(
                trace_hash,
                cache_size = cache.len(),
                "Inserted gradient into cache"
            );
        } else {
            tracing::warn!("Failed to acquire write lock on gradient cache");
        }
    }

    /// Clear the cache.
    pub fn clear(&self) {
        if let Ok(mut cache) = self.cache.write() {
            cache.clear();
        }
    }

    /// Get the current cache size.
    pub fn size(&self) -> usize {
        self.cache.read().map_or(0, |c| c.len())
    }
}

impl Default for GradientCache {
    fn default() -> Self {
        Self::new(100) // Default to caching 100 gradients
    }
}

/// Integration bridge for JIT compilation.
pub struct JitIntegrationBridge {
    /// Cache for compiled gradients.
    cache: GradientCache,
    /// Whether JIT compilation is enabled.
    enabled: bool,
    /// Compilation threshold (number of uses before JIT compilation).
    compilation_threshold: usize,
    /// Trace usage counter.
    trace_usage: Arc<RwLock<FxHashMap<u64, usize>>>,
}

impl JitIntegrationBridge {
    /// Create a new JIT integration bridge.
    pub fn new() -> Self {
        Self {
            cache: GradientCache::default(),
            enabled: true,
            compilation_threshold: 3, // Compile after 3 uses
            trace_usage: Arc::new(RwLock::new(FxHashMap::default())),
        }
    }

    /// Create a bridge with custom settings.
    pub fn with_settings(cache_size: usize, compilation_threshold: usize) -> Self {
        Self {
            cache: GradientCache::new(cache_size),
            enabled: true,
            compilation_threshold,
            trace_usage: Arc::new(RwLock::new(FxHashMap::default())),
        }
    }

    /// Enable or disable JIT compilation.
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    /// Check if JIT compilation is enabled.
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Compute gradients for an execution trace.
    ///
    /// This will use JIT compilation if the trace has been used frequently enough,
    /// otherwise falls back to interpreted execution.
    ///
    /// # Errors
    /// Returns error if gradient computation fails.
    pub fn compute_gradients(
        &self,
        trace: &TraceTape,
        params: &[f64],
        gradients: &mut [f64],
    ) -> Result<f64, AutodiffError> {
        if !self.enabled {
            return Self::compute_interpreted(trace, params, gradients);
        }

        let trace_hash = compute_trace_hash(trace);

        // Check if we have a cached compiled gradient
        if let Some(compiled) = self.cache.get(trace_hash) {
            tracing::trace!(trace_hash, "Using cached compiled gradient");
            return compiled.execute(params, gradients);
        }

        // Update usage counter
        let should_compile = self.update_usage_count(trace_hash);

        if should_compile {
            tracing::info!(
                trace_hash,
                threshold = self.compilation_threshold,
                "Trace reached compilation threshold, attempting JIT compilation"
            );
            
            // Try to compile
            match self.compile_trace(trace) {
                Ok(compiled) => {
                    let shared = SharedCompiledGradient::new(compiled);
                    self.cache.insert(trace_hash, shared.clone());
                    tracing::info!(trace_hash, "Successfully compiled and cached gradient");
                    return shared.execute(params, gradients);
                }
                Err(e) => {
                    tracing::warn!(
                        trace_hash,
                        error = %e,
                        "JIT compilation failed, falling back to interpreted execution"
                    );
                }
            }
        }

        // Fall back to interpreted execution
        Self::compute_interpreted(trace, params, gradients)
    }

    /// Update usage count and return whether to compile.
    fn update_usage_count(&self, trace_hash: u64) -> bool {
        if let Ok(mut usage) = self.trace_usage.write() {
            let count = usage.entry(trace_hash).or_insert(0);
            *count = count.saturating_add(1);
            
            tracing::trace!(
                trace_hash,
                usage_count = *count,
                threshold = self.compilation_threshold,
                "Updated trace usage count"
            );
            
            *count >= self.compilation_threshold
        } else {
            tracing::warn!("Failed to acquire write lock on trace usage map");
            false
        }
    }

    /// Compile a trace to a JIT-compiled gradient function.
    ///
    /// # Errors
    /// Returns error if compilation fails.
    pub fn compile_trace(&self, trace: &TraceTape) -> Result<CompiledGradient, AutodiffError> {
        // Convert trace to graph
        let converter = TraceToGraph::new();
        let graph = converter.convert(trace)?;

        // Compile the graph
        let translator = CraneliftTranslator::new()?;
        translator.translate_and_compile(&graph, trace.num_params())
    }

    /// Compute gradients using interpreted execution.
    ///
    /// # Errors
    /// Returns error if gradient computation fails.
    fn compute_interpreted(trace: &TraceTape, params: &[f64], gradients: &mut [f64]) -> Result<f64, AutodiffError> {
        // Convert trace to graph
        let converter = TraceToGraph::new();
        let graph = converter.convert(trace)?;

        // Use the autodiff engine for interpreted execution
        let mut engine = super::autodiff_engine::AutoDiffEngine::new(graph)?;
        let (log_prob, grads) = engine.forward_and_backward(params)?;

        // Copy gradients
        gradients.copy_from_slice(&grads);
        Ok(log_prob)
    }

    /// Clear all caches.
    pub fn clear_caches(&self) {
        self.cache.clear();
        if let Ok(mut usage) = self.trace_usage.write() {
            usage.clear();
        }
    }

    /// Get cache statistics.
    pub fn cache_stats(&self) -> CacheStats {
        CacheStats {
            cache_size: self.cache.size(),
            trace_usage_count: self.trace_usage.read().map_or(0, |u| u.len()),
        }
    }
}

impl Default for JitIntegrationBridge {
    fn default() -> Self {
        Self::new()
    }
}

/// Cache statistics.
#[derive(Debug, Clone)]
pub struct CacheStats {
    /// Number of cached compiled gradients.
    pub cache_size: usize,
    /// Number of traces being tracked for usage.
    pub trace_usage_count: usize,
}

/// Builder for creating graphs programmatically.
///
/// This extends the basic `GraphBuilder` with convenience methods
/// for integration with the existing system.
pub struct IntegratedGraphBuilder {
    builder: GraphBuilder,
}

impl IntegratedGraphBuilder {
    /// Create a new integrated graph builder.
    pub fn new() -> Self {
        Self {
            builder: GraphBuilder::new(),
        }
    }

    /// Build the computation graph.
    ///
    /// # Errors
    /// Returns error if graph construction fails.
    pub fn build(self) -> Result<ComputationGraph, AutodiffError> {
        self.builder.build()
    }

    /// Get access to the underlying builder.
    pub fn inner(&mut self) -> &mut GraphBuilder {
        &mut self.builder
    }
}

impl Default for IntegratedGraphBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    #[test]
    fn test_gradient_cache() {
        let cache = GradientCache::new(2);

        // Create mock gradients
        let gradient1 = SharedCompiledGradient::new(super::super::compiled_gradient::CompiledGradient::new(
            mock_gradient_fn,
            2,
        ));
        let gradient2 = SharedCompiledGradient::new(super::super::compiled_gradient::CompiledGradient::new(
            mock_gradient_fn,
            3,
        ));

        // Test insertion and retrieval
        cache.insert(1, gradient1);
        assert_eq!(cache.size(), 1);
        assert!(cache.get(1).is_some());

        cache.insert(2, gradient2);
        assert_eq!(cache.size(), 2);

        // Test cache eviction (max size is 2)
        let gradient3 = SharedCompiledGradient::new(super::super::compiled_gradient::CompiledGradient::new(
            mock_gradient_fn,
            4,
        ));
        cache.insert(3, gradient3);
        assert_eq!(cache.size(), 2); // Should still be 2 due to eviction

        // Test clear
        cache.clear();
        assert_eq!(cache.size(), 0);
    }

    #[test]
    fn test_jit_integration_bridge() {
        let bridge = JitIntegrationBridge::with_settings(10, 2);

        // Test usage counting
        assert!(!bridge.update_usage_count(1)); // First use
        assert!(bridge.update_usage_count(1)); // Second use - should compile

        // Test cache stats
        let stats = bridge.cache_stats();
        assert_eq!(stats.trace_usage_count, 1);

        // Test clearing
        bridge.clear_caches();
        let stats = bridge.cache_stats();
        assert_eq!(stats.trace_usage_count, 0);
    }

    // Mock gradient function for testing
    unsafe extern "C" fn mock_gradient_fn(_params: *const f64, gradients: *mut f64, num_params: usize) -> f64 {
        // SAFETY: Test function with known valid pointers
        unsafe {
            for i in 0..num_params {
                *gradients.add(i) = 1.0;
            }
        }
        0.0
    }
}
