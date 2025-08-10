//! Gradient engine: caching and compilation management.
//!
//! ## Design Rationale
//!
//! We cache compiled gradients by program `TypeId` because NUTS repeatedly evaluates
//! the same model structure. This amortizes JIT compilation cost across thousands
//! of gradient evaluations, achieving the performance benefits that justify the
//! complexity of a compilation-based approach.
//!
//! ## Thread Safety Design
//!
//! `DashMap` provides lock-free concurrent caching while the new graph-based system
//! is thread-safe by design. This design prioritizes cache read performance
//! (the common case) while ensuring safe compilation.

#![allow(clippy::indexing_slicing)]

use dashmap::DashMap;
use std::any::TypeId;
use std::sync::Arc;

// Graph-based compilation
use super::compilation::compiled_gradient::{CompiledGradient, SharedCompiledGradient};

/// Configuration for the gradient engine.
#[derive(Clone, Debug)]
pub struct EngineConfig {
    /// Maximum trace size before falling back to tape-based autodiff.
    pub max_trace_size: usize,

    /// Optimization level (0-3).
    pub optimization_level: u8,

    /// Enable SIMD vectorization.
    pub enable_simd: bool,

    /// Memory pool size per gradient function.
    pub memory_pool_size: usize,

    /// Enable aggressive inlining.
    pub enable_inlining: bool,

    /// Enable debug information in compiled code.
    pub debug_info: bool,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            max_trace_size: 10_000,
            optimization_level: 2,
            enable_simd: true,
            memory_pool_size: 1024 * 1024, // 1MB
            enable_inlining: true,
            debug_info: cfg!(debug_assertions),
        }
    }
}

/// The main gradient engine that manages compilation and caching.
pub struct GradientEngine {
    /// Compiled gradients indexed by program type ID.
    compiled_gradients: DashMap<TypeId, SharedCompiledGradient>,

    /// Engine configuration.
    config: EngineConfig,
}

// SAFETY: GradientEngine is thread-safe:
// - DashMap is concurrent and thread-safe
// - All shared state is properly synchronized
unsafe impl Send for GradientEngine {}
unsafe impl Sync for GradientEngine {}

impl GradientEngine {
    /// Create a new gradient engine with default configuration.
    pub fn new() -> Self {
        Self::with_config(EngineConfig::default())
    }

    /// Create a new gradient engine with custom configuration.
    pub fn with_config(config: EngineConfig) -> Self {
        Self {
            compiled_gradients: DashMap::new(),
            config,
        }
    }

    /// Get a compiled gradient for a program type, if it exists.
    pub fn get_compiled<P: 'static>(&self) -> Option<SharedCompiledGradient> {
        self.compiled_gradients
            .get(&TypeId::of::<P>())
            .map(|entry| entry.clone())
    }

    /// Get a compiled gradient by type ID (for internal use).
    #[allow(dead_code)]
    pub(crate) fn get_compiled_by_type_id(&self, type_id: TypeId) -> Option<SharedCompiledGradient> {
        self.compiled_gradients.get(&type_id).map(|entry| entry.clone())
    }

    /// Store a compiled gradient for a program type.
    pub fn store_compiled<P: 'static>(&self, gradient: CompiledGradient) {
        self.compiled_gradients
            .insert(TypeId::of::<P>(), SharedCompiledGradient::new(gradient));
    }

    /// Store a compiled gradient by type ID (for internal use).
    pub(crate) fn store_compiled_by_type_id(&self, type_id: TypeId, gradient: SharedCompiledGradient) {
        self.compiled_gradients.insert(type_id, gradient);
    }

    /// Clear all compiled gradients.
    pub fn clear_cache(&self) {
        self.compiled_gradients.clear();
    }

    /// Get the number of compiled gradients in the cache.
    pub fn cache_size(&self) -> usize {
        self.compiled_gradients.len()
    }

    /// Get the configuration.
    pub const fn config(&self) -> &EngineConfig {
        &self.config
    }

    /// Create a gradient context for a specific program type.
    pub fn create_context<P: 'static>(self: &Arc<Self>) -> super::context::GradientContext {
        super::context::GradientContext::new::<P>(Arc::clone(self))
    }
}

impl Default for GradientEngine {
    fn default() -> Self {
        Self::new()
    }
}
