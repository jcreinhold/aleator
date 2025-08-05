//! The gradient engine that manages compilation and caching.

#![allow(clippy::indexing_slicing)]

use dashmap::DashMap;
use std::any::TypeId;
use std::sync::{Arc, Mutex};

use super::compiler::Compiler;
use super::error::AutodiffError;
use super::ir::IR;
use super::memory::MemoryPool;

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

/// A compiled gradient function ready for execution.
pub struct CompiledGradient {
    /// Forward evaluation function pointer.
    /// Signature: fn(params: *const f64, outputs: *mut f64, memory: *mut u8) -> f64
    pub(crate) forward_fn: unsafe extern "C" fn(*const f64, *mut f64, *mut u8) -> f64,

    /// Gradient computation function pointer.
    /// Signature: fn(params: *const f64, grad: *mut f64, memory: *mut u8) -> f64
    pub(crate) gradient_fn: unsafe extern "C" fn(*const f64, *mut f64, *mut u8) -> f64,

    /// Pre-allocated memory for computation.
    pub(crate) memory_pool: MemoryPool,

    /// Number of parameters.
    pub(crate) num_params: usize,

    /// Metadata for debugging.
    #[allow(dead_code)]
    pub(crate) metadata: GradientMetadata,

    /// Expected number of operations for dynamic detection.
    #[allow(dead_code)]
    pub(crate) expected_operation_count: usize,
}

/// Metadata about a compiled gradient function.
#[derive(Clone, Debug)]
pub struct GradientMetadata {
    /// Number of operations in the trace.
    pub num_operations: usize,

    /// Compilation time in microseconds.
    pub compilation_time_us: u64,

    /// Size of generated code in bytes.
    pub code_size: usize,

    /// Number of parameters.
    pub num_params: usize,

    /// Whether SIMD was used.
    pub used_simd: bool,
}

impl CompiledGradient {
    /// Execute the forward function.
    pub fn forward(&self, params: &[f64]) -> Result<f64, AutodiffError> {
        if params.len() != self.num_params {
            return Err(AutodiffError::ParameterCount {
                expected: self.num_params,
                actual: params.len(),
            });
        }

        // Reset memory pool
        self.memory_pool.reset();

        // Execute compiled function
        let log_prob = unsafe {
            (self.forward_fn)(
                params.as_ptr(),
                std::ptr::null_mut(), // No outputs for forward pass
                self.memory_pool.as_ptr(),
            )
        };

        Ok(log_prob)
    }

    /// Compute gradient.
    pub fn gradient(&self, params: &[f64], grad_out: &mut [f64]) -> Result<f64, AutodiffError> {
        if params.len() != self.num_params {
            return Err(AutodiffError::ParameterCount {
                expected: self.num_params,
                actual: params.len(),
            });
        }

        if grad_out.len() != self.num_params {
            return Err(AutodiffError::ParameterCount {
                expected: self.num_params,
                actual: grad_out.len(),
            });
        }

        // Reset memory pool and gradient
        self.memory_pool.reset();
        grad_out.fill(0.0);

        // Execute compiled gradient function
        let log_prob = unsafe { (self.gradient_fn)(params.as_ptr(), grad_out.as_mut_ptr(), self.memory_pool.as_ptr()) };

        Ok(log_prob)
    }
}

/// The main gradient engine that manages compilation and caching.
pub struct GradientEngine {
    /// Compiled gradients indexed by program type ID.
    compiled_gradients: DashMap<TypeId, Arc<CompiledGradient>>,

    /// JIT compiler instance (shared, behind mutex for thread safety).
    compiler: Mutex<Compiler>,

    /// Engine configuration.
    config: EngineConfig,
}

impl GradientEngine {
    /// Create a new gradient engine with default configuration.
    pub fn new() -> Self {
        Self::with_config(EngineConfig::default())
    }

    /// Create a new gradient engine with custom configuration.
    pub fn with_config(config: EngineConfig) -> Self {
        Self {
            compiled_gradients: DashMap::new(),
            compiler: Mutex::new(Compiler::new(config.clone())),
            config,
        }
    }

    /// Get a compiled gradient for a program type, if it exists.
    pub fn get_compiled<P: 'static>(&self) -> Option<Arc<CompiledGradient>> {
        self.compiled_gradients
            .get(&TypeId::of::<P>())
            .map(|entry| Arc::clone(&entry))
    }

    /// Get a compiled gradient by type ID (for internal use).
    pub(crate) fn get_compiled_by_type_id(&self, type_id: TypeId) -> Option<Arc<CompiledGradient>> {
        self.compiled_gradients.get(&type_id).map(|entry| Arc::clone(&entry))
    }

    /// Store a compiled gradient for a program type.
    pub fn store_compiled<P: 'static>(&self, gradient: CompiledGradient) {
        self.compiled_gradients.insert(TypeId::of::<P>(), Arc::new(gradient));
    }

    /// Store a compiled gradient by type ID (for internal use).
    pub(crate) fn store_compiled_by_type_id(&self, type_id: TypeId, gradient: Arc<CompiledGradient>) {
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

    /// Compile an IR to machine code.
    pub(crate) fn compile_ir(&self, ir: IR) -> Result<CompiledGradient, AutodiffError> {
        // Lock the compiler for compilation
        let mut compiler = self.compiler.lock().unwrap();
        compiler.compile(ir)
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
