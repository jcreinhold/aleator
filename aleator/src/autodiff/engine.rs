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
//! `DashMap` provides lock-free concurrent caching while `Mutex` serializes access
//! to the non-thread-safe Cranelift `JITModule`. This design prioritizes cache
//! read performance (the common case) while ensuring safe compilation.

#![allow(clippy::indexing_slicing)]

use dashmap::DashMap;
use std::any::TypeId;
use std::sync::{Arc, Mutex};

use super::compilation::compiler::Compiler;
use super::compilation::ir::IR;
use super::debug::{clear_debug_context, get_debug_context, setup_debug_context};
use super::error::AutodiffError;
use super::memory::pool::MemoryPool;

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
    ///
    /// # Errors
    ///
    /// Returns error if parameter count mismatches or execution fails.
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

    /// Execute forward function with debugging support.
    ///
    /// ## Design Choice
    ///
    /// We provide a separate debug method rather than always checking for errors
    /// to maintain zero overhead in production. Debug mode captures detailed error
    /// context that helps diagnose mathematical issues in probabilistic models.
    ///
    /// # Errors
    ///
    /// Returns error if parameters are invalid, execution fails, or mathematical
    /// errors occur (NaN, infinity, domain violations).
    pub fn forward_with_debug(&self, params: &[f64]) -> Result<f64, AutodiffError> {
        if params.len() != self.num_params {
            return Err(AutodiffError::ParameterCount {
                expected: self.num_params,
                actual: params.len(),
            });
        }

        // Set up debug context
        setup_debug_context();

        // Store parameters for error reporting
        if let Some(mut ctx) = get_debug_context() {
            ctx.parameters = params.to_vec();
        }

        // Reset memory pool
        self.memory_pool.reset();

        // Execute compiled function
        let log_prob = unsafe { (self.forward_fn)(params.as_ptr(), std::ptr::null_mut(), self.memory_pool.as_ptr()) };

        // Check for errors
        if let Some(ctx) = get_debug_context() {
            if ctx.has_errors() {
                clear_debug_context();
                return Err(AutodiffError::Trace(ctx.format_errors()));
            }
        }

        // Check for non-finite result
        if !log_prob.is_finite() {
            let error_msg = if log_prob.is_nan() {
                "NaN produced in log probability computation - check for invalid operations"
            } else {
                "Infinite log probability - check for numerical overflow or underflow"
            };
            clear_debug_context();
            return Err(AutodiffError::Trace(error_msg.to_string()));
        }

        clear_debug_context();
        Ok(log_prob)
    }

    /// Compute gradient.
    ///
    /// # Errors
    ///
    /// Returns error if parameter count mismatches or execution fails.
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

    /// Compute gradient with debugging support.
    ///
    /// # Errors
    ///
    /// Returns error if parameters are invalid, execution fails, or mathematical
    /// errors occur. Provides detailed error context for debugging.
    pub fn gradient_with_debug(&self, params: &[f64], grad_out: &mut [f64]) -> Result<f64, AutodiffError> {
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

        // Set up debug context
        setup_debug_context();

        // Store parameters for error reporting
        if let Some(mut ctx) = get_debug_context() {
            ctx.parameters = params.to_vec();
        }

        // Reset memory pool and gradient
        self.memory_pool.reset();
        grad_out.fill(0.0);

        // Execute compiled gradient function
        let log_prob = unsafe { (self.gradient_fn)(params.as_ptr(), grad_out.as_mut_ptr(), self.memory_pool.as_ptr()) };

        // Check for errors
        if let Some(ctx) = get_debug_context() {
            if ctx.has_errors() {
                clear_debug_context();
                return Err(AutodiffError::Trace(ctx.format_errors()));
            }
        }

        // Check for non-finite results
        if !log_prob.is_finite() {
            let error_msg = if log_prob.is_nan() {
                "NaN in log probability - check model for invalid operations"
            } else {
                "Infinite log probability - check for overflow/underflow"
            };
            clear_debug_context();
            return Err(AutodiffError::Trace(error_msg.to_string()));
        }

        // Check gradient for non-finite values
        for (i, &grad) in grad_out.iter().enumerate() {
            if !grad.is_finite() {
                let error_msg = format!(
                    "Non-finite gradient at parameter {}: {} - model may be poorly conditioned",
                    i,
                    if grad.is_nan() { "NaN" } else { "Infinity" }
                );
                clear_debug_context();
                return Err(AutodiffError::Trace(error_msg));
            }
        }

        clear_debug_context();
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

// SAFETY: GradientEngine is thread-safe:
// - DashMap is concurrent and thread-safe
// - Mutex<Compiler> provides exclusive access to non-Send Compiler
// - The Mutex ensures only one thread can access the JITModule at a time
// - All shared state is properly synchronized
#[allow(clippy::non_send_fields_in_send_ty)] // Mutex provides synchronization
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
    #[allow(dead_code)]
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
    #[allow(clippy::unwrap_in_result)] // Mutex poisoning is unrecoverable
    pub(crate) fn compile_ir(&self, ir: &IR) -> Result<CompiledGradient, AutodiffError> {
        // Lock the compiler for compilation
        #[allow(clippy::unwrap_used)] // Mutex poisoning is unrecoverable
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
