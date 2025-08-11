//! Modular JIT compiler for gradient functions.
//!
//! This module is organized by compilation phase rather than by operation,
//! maintaining locality while avoiding the monolithic structure.

#![allow(clippy::arithmetic_side_effects)]

mod backward_pass;
mod forward_pass;
pub mod types;

// Forward pass compilation modules
mod forward;

// Backward pass compilation modules
mod backward;

use cranelift_codegen::ir::{AbiParam, Signature, types as ir_types};
use cranelift_codegen::isa::{CallConv, TargetIsa};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module};
use std::sync::Arc;

// Import feature detection macros
#[cfg(target_arch = "aarch64")]
use std::arch::is_aarch64_feature_detected;

use super::ir::IR;
use crate::autodiff::engine::{CompiledGradient, EngineConfig, GradientMetadata};
use crate::autodiff::error::AutodiffError;
use crate::autodiff::memory::pool::MemoryPool;

use self::backward_pass::compile_backward_pass;
use self::forward_pass::compile_forward_pass;

/// JIT compiler for gradient functions.
pub struct Compiler {
    /// The JIT module.
    pub(crate) module: JITModule,

    /// Target ISA.
    pub(crate) isa: Arc<dyn TargetIsa>,

    /// Configuration.
    pub(crate) config: EngineConfig,

    /// Function ID for log libcall.
    pub(crate) log_func: Option<cranelift_module::FuncId>,

    /// Function ID for exp libcall.
    pub(crate) exp_func: Option<cranelift_module::FuncId>,
}

impl Compiler {
    /// Create a new compiler with the given configuration.
    ///
    /// # Panics
    ///
    /// Panics if Cranelift configuration is invalid or ISA creation fails.
    /// These are unrecoverable system-level failures indicating unsupported platform.
    pub fn new(config: EngineConfig) -> Self {
        // Configure Cranelift
        let mut flag_builder = settings::builder();

        // Set optimization level
        #[allow(clippy::match_same_arms)]
        let opt_level = match config.optimization_level {
            0 => "none",
            1 => "speed",
            2 => "speed_and_size",
            _ => "speed",
        };
        #[allow(clippy::unwrap_used)] // Cranelift configuration is infallible with valid opt levels
        flag_builder.set("opt_level", opt_level).unwrap();

        // Create ISA builder - Cranelift's native builder automatically detects SIMD features
        #[allow(clippy::unwrap_used)] // Platform support checked at build time
        let isa_builder = cranelift_native::builder().unwrap();

        // Log SIMD availability if requested
        if config.enable_simd {
            Self::log_simd_features();
        }

        #[allow(clippy::unwrap_used)] // ISA creation is infallible with valid configuration
        let isa = isa_builder.finish(settings::Flags::new(flag_builder)).unwrap();

        #[allow(clippy::unwrap_used)] // JIT builder creation is infallible
        let builder = JITBuilder::new(cranelift_module::default_libcall_names()).unwrap();
        let mut module = JITModule::new(builder);

        // Declare math libcalls
        let mut sig = Signature::new(CallConv::SystemV);
        sig.params.push(AbiParam::new(ir_types::F64));
        sig.returns.push(AbiParam::new(ir_types::F64));

        let log_func = module.declare_function("log", Linkage::Import, &sig).ok();
        let exp_func = module.declare_function("exp", Linkage::Import, &sig).ok();

        Self {
            module,
            isa,
            config,
            log_func,
            exp_func,
        }
    }

    /// Log available SIMD features for the current platform.
    fn log_simd_features() {
        // Log platform-specific SIMD information
        #[cfg(target_arch = "x86_64")]
        {
            // Check for available SIMD features
            if is_x86_feature_detected!("sse2") {
                tracing::debug!("SIMD enabled for x86_64: SSE2 available");
            }
            if is_x86_feature_detected!("avx") {
                tracing::debug!("SIMD enabled for x86_64: AVX available");
            }
            if is_x86_feature_detected!("avx2") {
                tracing::debug!("SIMD enabled for x86_64: AVX2 available");
            }
            if is_x86_feature_detected!("avx512f") {
                tracing::debug!("SIMD enabled for x86_64: AVX-512 available");
            }
        }

        // For ARM architectures
        #[cfg(target_arch = "aarch64")]
        {
            // NEON is baseline for aarch64, so it's always available
            tracing::debug!("SIMD enabled for aarch64 architecture (NEON)");

            // Check for additional SIMD features if available
            if is_aarch64_feature_detected!("neon") {
                tracing::debug!("NEON SIMD confirmed available");
            }
            if is_aarch64_feature_detected!("sve") {
                tracing::debug!("SVE (Scalable Vector Extension) available");
            }
        }

        // Note: Cranelift's native builder automatically detects and enables
        // available SIMD features on the host CPU.
    }

    /// Compile IR to machine code.
    ///
    /// # Errors
    ///
    /// Returns error if compilation fails or invalid IR is provided.
    pub fn compile(&mut self, ir: &IR) -> Result<CompiledGradient, AutodiffError> {
        let start = std::time::Instant::now();

        // Debug: print IR instructions
        tracing::debug!("Compiling IR with {} instructions:", ir.instructions.len());
        for (i, inst) in ir.instructions.iter().enumerate() {
            tracing::debug!("  [{}] {:?}", i, inst);
        }

        // Create forward function
        let forward_fn = compile_forward_pass(&mut self.module, &self.isa, ir, self.log_func, self.exp_func)?;

        // Create gradient function
        let gradient_fn = compile_backward_pass(&mut self.module, &self.isa, ir, self.log_func, self.exp_func)?;

        // Create memory pool
        let memory_pool = MemoryPool::new(ir.memory_requirements);

        let compilation_time_us = start.elapsed().as_micros() as u64;

        Ok(CompiledGradient {
            forward_fn,
            gradient_fn,
            memory_pool,
            num_params: ir.num_params,
            metadata: GradientMetadata {
                num_operations: ir.instructions.len(),
                compilation_time_us,
                // Estimate code size based on instruction count
                // Each instruction generates roughly 10-50 bytes of machine code
                // Forward + gradient functions, so multiply by 2
                code_size: ir.instructions.len() * 30 * 2,
                num_params: ir.num_params,
                used_simd: self.config.enable_simd,
            },
            expected_operation_count: ir.instructions.len(),
        })
    }
}
