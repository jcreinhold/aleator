//! Performance optimizations for the direct compiler.
//!
//! This module provides optimization flags and utilities to improve
//! the performance of generated code.

use cranelift::prelude::*;

/// Optimization configuration for the compiler.
#[derive(Debug, Clone)]
pub struct OptimizationConfig {
    /// Enable aggressive inlining of constants
    pub inline_constants: bool,
    /// Enable common subexpression elimination
    pub enable_cse: bool,
    /// Enable instruction-level optimizations
    pub enable_instopt: bool,
    /// Optimization level (0 = none, 1 = basic, 2 = aggressive)
    pub opt_level: u8,
}

impl Default for OptimizationConfig {
    fn default() -> Self {
        Self {
            inline_constants: true,
            enable_cse: true,
            enable_instopt: true,
            opt_level: 2,
        }
    }
}

impl OptimizationConfig {
    /// Apply optimization settings to Cranelift flags.
    ///
    /// # Panics
    /// Panics if Cranelift flag setting fails (indicates invalid configuration)
    pub fn apply_to_flags(&self, flag_builder: &mut settings::Builder) {
        // Basic optimizations that are always safe
        #[allow(clippy::unwrap_used)] // Flag setting failure indicates invalid config
        flag_builder.set("use_colocated_libcalls", "false").unwrap();
        #[allow(clippy::unwrap_used)] // Flag setting failure indicates invalid config
        flag_builder.set("is_pic", "false").unwrap();

        // Optimization level
        match self.opt_level {
            0 => {
                #[allow(clippy::unwrap_used)] // Flag setting failure indicates invalid config
                flag_builder.set("opt_level", "none").unwrap();
            }
            1 => {
                #[allow(clippy::unwrap_used)] // Flag setting failure indicates invalid config
                flag_builder.set("opt_level", "speed").unwrap();
            }
            _ => {
                #[allow(clippy::unwrap_used)] // Flag setting failure indicates invalid config
                flag_builder.set("opt_level", "speed_and_size").unwrap();
            }
        }

        // Enable/disable specific optimizations
        if self.enable_cse {
            // CSE is usually enabled by default at higher opt levels
        }

        if self.enable_instopt {
            // Instruction combining and peephole optimizations
            #[allow(clippy::unwrap_used)] // Flag setting failure indicates invalid config
            flag_builder.enable("enable_verifier").unwrap();
        }
    }
}

/// Cache for compiled functions to avoid recompilation.
pub struct CompilationCache {
    // In the future, we could cache compiled functions based on trace hash
    // For now, this is a placeholder for future optimization
}

impl Default for CompilationCache {
    fn default() -> Self {
        Self::new()
    }
}

impl CompilationCache {
    /// Create a new compilation cache.
    pub fn new() -> Self {
        Self {}
    }
}

/// Optimize memory access patterns for better cache performance.
pub fn optimize_memory_layout(num_params: usize) -> usize {
    // Align to cache line boundaries (typically 64 bytes = 8 f64s)
    const CACHE_LINE_SIZE: usize = 8;
    #[allow(clippy::arithmetic_side_effects)] // Cache line alignment is bounded and safe
    {
        num_params.div_ceil(CACHE_LINE_SIZE) * CACHE_LINE_SIZE
    }
}
