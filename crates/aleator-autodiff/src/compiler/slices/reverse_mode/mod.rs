//! Reverse-mode automatic differentiation slice.
//!
//! This is the primary differentiation strategy for NUTS sampling,
//! optimized for models with many parameters but single output (log probability).
//!
//! # Architecture
//!
//! The reverse-mode slice uses a three-stage pipeline:
//! 1. **Trace**: Build computation graph from model execution
//! 2. **Compile**: Generate optimized machine code via Cranelift
//! 3. **Execute**: Run compiled function with different parameters
//!
//! This approach is optimal for MCMC where the same model is evaluated
//! thousands of times with different parameter values.

mod compile;
mod execute;
mod optimize;
mod trace;

use crate::api::GradientContext;
use crate::compiler::shared::ir::Graph;
use crate::infrastructure::errors::AutodiffError;

use super::{DiffResult, DifferentiationSlice, ModelComplexity, SliceConfig};

/// Configuration for reverse-mode differentiation.
#[derive(Clone, Debug)]
pub struct ReverseModeConfig {
    /// Enable JIT compilation optimizations.
    pub enable_jit_optimization: bool,
    /// Use SIMD instructions for batch operations.
    pub use_simd: bool,
    /// Cache compiled functions.
    pub enable_caching: bool,
    /// Maximum cache size in MB.
    pub max_cache_size_mb: usize,
}

impl Default for ReverseModeConfig {
    fn default() -> Self {
        Self {
            enable_jit_optimization: true,
            use_simd: true,
            enable_caching: true,
            max_cache_size_mb: 100,
        }
    }
}

impl SliceConfig for ReverseModeConfig {
    fn validate(&self) -> Result<(), String> {
        if self.max_cache_size_mb == 0 && self.enable_caching {
            return Err("Cache size must be > 0 when caching is enabled".to_string());
        }
        Ok(())
    }
}

/// Reverse-mode automatic differentiation slice.
///
/// This is the workhorse of NUTS sampling, providing fast gradient
/// computation through JIT compilation and optimization.
pub struct ReverseModeSlice {
    config: ReverseModeConfig,
    // Components will be added as they're implemented
}

impl ReverseModeSlice {
    /// Create a new reverse-mode slice.
    pub fn new(config: ReverseModeConfig) -> Self {
        Self { config }
    }
}

impl DifferentiationSlice for ReverseModeSlice {
    type Config = ReverseModeConfig;
    type Trace = Graph;
    type Compiled = CompiledFunction;

    fn new(config: Self::Config) -> Self {
        Self::new(config)
    }

    fn trace(&mut self, _ctx: &mut GradientContext) -> DiffResult<Self::Trace> {
        // Implementation will use existing graph building logic
        todo!("Implement reverse-mode tracing")
    }

    fn compile(&mut self, _trace: Self::Trace) -> DiffResult<Self::Compiled> {
        // Implementation will use existing Cranelift compilation
        todo!("Implement reverse-mode compilation")
    }

    fn execute(&self, _compiled: &Self::Compiled, _params: &[f64]) -> DiffResult<(f64, Vec<f64>)> {
        // Implementation will execute compiled function
        todo!("Implement reverse-mode execution")
    }

    fn name(&self) -> &'static str {
        "reverse_mode"
    }

    fn supports_model(&self, complexity: ModelComplexity) -> bool {
        // Reverse mode is best for all complexity levels
        matches!(
            complexity,
            ModelComplexity::Simple | ModelComplexity::Moderate | ModelComplexity::Complex
        )
    }
}

/// Placeholder for compiled function representation.
pub struct CompiledFunction {
    // Will contain JIT compiled function pointer
}