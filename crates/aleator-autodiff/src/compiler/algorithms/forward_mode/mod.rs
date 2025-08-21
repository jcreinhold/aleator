//! Forward-mode automatic differentiation slice.
//!
//! This slice implements forward-mode AD using dual numbers, which is optimal
//! for models with few inputs and many outputs. This provides significant
//! performance benefits for computing Jacobians and for models where the
//! number of outputs exceeds the number of parameters.
//!
//! ## Performance Characteristics
//! - Optimal for: few parameters (< 10), many outputs
//! - Complexity: `O(n_params` * `n_ops`) vs reverse-mode's `O(n_outputs` * `n_ops`)
//! - Memory: Constant memory per operation (no tape required)
//! - Parallelism: Can compute multiple directional derivatives simultaneously

use crate::api::GradientContext;
use crate::compiler::config::CompilerConfig;
use crate::compiler::jit::ir_compiler::{GraphCompiledGradient, IrCraneliftCompiler};
use crate::compiler::shared::ir::Graph;
use crate::infrastructure::errors::AutodiffError;
use crate::runtime::simd::SimdGradientAccumulator;

use super::{AlgorithmConfig, DiffResult, DifferentiationAlgorithm, ModelComplexity};

/// Configuration for forward-mode differentiation.
#[derive(Clone, Debug)]
pub struct ForwardModeConfig {
    /// Number of directional derivatives to compute simultaneously.
    /// Higher values enable more parallelism but use more memory.
    pub batch_size: usize,
    /// Enable SIMD vectorization for dual number operations.
    pub enable_simd: bool,
    /// Use native math functions for better performance.
    pub use_native_math: bool,
}

impl Default for ForwardModeConfig {
    fn default() -> Self {
        Self {
            batch_size: 4, // Process 4 derivatives at once
            enable_simd: true,
            use_native_math: true,
        }
    }
}

impl AlgorithmConfig for ForwardModeConfig {
    fn validate(&self) -> Result<(), String> {
        if self.batch_size == 0 {
            return Err("Batch size must be at least 1".to_string());
        }
        if self.batch_size > 32 {
            return Err("Batch size too large (max 32)".to_string());
        }
        Ok(())
    }
}

/// Forward-mode automatic differentiation algorithm.
pub struct ForwardModeAlgorithm {
    #[allow(dead_code)] // Will be used for batched mode
    config: ForwardModeConfig,
    compiler: IrCraneliftCompiler,
    #[allow(dead_code)] // Will be used for SIMD optimization
    simd_accumulator: Option<SimdGradientAccumulator>,
}

impl ForwardModeAlgorithm {
    /// Create a new forward-mode slice.
    pub fn new(config: ForwardModeConfig) -> Self {
        // Configure compiler for forward mode
        let compiler_config = if config.use_native_math {
            CompilerConfig::fast()
        } else {
            CompilerConfig::balanced()
        };

        let compiler = IrCraneliftCompiler::new(&compiler_config);

        let simd_accumulator = if config.enable_simd {
            Some(SimdGradientAccumulator::new())
        } else {
            None
        };

        Self {
            config,
            compiler,
            simd_accumulator,
        }
    }

    /// Trace the computation graph from the context.
    fn trace_graph(&self, ctx: &mut GradientContext) -> Result<Graph, AutodiffError> {
        // Build computation graph from context
        ctx.build_graph()
            .map_err(|e| AutodiffError::Compilation(format!("Failed to trace graph: {e}")))
    }
}

impl DifferentiationAlgorithm for ForwardModeAlgorithm {
    type Config = ForwardModeConfig;
    type Trace = Graph;
    type Compiled = GraphCompiledGradient;

    fn new(config: Self::Config) -> Self {
        Self::new(config)
    }

    fn trace(&mut self, ctx: &mut GradientContext) -> DiffResult<Self::Trace> {
        self.trace_graph(ctx)
    }

    fn compile(&mut self, trace: Self::Trace) -> DiffResult<Self::Compiled> {
        // Compile using forward-mode JIT compiler
        Ok(self.compiler.compile_forward(&trace))
    }

    fn execute(&self, compiled: &Self::Compiled, params: &[f64]) -> DiffResult<(f64, Vec<f64>)> {
        // Use the compiled function to compute gradients
        Ok(compiled.compute(params))
    }

    fn name(&self) -> &'static str {
        "forward_mode"
    }

    fn supports_model(&self, complexity: ModelComplexity) -> bool {
        // Forward mode is optimal when:
        // 1. Few parameters (< 10)
        // 2. Many outputs or complex output computation
        // 3. Computing full Jacobian matrices
        match complexity {
            ModelComplexity::Simple | ModelComplexity::Moderate => true,
            ModelComplexity::Complex | ModelComplexity::Symbolic => false, // Too many parameters or needs symbolic
        }
    }
}
