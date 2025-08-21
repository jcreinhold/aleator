//! Symbolic differentiation algorithm.
//!
//! This algorithm implements symbolic differentiation for models where
//! analytical derivatives can be computed. This is useful for simple
//! models and for verifying numerical differentiation.

use crate::api::GradientContext;
use crate::infrastructure::errors::AutodiffError;

use super::{AlgorithmConfig, DiffResult, DifferentiationAlgorithm, ModelComplexity};

/// Configuration for symbolic differentiation.
#[derive(Clone, Debug, Default)]
pub struct SymbolicConfig {
    /// Enable expression simplification.
    pub simplify: bool,
    /// Maximum expression depth before falling back.
    pub max_depth: usize,
}

impl AlgorithmConfig for SymbolicConfig {
    fn validate(&self) -> Result<(), String> {
        Ok(())
    }
}

/// Symbolic differentiation algorithm.
pub struct SymbolicAlgorithm {
    #[allow(dead_code)] // Will be used when implementing symbolic differentiation
    config: SymbolicConfig,
}

impl SymbolicAlgorithm {
    /// Create a new symbolic differentiation algorithm.
    pub fn new(config: SymbolicConfig) -> Self {
        Self { config }
    }
}

impl DifferentiationAlgorithm for SymbolicAlgorithm {
    type Config = SymbolicConfig;
    type Trace = ();
    type Compiled = ();

    fn new(config: Self::Config) -> Self {
        Self::new(config)
    }

    fn trace(&mut self, _ctx: &mut GradientContext) -> DiffResult<Self::Trace> {
        // Symbolic differentiation to be implemented
        Err(AutodiffError::Compilation(
            "Symbolic mode not yet implemented".to_string(),
        ))
    }

    fn compile(&mut self, _trace: Self::Trace) -> DiffResult<Self::Compiled> {
        Err(AutodiffError::Compilation(
            "Symbolic mode not yet implemented".to_string(),
        ))
    }

    fn execute(&self, _compiled: &Self::Compiled, _params: &[f64]) -> DiffResult<(f64, Vec<f64>)> {
        Err(AutodiffError::Runtime("Symbolic mode not yet implemented".to_string()))
    }

    fn name(&self) -> &'static str {
        "symbolic"
    }

    fn supports_model(&self, complexity: ModelComplexity) -> bool {
        matches!(complexity, ModelComplexity::Symbolic)
    }
}
