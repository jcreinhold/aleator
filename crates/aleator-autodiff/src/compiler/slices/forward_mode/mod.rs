//! Forward-mode automatic differentiation slice.
//!
//! This slice implements forward-mode AD, which is optimal for models
//! with few inputs and many outputs. While less common in MCMC contexts,
//! it can be useful for certain model structures.

use crate::api::GradientContext;
use crate::infrastructure::errors::AutodiffError;

use super::{DiffResult, DifferentiationSlice, ModelComplexity, SliceConfig};

/// Configuration for forward-mode differentiation.
#[derive(Clone, Debug, Default)]
pub struct ForwardModeConfig {
    /// Number of directional derivatives to compute simultaneously.
    pub batch_size: usize,
}

impl SliceConfig for ForwardModeConfig {
    fn validate(&self) -> Result<(), String> {
        Ok(())
    }
}

/// Forward-mode automatic differentiation slice.
pub struct ForwardModeSlice {
    config: ForwardModeConfig,
}

impl ForwardModeSlice {
    /// Create a new forward-mode slice.
    pub fn new(config: ForwardModeConfig) -> Self {
        Self { config }
    }
}

impl DifferentiationSlice for ForwardModeSlice {
    type Config = ForwardModeConfig;
    type Trace = ();
    type Compiled = ();

    fn new(config: Self::Config) -> Self {
        Self::new(config)
    }

    fn trace(&mut self, _ctx: &mut GradientContext) -> DiffResult<Self::Trace> {
        // Forward mode implementation to be added
        Err(AutodiffError::Compilation("Forward mode not yet implemented".to_string()))
    }

    fn compile(&mut self, _trace: Self::Trace) -> DiffResult<Self::Compiled> {
        Err(AutodiffError::Compilation("Forward mode not yet implemented".to_string()))
    }

    fn execute(&self, _compiled: &Self::Compiled, _params: &[f64]) -> DiffResult<(f64, Vec<f64>)> {
        Err(AutodiffError::Runtime("Forward mode not yet implemented".to_string()))
    }

    fn name(&self) -> &'static str {
        "forward_mode"
    }

    fn supports_model(&self, _complexity: ModelComplexity) -> bool {
        false // Not yet implemented
    }
}