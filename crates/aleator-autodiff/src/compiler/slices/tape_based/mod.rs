//! Tape-based automatic differentiation slice.
//!
//! This slice implements a simple tape-based reverse-mode autodiff strategy.
//! It's slower than JIT compilation but serves as:
//! - A reliable fallback when JIT fails
//! - A reference implementation for testing
//! - A debugging tool for gradient verification
//!
//! # How It Works
//!
//! 1. **Recording**: Operations are recorded to a tape during forward pass
//! 2. **Replay**: The tape is replayed backwards to compute gradients
//! 3. **No Compilation**: Direct interpretation, no machine code generation

mod replay;
mod tape;

use std::collections::HashMap;

use crate::api::GradientContext;
use crate::infrastructure::errors::AutodiffError;

use super::{DiffResult, DifferentiationSlice, ModelComplexity, SliceConfig};

pub use replay::TapeReplayer;
pub use tape::{Operation, Tape, TapeBuilder};

/// Configuration for tape-based differentiation.
#[derive(Clone, Debug, Default)]
pub struct TapeConfig {
    /// Initial tape capacity (number of operations).
    pub initial_capacity: usize,
    /// Enable gradient checking with finite differences.
    pub check_gradients: bool,
    /// Epsilon for finite difference checking.
    pub fd_epsilon: f64,
}

impl SliceConfig for TapeConfig {
    fn validate(&self) -> Result<(), String> {
        if self.fd_epsilon <= 0.0 {
            return Err("Finite difference epsilon must be positive".to_string());
        }
        Ok(())
    }
}

impl TapeConfig {
    /// Create a new tape configuration with defaults.
    pub fn new() -> Self {
        Self {
            initial_capacity: 1000,
            check_gradients: false,
            fd_epsilon: 1e-8,
        }
    }

    /// Enable gradient checking for debugging.
    pub fn with_gradient_checking(mut self, epsilon: f64) -> Self {
        self.check_gradients = true;
        self.fd_epsilon = epsilon;
        self
    }
}

/// Tape-based differentiation slice.
///
/// This provides a simple, reliable autodiff implementation without
/// any JIT compilation or complex optimization.
pub struct TapeBasedSlice {
    config: TapeConfig,
    tape_builder: TapeBuilder,
    replayer: TapeReplayer,
}

impl TapeBasedSlice {
    /// Create a new tape-based differentiation slice.
    pub fn new(config: TapeConfig) -> Self {
        Self {
            tape_builder: TapeBuilder::with_capacity(config.initial_capacity),
            replayer: TapeReplayer::new(),
            config,
        }
    }

    /// Check if gradient checking is enabled.
    pub fn is_checking_enabled(&self) -> bool {
        self.config.check_gradients
    }
}

impl DifferentiationSlice for TapeBasedSlice {
    type Config = TapeConfig;
    type Trace = Tape;
    type Compiled = Tape; // No compilation needed

    fn new(config: Self::Config) -> Self {
        Self::new(config)
    }

    fn trace(&mut self, ctx: &mut GradientContext) -> DiffResult<Self::Trace> {
        // Build tape from the gradient context
        // This will be implemented to record all operations
        self.tape_builder.build_from_context(ctx)
    }

    fn compile(&mut self, trace: Self::Trace) -> DiffResult<Self::Compiled> {
        // No compilation needed for tape-based approach
        Ok(trace)
    }

    fn execute(&self, compiled: &Self::Compiled, params: &[f64]) -> DiffResult<(f64, Vec<f64>)> {
        // Replay the tape to compute gradients
        self.replayer.compute_gradients(compiled, params)
    }

    fn name(&self) -> &'static str {
        "tape_based"
    }

    fn supports_model(&self, _complexity: ModelComplexity) -> bool {
        // Tape-based approach supports all model types
        true
    }
}

/// Metadata for tape-based slice selection.
pub struct TapeBasedMetadata;

impl super::SliceMetadata for TapeBasedMetadata {
    fn name(&self) -> &'static str {
        "tape_based"
    }

    fn supports(&self, _complexity: ModelComplexity) -> bool {
        true
    }

    fn performance_score(&self, complexity: ModelComplexity) -> u32 {
        // Lower scores since it's slower than JIT
        match complexity {
            ModelComplexity::Simple => 10,
            ModelComplexity::Moderate => 8,
            ModelComplexity::Complex => 5,
            ModelComplexity::Symbolic => 3,
        }
    }

    fn is_available(&self) -> bool {
        true // Always available as fallback
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tape_config_validation() {
        let valid_config = TapeConfig::new();
        assert!(valid_config.validate().is_ok());

        let invalid_config = TapeConfig {
            initial_capacity: 100,
            check_gradients: true,
            fd_epsilon: -1.0, // Invalid
        };
        assert!(invalid_config.validate().is_err());
    }

    #[test]
    fn test_tape_slice_creation() {
        let config = TapeConfig::new();
        let slice = TapeBasedSlice::new(config);
        assert_eq!(slice.name(), "tape_based");
        assert!(slice.supports_model(ModelComplexity::Complex));
    }
}