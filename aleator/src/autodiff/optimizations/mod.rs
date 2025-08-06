//! Optimization passes for the IR.

use crate::autodiff::compilation::ir::IR;
use crate::autodiff::error::AutodiffError;

pub mod cse;
pub mod fusion;
pub mod vectorize;

// Re-export main types
pub use cse::CommonSubexpressionElimination;
pub use fusion::OperationFusion;
pub use vectorize::Vectorizer;

/// An optimization pass that transforms IR.
pub trait OptimizationPass {
    /// Apply the optimization to the IR.
    ///
    /// # Errors
    ///
    /// Returns error if optimization fails.
    fn optimize(&mut self, ir: &mut IR) -> Result<(), AutodiffError>;

    /// Get the name of this optimization pass.
    fn name(&self) -> &'static str;
}

/// A collection of optimization passes to apply.
pub struct OptimizationPipeline {
    passes: Vec<Box<dyn OptimizationPass>>,
}

impl OptimizationPipeline {
    /// Create a new optimization pipeline.
    pub fn new() -> Self {
        Self { passes: Vec::new() }
    }

    /// Add an optimization pass to the pipeline.
    #[must_use]
    pub fn add_pass(mut self, pass: Box<dyn OptimizationPass>) -> Self {
        self.passes.push(pass);
        self
    }

    /// Create a default optimization pipeline for the given level.
    pub fn for_level(level: u8) -> Self {
        let mut pipeline = Self::new();

        if level >= 1 {
            // Level 1: Basic optimizations
            pipeline = pipeline.add_pass(Box::new(CommonSubexpressionElimination::new()));
        }

        if level >= 2 {
            // Level 2: More aggressive optimizations
            pipeline = pipeline.add_pass(Box::new(OperationFusion::new()));
        }

        if level >= 3 {
            // Level 3: Vectorization
            pipeline = pipeline.add_pass(Box::new(Vectorizer::new()));
        }

        pipeline
    }

    /// Apply all optimization passes to the IR.
    ///
    /// # Errors
    ///
    /// Returns error if any optimization pass fails.
    pub fn optimize(&mut self, ir: &mut IR) -> Result<(), AutodiffError> {
        for pass in &mut self.passes {
            tracing::debug!("Applying optimization pass: {}", pass.name());
            pass.optimize(ir)?;
        }
        Ok(())
    }
}

impl Default for OptimizationPipeline {
    fn default() -> Self {
        Self::new()
    }
}
