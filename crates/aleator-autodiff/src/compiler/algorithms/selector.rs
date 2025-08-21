//! Automatic slice selection for optimal differentiation strategy.
//!
//! This module implements intelligent selection of differentiation slices
//! based on model characteristics and runtime requirements.

use tracing::{debug, instrument};

use crate::api::GradientContext;
use crate::compiler::shared::ir::Graph;
use crate::infrastructure::errors::AutodiffError;

use super::{
    ModelComplexity,
    dynamic::{AlgorithmAdapter, AlgorithmSlice},
    reverse_mode::{ReverseModeAlgorithm, ReverseModeConfig},
    tape_based::{TapeBasedAlgorithm, TapeConfig},
};

/// Automatic algorithm selector that chooses optimal differentiation strategy.
///
/// # Design Rationale
///
/// We use automatic selection to hide complexity from users while providing
/// optimal performance. The selector analyzes model characteristics and
/// chooses the best slice based on:
/// - Model size and complexity
/// - Available system resources
/// - Compilation vs execution time trade-offs
pub struct SliceSelector {
    /// Configuration for strategy selection.
    config: SelectorConfig,
}

/// Configuration for algorithm selection.
#[derive(Debug, Clone)]
pub struct SelectorConfig {
    /// Enable JIT compilation for large models.
    pub enable_jit: bool,
    /// Threshold for considering a model "complex".
    pub complexity_threshold: usize,
    /// Prefer compilation speed over execution speed.
    pub prefer_compile_speed: bool,
    /// Maximum compilation time in milliseconds.
    pub max_compile_time_ms: u64,
}

impl Default for SelectorConfig {
    fn default() -> Self {
        Self {
            enable_jit: true,
            complexity_threshold: 100,
            prefer_compile_speed: false,
            max_compile_time_ms: 5000,
        }
    }
}

impl SelectorConfig {
    /// Create configuration optimized for NUTS sampling.
    pub fn for_nuts() -> Self {
        Self {
            enable_jit: true,
            complexity_threshold: 50,
            prefer_compile_speed: false,
            max_compile_time_ms: 10000, // Allow more time for better optimization
        }
    }

    /// Create configuration for quick experimentation.
    pub fn for_experimentation() -> Self {
        Self {
            enable_jit: false,
            complexity_threshold: 200,
            prefer_compile_speed: true,
            max_compile_time_ms: 100,
        }
    }

    /// Create configuration that always uses reverse mode.
    pub fn reverse_only() -> Self {
        Self {
            enable_jit: true,
            complexity_threshold: 0, // Always complex
            prefer_compile_speed: false,
            max_compile_time_ms: 60000,
        }
    }

    /// Create configuration that always uses tape-based.
    pub fn tape_only() -> Self {
        Self {
            enable_jit: false,
            complexity_threshold: usize::MAX, // Never complex
            prefer_compile_speed: true,
            max_compile_time_ms: 0,
        }
    }
}

impl SliceSelector {
    /// Create a new slice selector with default configuration.
    pub fn new() -> Self {
        Self::with_config(SelectorConfig::default())
    }

    /// Create a new slice selector with specified configuration.
    pub fn with_config(config: SelectorConfig) -> Self {
        Self { config }
    }

    /// Automatically select and configure the best slice for a model.
    ///
    /// # Why This Algorithm
    ///
    /// We analyze the model structure to determine optimal strategy:
    /// - Small models (< 10 params): Tape-based for fast compilation
    /// - Medium models (10-100 params): Reverse-mode with moderate optimization
    /// - Large models (> 100 params): Reverse-mode with aggressive optimization
    /// - Very large (> 1000 params): Consider memory constraints
    ///
    /// # Errors
    ///
    /// Returns an error if model analysis fails.
    #[instrument(skip(self, ctx), level = "debug")]
    pub fn select_for_model(&mut self, ctx: &mut GradientContext) -> Result<Box<dyn AlgorithmSlice>, AutodiffError> {
        // Analyze model to determine complexity
        let complexity = self.analyze_model(ctx)?;

        debug!("Model complexity: {:?}", complexity);

        // Choose slice based on complexity and configuration
        match complexity {
            ModelComplexity::Simple if self.config.prefer_compile_speed => {
                debug!("Selecting tape-based slice for simple model");
                self.get_tape_based_slice()
            }
            ModelComplexity::Simple | ModelComplexity::Moderate if self.config.enable_jit => {
                debug!("Selecting reverse-mode slice with JIT compilation");
                self.get_reverse_mode_slice()
            }
            ModelComplexity::Complex if self.config.enable_jit => {
                debug!("Selecting reverse-mode slice with aggressive optimization");
                self.get_reverse_mode_slice()
            }
            _ => {
                debug!("Falling back to tape-based slice");
                self.get_tape_based_slice()
            }
        }
    }

    /// Select a specific slice by name.
    ///
    /// # Errors
    ///
    /// Returns an error if the slice name is unknown.
    pub fn select_by_name(&mut self, name: &str) -> Result<Box<dyn AlgorithmSlice>, AutodiffError> {
        match name {
            "reverse_mode" | "reverse" => self.get_reverse_mode_slice(),
            "tape_based" | "tape" => self.get_tape_based_slice(),
            "auto" => {
                // Without a model, default to reverse mode
                self.get_reverse_mode_slice()
            }
            _ => Err(AutodiffError::Trace(format!("Unknown slice: {name}"))),
        }
    }

    /// Analyze model to determine complexity.
    fn analyze_model(&self, ctx: &GradientContext) -> Result<ModelComplexity, AutodiffError> {
        // Get model statistics from context
        let num_params = ctx.num_parameters();
        let num_operations = ctx.num_operations();

        // Determine complexity based on size and structure
        let complexity = if num_params < 10 && num_operations < 50 {
            ModelComplexity::Simple
        } else if num_params < self.config.complexity_threshold {
            ModelComplexity::Moderate
        } else {
            ModelComplexity::Complex
        };

        Ok(complexity)
    }

    /// Get or create reverse-mode slice.
    fn get_reverse_mode_slice(&self) -> Result<Box<dyn AlgorithmSlice>, AutodiffError> {
        let config = if self.config.prefer_compile_speed {
            ReverseModeConfig {
                enable_jit_optimization: false,
                use_simd: false,
                enable_caching: true,
                max_cache_size_mb: 50,
            }
        } else {
            ReverseModeConfig {
                enable_jit_optimization: true,
                use_simd: true,
                enable_caching: true,
                max_cache_size_mb: 100,
            }
        };

        // Create a new slice each time (they manage their own caching)
        let slice = ReverseModeAlgorithm::new(config);
        Ok(Box::new(AlgorithmAdapter::new(slice)))
    }

    /// Get or create tape-based slice.
    fn get_tape_based_slice(&self) -> Result<Box<dyn AlgorithmSlice>, AutodiffError> {
        let config = TapeConfig {
            initial_capacity: 1000,
            check_gradients: false,
            fd_epsilon: 1e-8,
        };

        // Create a new slice each time
        let slice = TapeBasedAlgorithm::new(config);
        Ok(Box::new(AlgorithmAdapter::new(slice)))
    }

    /// Select best slice for a compiled graph.
    ///
    /// This is useful when you already have a graph and want to compile it.
    ///
    /// # Errors
    ///
    /// Returns an error if slice selection fails.
    pub fn select_for_graph(&mut self, graph: &Graph) -> Result<Box<dyn AlgorithmSlice>, AutodiffError> {
        let num_params = graph.num_parameters;
        let num_nodes = graph.nodes.len();

        // Similar logic to analyze_model but using graph directly
        let complexity = if num_params < 10 && num_nodes < 50 {
            ModelComplexity::Simple
        } else if num_params < self.config.complexity_threshold {
            ModelComplexity::Moderate
        } else {
            ModelComplexity::Complex
        };

        debug!(
            "Graph complexity: {:?} (params: {}, nodes: {})",
            complexity, num_params, num_nodes
        );

        match complexity {
            ModelComplexity::Simple if self.config.prefer_compile_speed => self.get_tape_based_slice(),
            _ if self.config.enable_jit => self.get_reverse_mode_slice(),
            _ => self.get_tape_based_slice(),
        }
    }
}

impl Default for SliceSelector {
    fn default() -> Self {
        Self::new()
    }
}

/// Builder for `SliceSelector` with fluent API.
pub struct SliceSelectorBuilder {
    config: SelectorConfig,
}

impl SliceSelectorBuilder {
    /// Create a new builder with default configuration.
    pub fn new() -> Self {
        Self {
            config: SelectorConfig::default(),
        }
    }

    /// Enable or disable JIT compilation.
    pub fn enable_jit(mut self, enable: bool) -> Self {
        self.config.enable_jit = enable;
        self
    }

    /// Set the complexity threshold.
    pub fn complexity_threshold(mut self, threshold: usize) -> Self {
        self.config.complexity_threshold = threshold;
        self
    }

    /// Prefer compilation speed over execution speed.
    pub fn prefer_compile_speed(mut self, prefer: bool) -> Self {
        self.config.prefer_compile_speed = prefer;
        self
    }

    /// Set maximum compilation time.
    pub fn max_compile_time_ms(mut self, ms: u64) -> Self {
        self.config.max_compile_time_ms = ms;
        self
    }

    /// Build the `SliceSelector`.
    pub fn build(self) -> SliceSelector {
        SliceSelector::with_config(self.config)
    }
}

impl Default for SliceSelectorBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_selector_config() {
        let nuts_config = SelectorConfig::for_nuts();
        assert!(nuts_config.enable_jit);
        assert!(!nuts_config.prefer_compile_speed);

        let exp_config = SelectorConfig::for_experimentation();
        assert!(!exp_config.enable_jit);
        assert!(exp_config.prefer_compile_speed);
    }

    #[test]
    fn test_selector_builder() {
        let selector = SliceSelectorBuilder::new()
            .enable_jit(false)
            .complexity_threshold(200)
            .prefer_compile_speed(true)
            .max_compile_time_ms(1000)
            .build();

        assert!(!selector.config.enable_jit);
        assert_eq!(selector.config.complexity_threshold, 200);
        assert!(selector.config.prefer_compile_speed);
        assert_eq!(selector.config.max_compile_time_ms, 1000);
    }

    #[test]
    fn test_select_by_name() {
        let mut selector = SliceSelector::new();

        // Should not panic
        let _ = selector.select_by_name("reverse_mode").unwrap();
        let _ = selector.select_by_name("tape_based").unwrap();
        let _ = selector.select_by_name("auto").unwrap();

        // Should return error for unknown
        assert!(selector.select_by_name("unknown").is_err());
    }
}
