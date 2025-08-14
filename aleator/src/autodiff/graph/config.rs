//! Configuration system for the graph-based autodiff compiler.
//!
//! This module provides a unified configuration interface that combines
//! optimization settings, safety checks, and mathematical operation preferences.

use super::optimizations::OptimizationConfig;
use super::safe_math::SafetyConfig;

/// Comprehensive configuration for the graph-based autodiff compiler.
///
/// This configuration combines all aspects of compilation behavior including
/// optimization levels, safety checks, and mathematical precision preferences.
///
/// # Examples
///
/// ```rust
/// use aleator::autodiff::graph::{CompilerConfig, OptimizationConfig, SafetyConfig};
///
/// // Development configuration with full safety checks
/// let dev_config = CompilerConfig::development();
///
/// // Production configuration optimized for performance
/// let prod_config = CompilerConfig::production();
///
/// // Custom configuration
/// let custom_config = CompilerConfig::new()
///     .with_optimization_level(2)
///     .with_safety_checks(true)
///     .with_mathematical_precision(MathematicalPrecision::High);
/// ```
#[derive(Debug, Clone)]
pub struct CompilerConfig {
    /// Cranelift optimization settings
    pub optimization: OptimizationConfig,
    /// Mathematical safety configuration
    pub safety: SafetyConfig,
    /// Mathematical precision preferences
    pub math_precision: MathematicalPrecision,
    /// Memory allocation strategy
    pub memory_strategy: MemoryStrategy,
    /// Error handling behavior
    pub error_handling: ErrorHandling,
}

/// Mathematical precision level for function implementations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MathematicalPrecision {
    /// Fast approximations (polynomial/Taylor series)
    Fast,
    /// Balanced precision and performance
    Balanced,
    /// High precision using libm functions
    High,
}

/// Memory allocation and layout strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryStrategy {
    /// Minimize memory usage
    Compact,
    /// Balance memory and performance
    Balanced,
    /// Maximize cache performance
    CacheOptimized,
}

/// Error handling strategy for mathematical operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorHandling {
    /// Panic on any invalid operation
    Strict,
    /// Return NaN for invalid operations
    NanPropagation,
    /// Log warnings and continue with fallback values
    Graceful,
}

impl Default for CompilerConfig {
    fn default() -> Self {
        Self::balanced()
    }
}

impl CompilerConfig {
    /// Create a new configuration with default settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Development configuration: maximum safety, debugging enabled.
    ///
    /// Prioritizes correctness and debugging over performance.
    /// Includes all safety checks and strict error handling.
    pub fn development() -> Self {
        Self {
            optimization: OptimizationConfig {
                inline_constants: true,
                enable_cse: true,
                enable_instopt: false, // Disable for easier debugging
                opt_level: 0,          // No optimization for debugging
            },
            safety: SafetyConfig::default(),
            math_precision: MathematicalPrecision::High,
            memory_strategy: MemoryStrategy::Compact,
            error_handling: ErrorHandling::Strict,
        }
    }

    /// Production configuration: optimized for performance.
    ///
    /// Balances safety with performance for production use.
    /// Uses minimal safety checks and aggressive optimization.
    pub fn production() -> Self {
        Self {
            optimization: OptimizationConfig {
                inline_constants: true,
                enable_cse: true,
                enable_instopt: true,
                opt_level: 2, // Maximum optimization
            },
            safety: SafetyConfig::minimal_safety(),
            math_precision: MathematicalPrecision::Balanced,
            memory_strategy: MemoryStrategy::CacheOptimized,
            error_handling: ErrorHandling::NanPropagation,
        }
    }

    /// Balanced configuration: good default for most use cases.
    ///
    /// Provides reasonable performance with essential safety checks.
    pub fn balanced() -> Self {
        Self {
            optimization: OptimizationConfig::default(),
            safety: SafetyConfig::default(),
            math_precision: MathematicalPrecision::Balanced,
            memory_strategy: MemoryStrategy::Balanced,
            error_handling: ErrorHandling::NanPropagation,
        }
    }

    /// Maximum performance configuration: unsafe but fast.
    ///
    /// Disables most safety checks for maximum performance.
    /// Use only when you're confident in input validity.
    pub fn unsafe_fast() -> Self {
        Self {
            optimization: OptimizationConfig {
                inline_constants: true,
                enable_cse: true,
                enable_instopt: true,
                opt_level: 2,
            },
            safety: SafetyConfig::unsafe_fast(),
            math_precision: MathematicalPrecision::Fast,
            memory_strategy: MemoryStrategy::CacheOptimized,
            error_handling: ErrorHandling::Graceful,
        }
    }

    /// Set the optimization level (0-2).
    #[must_use]
    pub fn with_optimization_level(mut self, level: u8) -> Self {
        self.optimization.opt_level = level.min(2);
        self
    }

    /// Enable or disable safety checks.
    #[must_use]
    pub fn with_safety_checks(mut self, enabled: bool) -> Self {
        if enabled {
            self.safety = SafetyConfig::default();
        } else {
            self.safety = SafetyConfig::unsafe_fast();
        }
        self
    }

    /// Set mathematical precision level.
    #[must_use]
    pub fn with_mathematical_precision(mut self, precision: MathematicalPrecision) -> Self {
        self.math_precision = precision;
        self
    }

    /// Set memory allocation strategy.
    #[must_use]
    pub fn with_memory_strategy(mut self, strategy: MemoryStrategy) -> Self {
        self.memory_strategy = strategy;
        self
    }

    /// Set error handling behavior.
    #[must_use]
    pub fn with_error_handling(mut self, handling: ErrorHandling) -> Self {
        self.error_handling = handling;
        self
    }

    /// Enable common subexpression elimination.
    #[must_use]
    pub fn with_cse(mut self, enabled: bool) -> Self {
        self.optimization.enable_cse = enabled;
        self
    }

    /// Enable instruction-level optimizations.
    #[must_use]
    pub fn with_instruction_optimization(mut self, enabled: bool) -> Self {
        self.optimization.enable_instopt = enabled;
        self
    }

    /// Validate the configuration for consistency.
    ///
    /// Returns an error if the configuration contains conflicting settings.
    ///
    /// # Errors
    /// Returns `ConfigurationError` for inconsistent or invalid settings
    pub fn validate(&self) -> Result<(), ConfigurationError> {
        // Check for conflicting safety and performance settings
        if self.optimization.opt_level == 0 && !self.safety.use_safe_by_default {
            return Err(ConfigurationError::InconsistentSafetyOptimization);
        }

        // Validate mathematical precision vs safety
        if matches!(self.math_precision, MathematicalPrecision::Fast) && self.safety.check_domains {
            return Err(ConfigurationError::FastMathWithSafetyChecks);
        }

        Ok(())
    }

    /// Get a summary description of this configuration.
    pub fn description(&self) -> String {
        format!(
            "Optimization: Level {}, CSE: {}, InstOpt: {} | Safety: {} | Math: {:?} | Memory: {:?} | Errors: {:?}",
            self.optimization.opt_level,
            self.optimization.enable_cse,
            self.optimization.enable_instopt,
            if self.safety.use_safe_by_default {
                "Enabled"
            } else {
                "Disabled"
            },
            self.math_precision,
            self.memory_strategy,
            self.error_handling,
        )
    }
}

/// Configuration validation errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigurationError {
    /// Inconsistent safety and optimization settings
    InconsistentSafetyOptimization,
    /// Fast math enabled with safety checks (performance degradation)
    FastMathWithSafetyChecks,
    /// Invalid optimization level
    InvalidOptimizationLevel,
    /// Unsupported combination of settings
    UnsupportedCombination(String),
}

impl std::fmt::Display for ConfigurationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InconsistentSafetyOptimization => {
                write!(f, "Cannot disable safety with debug optimization level")
            }
            Self::FastMathWithSafetyChecks => {
                write!(
                    f,
                    "Fast math approximations with safety checks will degrade performance"
                )
            }
            Self::InvalidOptimizationLevel => {
                write!(f, "Optimization level must be 0, 1, or 2")
            }
            Self::UnsupportedCombination(desc) => {
                write!(f, "Unsupported configuration: {desc}")
            }
        }
    }
}

impl std::error::Error for ConfigurationError {}

/// Builder pattern for creating configurations.
///
/// Provides a fluent interface for constructing complex configurations.
#[derive(Debug, Default)]
pub struct ConfigBuilder {
    config: CompilerConfig,
}

impl ConfigBuilder {
    /// Start building a new configuration.
    pub fn new() -> Self {
        Self {
            config: CompilerConfig::balanced(),
        }
    }

    /// Start from a development preset.
    pub fn development() -> Self {
        Self {
            config: CompilerConfig::development(),
        }
    }

    /// Start from a production preset.
    pub fn production() -> Self {
        Self {
            config: CompilerConfig::production(),
        }
    }

    /// Set optimization level.
    #[must_use]
    pub fn optimization_level(mut self, level: u8) -> Self {
        self.config = self.config.with_optimization_level(level);
        self
    }

    /// Enable safety checks.
    #[must_use]
    pub fn safety_checks(mut self, enabled: bool) -> Self {
        self.config = self.config.with_safety_checks(enabled);
        self
    }

    /// Set mathematical precision.
    #[must_use]
    pub fn math_precision(mut self, precision: MathematicalPrecision) -> Self {
        self.config = self.config.with_mathematical_precision(precision);
        self
    }

    /// Set memory strategy.
    #[must_use]
    pub fn memory_strategy(mut self, strategy: MemoryStrategy) -> Self {
        self.config = self.config.with_memory_strategy(strategy);
        self
    }

    /// Set error handling.
    #[must_use]
    pub fn error_handling(mut self, handling: ErrorHandling) -> Self {
        self.config = self.config.with_error_handling(handling);
        self
    }

    /// Build the final configuration.
    ///
    /// Validates the configuration before returning it.
    ///
    /// # Errors
    /// Returns `ConfigurationError` if validation fails
    pub fn build(self) -> Result<CompilerConfig, ConfigurationError> {
        self.config.validate()?;
        Ok(self.config)
    }

    /// Build without validation (unsafe).
    pub fn build_unchecked(self) -> CompilerConfig {
        self.config
    }
}
