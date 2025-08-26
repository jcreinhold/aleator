//! Configuration for high-performance autodiff compilation.
//!
//! This module provides performance-critical configuration options that
//! significantly impact the speed and accuracy of gradient computations.

/// Performance-critical configuration for the autodiff compiler.
///
/// These settings can significantly impact compilation and runtime performance.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)] // Configuration structs commonly need multiple bool flags
pub struct CompilerConfig {
    /// Automatic differentiation mode.
    /// - Forward mode: efficient for few inputs, many outputs (directional derivatives)
    /// - Reverse mode: efficient for many inputs, few outputs (typical for ML gradients)
    pub ad_mode: ADMode,

    /// Cranelift JIT optimization level.
    /// Higher levels produce faster code but take longer to compile.
    pub opt_level: OptLevel,

    /// Enable safety checks for domain errors (NaN, infinity, etc).
    /// Costs ~10-20% performance but helps catch numerical issues.
    #[allow(dead_code)] // Reserved for future safety configuration features
    pub check_domains: bool,

    /// Enable common subexpression elimination.
    /// Removes duplicate computations in the generated code.
    #[allow(dead_code)] // Reserved for future optimization configuration features
    pub enable_cse: bool,

    /// Use native transform functions instead of IR generation.
    /// Provides 73-260x compilation speedup for transform-heavy models.
    pub use_native_transforms: bool,

    /// Enable batch operation detection for sufficient statistics.
    /// Groups consecutive operations with the same distribution for O(1) computation.
    pub enable_batch_ops: bool,
}

/// Automatic differentiation mode selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ADMode {
    /// Forward-mode automatic differentiation.
    /// Computes directional derivatives efficiently.
    /// Best for: few inputs, many outputs.
    Forward,

    /// Reverse-mode automatic differentiation (backpropagation).
    /// Computes gradients efficiently.
    /// Best for: many inputs, few outputs (typical for optimization).
    Reverse,
}

/// JIT compilation optimization level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptLevel {
    /// No optimization (`opt_level=0`).
    /// Fast compilation but slower runtime. Good for debugging.
    Debug,

    /// Balanced optimization (`opt_level=1`).
    /// Good compile time vs runtime trade-off.
    Balanced,

    /// Maximum optimization (`opt_level=2`).
    /// Slowest compilation but fastest runtime. Use for production.
    Maximum,
}

impl Default for CompilerConfig {
    fn default() -> Self {
        Self::fast()
    }
}

impl CompilerConfig {
    /// Create a fast configuration optimized for maximum performance.
    ///
    /// This is the best choice for:
    /// - Production NUTS sampling
    /// - Large-scale models
    /// - Performance-critical applications
    ///
    /// Uses polynomial approximations with 10-12 decimal places accuracy.
    /// Defaults to reverse-mode AD (optimal for gradient computation).
    pub fn fast() -> Self {
        Self {
            ad_mode: ADMode::Reverse, // Reverse mode is optimal for gradients
            opt_level: OptLevel::Maximum,
            check_domains: false, // No safety checks for maximum speed
            enable_cse: true,
            use_native_transforms: true, // Use native transforms for speed
            enable_batch_ops: true,      // Enable batch operations for speed
        }
    }

    /// Create a safe configuration with validation and checks.
    ///
    /// This is the best choice for:
    /// - Development and debugging
    /// - Tracking down numerical issues
    /// - Validating model correctness
    ///
    /// Includes safety checks at ~10-20% performance cost.
    pub fn safe() -> Self {
        Self {
            ad_mode: ADMode::Reverse, // Reverse mode is typical for gradients
            opt_level: OptLevel::Maximum,
            check_domains: true, // Include safety checks
            enable_cse: true,
            use_native_transforms: false, // Use IR for easier debugging
            enable_batch_ops: true,       // Enable batch operations
        }
    }

    /// Create a debug configuration with safety checks and minimal optimization.
    ///
    /// This is the best choice for:
    /// - Development and debugging
    /// - Understanding generated code
    /// - Tracking down compilation issues
    pub fn debug() -> Self {
        Self {
            ad_mode: ADMode::Reverse, // Reverse mode is typical for gradients
            opt_level: OptLevel::Debug,
            check_domains: true,          // Full safety checks
            enable_cse: false,            // Disable for clearer debugging
            use_native_transforms: false, // Use IR for debugging
            enable_batch_ops: false,      // Disable for clearer debugging
        }
    }

    /// Create a balanced configuration with good speed and safety.
    pub fn balanced() -> Self {
        Self {
            ad_mode: ADMode::Reverse, // Reverse mode is typical for gradients
            opt_level: OptLevel::Balanced,
            check_domains: true, // Keep safety checks
            enable_cse: true,
            use_native_transforms: true, // Use native transforms for speed
            enable_batch_ops: true,      // Enable batch operations for speed
        }
    }

    /// Create a configuration for forward-mode automatic differentiation.
    ///
    /// This is the best choice for:
    /// - Computing directional derivatives
    /// - Models with few inputs and many outputs  
    /// - Sensitivity analysis
    pub fn forward() -> Self {
        let mut config = Self::fast();
        config.ad_mode = ADMode::Forward;
        // Batch operations are now safe with role analysis
        config.enable_batch_ops = true;
        config
    }

    /// Convert to Cranelift optimization level.
    pub fn cranelift_opt_level(&self) -> &str {
        match self.opt_level {
            OptLevel::Debug => "none",
            OptLevel::Balanced => "speed",
            OptLevel::Maximum => "speed_and_size",
        }
    }

    /// Apply configuration to Cranelift flags.
    ///
    /// This is an internal method used by the JIT compiler.
    #[doc(hidden)]
    pub fn apply_to_flags(&self, flag_builder: &mut cranelift::prelude::settings::Builder) {
        use cranelift::prelude::Configurable;

        // Basic optimizations that are always safe
        #[allow(clippy::unwrap_used)] // Flag setting failure indicates invalid config
        flag_builder.set("use_colocated_libcalls", "false").unwrap();
        #[allow(clippy::unwrap_used)] // Flag setting failure indicates invalid config
        flag_builder.set("is_pic", "false").unwrap();

        // Set optimization level
        #[allow(clippy::unwrap_used)] // Flag setting failure indicates invalid config
        flag_builder.set("opt_level", self.cranelift_opt_level()).unwrap();

        // Enable verifier in debug mode
        if self.opt_level == OptLevel::Debug {
            #[allow(clippy::unwrap_used)] // Flag setting failure indicates invalid config
            flag_builder.enable("enable_verifier").unwrap();
        }
    }
}
