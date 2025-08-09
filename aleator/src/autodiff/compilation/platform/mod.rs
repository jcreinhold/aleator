//! Platform-specific compilation support.
//!
//! This module isolates platform concerns that affect JIT compilation:
//! - CPU feature detection (SIMD capabilities)
//! - Calling convention configuration
//! - Target ISA creation and optimization flags
//! - Math library function integration
//!
//! Design rationale: Platform concerns change independently from compilation
//! logic and often require different optimization strategies. Separating them
//! here allows easier testing, platform-specific optimizations, and cleaner
//! abstraction of hardware capabilities.

use cranelift_codegen::isa::{CallConv, TargetIsa};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_jit::JITModule;
use std::sync::Arc;

pub use libcalls::LibcallRegistry;
pub use simd::SIMDFeatures;

mod libcalls;
mod simd;

use crate::autodiff::engine::EngineConfig;
use crate::autodiff::error::AutodiffError;

/// Platform-specific configuration for JIT compilation.
///
/// This encapsulates all platform-dependent aspects of compilation,
/// allowing the main compiler to remain platform-agnostic.
#[derive(Debug, Clone)]
pub struct PlatformConfig {
    /// Detected SIMD capabilities of the target CPU
    pub simd_features: SIMDFeatures,

    /// Target ISA with appropriate optimization flags
    pub isa: Arc<dyn TargetIsa>,

    /// Calling convention for generated functions
    pub calling_convention: CallConv,

    /// Math library function registry
    pub libcalls: LibcallRegistry,
}

impl PlatformConfig {
    /// Detect and configure platform-specific settings.
    ///
    /// This performs runtime detection of CPU capabilities and configures
    /// Cranelift for optimal code generation on the current platform.
    ///
    /// # Errors
    ///
    /// Returns error if the platform is unsupported or ISA creation fails.
    /// These indicate fundamental incompatibilities that cannot be recovered from.
    ///
    /// # Panics
    ///
    /// Panics if Cranelift configuration is invalid. This indicates a programming
    /// error in our ISA setup that should be caught during development.
    pub fn detect(config: &EngineConfig) -> Result<Self, AutodiffError> {
        let simd_features = SIMDFeatures::detect();

        if config.enable_simd {
            simd_features.log_capabilities();
        }

        let isa = Self::create_target_isa(config)?;
        let calling_convention = Self::select_calling_convention();
        let libcalls = LibcallRegistry::new();

        Ok(Self {
            simd_features,
            isa,
            calling_convention,
            libcalls,
        })
    }

    /// Create and configure the target ISA.
    ///
    /// Design choice: We use Cranelift's native builder which automatically
    /// detects and enables available CPU features. This gives us optimal
    /// code generation without manual feature enumeration.
    fn create_target_isa(config: &EngineConfig) -> Result<Arc<dyn TargetIsa>, AutodiffError> {
        let mut flag_builder = settings::builder();

        // Configure optimization level
        // We map our simple 0-2 scale to Cranelift's optimization levels
        let opt_level = match config.optimization_level {
            0 => "none",           // No optimization - fastest compilation
            1 => "speed",          // Basic optimizations - balanced
            2 => "speed_and_size", // Aggressive optimizations - smallest/fastest code
            _ => "speed",          // Default fallback for invalid levels
        };

        flag_builder
            .set("opt_level", opt_level)
            .map_err(|e| AutodiffError::Compilation(format!("Invalid optimization level: {e}")))?;

        // Create ISA builder with automatic feature detection
        // This automatically enables SIMD and other CPU features available on the host
        let isa_builder = cranelift_native::builder()
            .map_err(|e| AutodiffError::Compilation(format!("Unsupported platform: {e}")))?;

        let flags = settings::Flags::new(flag_builder);
        let isa = isa_builder
            .finish(flags)
            .map_err(|e| AutodiffError::Compilation(format!("ISA creation failed: {e}")))?;

        Ok(isa)
    }

    /// Select the appropriate calling convention for the platform.
    ///
    /// Design choice: We use SystemV on all platforms for consistency.
    /// This matches the C ABI and works reliably across Unix-like systems.
    /// On Windows, SystemV is still available and works for our use case.
    fn select_calling_convention() -> CallConv {
        // Use SystemV calling convention for consistency across platforms
        // This provides predictable parameter passing and is well-optimized
        // in Cranelift for mathematical workloads
        CallConv::SystemV
    }

    /// Register math library functions with a JIT module.
    ///
    /// This must be called during module setup to ensure libcalls are
    /// available during compilation. The libcall registry handles platform-specific
    /// function name resolution and declaration.
    pub fn register_libcalls(&self, module: &mut JITModule) -> Result<(), AutodiffError> {
        self.libcalls.register_with_module(module)
    }

    /// Get the pointer type for the target architecture.
    ///
    /// This is a convenience method to avoid exposing ISA details to
    /// higher-level compilation code.
    pub fn pointer_type(&self) -> cranelift_codegen::ir::Type {
        self.isa.pointer_type()
    }

    /// Check if the platform supports specific SIMD features.
    ///
    /// This allows instruction compilers to conditionally generate
    /// vectorized code when beneficial.
    pub fn supports_vectorization(&self) -> bool {
        self.simd_features.has_basic_simd()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autodiff::engine::EngineConfig;

    #[test]
    fn test_platform_config_creation() {
        let config = EngineConfig::default();
        let platform_config = PlatformConfig::detect(&config).unwrap();

        // Basic sanity checks
        assert!(platform_config.isa.pointer_type().bytes() >= 4);
        assert_eq!(platform_config.calling_convention, CallConv::SystemV);
    }

    #[test]
    fn test_optimization_levels() {
        for opt_level in [0, 1, 2] {
            let mut config = EngineConfig::default();
            config.optimization_level = opt_level;

            let platform_config = PlatformConfig::detect(&config).unwrap();
            // Should succeed for all valid optimization levels
            assert!(platform_config.isa.pointer_type().bytes() >= 4);
        }
    }

    #[test]
    fn test_simd_detection() {
        let config = EngineConfig::default();
        let platform_config = PlatformConfig::detect(&config).unwrap();

        // SIMD features should be detected (may be false on some platforms)
        let _has_simd = platform_config.supports_vectorization();
        // Just verify the detection runs without panicking
    }
}
