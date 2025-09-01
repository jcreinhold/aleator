//! Robust Adaptive Metropolis (RAM) for multivariate MCMC sampling.
//!
//! ## Why RAM?
//!
//! RAM adaptively learns the optimal proposal covariance during sampling,
//! making it ideal for:
//! - Complex posterior geometries with correlations
//! - Problems where you don't know good proposal scaling a priori
//! - Multivariate distributions with full covariance structure
//!
//! ## Design Philosophy
//!
//! Unlike Random Scan MCMC (which updates one parameter at a time),
//! RAM updates ALL parameters simultaneously using multivariate
//! normal proposals with adaptive covariance.
//!
//! Key differences from aleator-mcmc:
//! - Multivariate proposals (all parameters at once)
//! - Full covariance matrix adaptation (O(n²) memory)
//! - Optimized for continuous parameters only
//! - Target acceptance rate: 23.4% (optimal for multivariate)
//!
//! ## Usage
//!
//! ```rust,ignore
//! use aleator_ram::{ram, RAMConfig};
//!
//! // Simple usage with defaults
//! let result = ram(model)?;
//!
//! // Advanced usage with configuration
//! let config = RAMConfig::new()
//!     .with_samples(10_000)
//!     .with_target_acceptance(0.234);
//! let result = ram_with_config(model, config)?;
//!
//! // Access results
//! let posterior_samples = result.parameter(0);
//! println!("Acceptance rate: {:.1}%", result.acceptance_rate() * 100.0);
//! ```

mod adaptation;
pub mod api;
mod distributions;
mod parameters;
mod sampling;

// =============================================================================
// Public API
// =============================================================================

// Primary entry point
pub use api::ram;

// Core types
pub use adaptation::ram::RobustAdaptiveMetropolis;
pub use api::{RAMConfig, RAMError, RAMResult};
// Export the concrete context type directly
pub use sampling::RAMContext;

/// Prelude with common imports.
///
/// ```ignore
/// use aleator_ram::prelude::*;
/// ```
pub mod prelude {
    pub use crate::{RAMConfig, RAMContext, RAMError, RAMResult, RobustAdaptiveMetropolis, ram};
    pub use aleator_math::{ParameterVector, ParameterVectorView};
    pub use aleator_model::{Context, ContextError};
}
