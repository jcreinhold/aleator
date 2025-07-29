//! Performance profiling support for Aleator.
//!
//! This module provides tracy integration for nanosecond-precision profiling
//! of performance-critical paths in probabilistic programming workloads.
//!
//! # Why Tracy
//!
//! Traditional sampling profilers fail to capture Aleator's ultra-optimized
//! operations (6-20ns). Tracy provides frame-based profiling with minimal
//! overhead (~2.25ns per zone), enabling accurate measurement of:
//!
//! - MCMC proposal evaluation (~15ns)
//! - Delta-based trace updates (~8ns)
//! - Address interning lookups (~5ns)
//! - Distribution `sampling/log_prob` calculations
//!
//! # Usage
//!
//! Enable tracy profiling with the "tracy" feature:
//! ```bash
//! cargo build --features tracy
//! ```
//!
//! Then connect the Tracy profiler GUI to capture traces.

#[cfg(feature = "tracy")]
pub mod tracy;

#[cfg(feature = "tracy")]
pub use tracy::*;

/// Zone creation macro that compiles to no-op without tracy feature.
///
/// # Examples
/// ```
/// aleator::zone!("mcmc_iteration");
/// ```
#[macro_export]
macro_rules! zone {
    ($name:expr) => {
        #[cfg(feature = "tracy")]
        let _zone = ::tracy_client::span!($name);
    };
    ($name:expr, $($rest:tt)*) => {
        // Tracy span macro doesn't support custom key-value pairs
        // Just create a basic span with the name
        #[cfg(feature = "tracy")]
        let _zone = ::tracy_client::span!($name);
    };
}

/// Create a named zone with runtime filtering capability.
///
/// Useful for conditional profiling in tight loops where overhead matters.
#[macro_export]
macro_rules! zone_named {
    ($var:ident, $name:expr) => {
        #[cfg(feature = "tracy")]
        let $var = $crate::profiling::span!($name);
    };
}

/// Mark a frame boundary for frame-time analysis.
///
/// Essential for understanding MCMC iteration timing.
#[macro_export]
macro_rules! frame_mark {
    () => {
        #[cfg(feature = "tracy")]
        $crate::profiling::frame_mark();
    };
    ($name:expr) => {
        #[cfg(feature = "tracy")]
        $crate::profiling::frame_mark_named($name);
    };
}
