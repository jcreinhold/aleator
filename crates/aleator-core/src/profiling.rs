//! Performance profiling support for aleator-core distributions.
//!
//! Provides conditional tracy instrumentation for distribution operations.

/// Instrument a block of code with a tracy zone.
///
/// This macro provides clean API for tracy instrumentation in distributions.
/// The zone automatically ends when the block completes.
#[macro_export]
macro_rules! profile_zone {
    ($name:expr, $body:expr) => {{
        #[cfg(feature = "tracy")]
        let _profiling_zone = ::tracy_client::span!($name);
        $body
    }};
}
