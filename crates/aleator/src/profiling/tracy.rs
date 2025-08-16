//! Tracy profiler integration for nanosecond-precision performance analysis.
//!
//! This module provides direct access to tracy-client functionality with
//! Aleator-specific configuration and helper functions.
//!
//! # Design Philosophy
//!
//! We expose tracy functionality through clean, idiomatic Rust macros that:
//! 1. Compile away completely when tracy is disabled
//! 2. Provide block-based instrumentation for natural scoping
//! 3. Enable conditional profiling to reduce overhead

pub use tracy_client::{Client, Span, span};

/// Create a colored span for better visualization.
#[macro_export]
macro_rules! span_color {
    ($name:expr, $color:expr) => {
        ::tracy_client::Span::new_color($name, "", file!(), line!(), $color)
    };
}

/// Initialize tracy client for profiling.
///
/// Call this early in `main()` when using tracy profiling.
/// This is a no-op if tracy is already initialized.
pub fn init() {
    // Tracy client initializes on first use, but we can ensure it's ready
    let _ = Client::running();
}

/// Check if tracy profiler is connected.
pub fn is_connected() -> bool {
    Client::is_running()
}

/// Mark a frame boundary for iteration timing.
pub fn frame_mark() {
    tracy_client::frame_mark();
}

/// Mark a named frame boundary (e.g., `"mcmc_chain_1"`).
pub fn frame_mark_named(_name: &str) {
    // tracy-client doesn't support named frame marks, just use regular frame_mark
    tracy_client::frame_mark();
}
