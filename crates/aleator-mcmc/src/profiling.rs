//! Profiling utilities for MCMC performance monitoring.

/// Profile zone macro for performance measurements.
///
/// This is a simplified version that does nothing in this extracted crate.
/// For full profiling support, integrate with tracy or other profiling tools.
#[macro_export]
macro_rules! profile_zone {
    ($name:expr, $body:block) => {
        $body
    };
    ($name:expr, $expr:expr) => {
        $expr
    };
}

/// Profile frame macro for performance measurements.
#[macro_export]
macro_rules! profile_frame {
    () => {
        // Do nothing in simplified version
    };
}
