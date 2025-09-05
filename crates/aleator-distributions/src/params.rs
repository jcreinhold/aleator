//! Distribution parameter trait for conversion to/from array representation.
//!
//! This module provides a trait that allows distribution parameters to be
//! converted to and from a fixed-size array representation. This is used
//! by inference algorithms (like MCMC) that need to store distributions
//! in a compact, cache-efficient format.

/// Trait for distribution parameters that can be converted to/from array representation.
///
/// This trait enables inference algorithms to store distribution parameters
/// in a uniform format without losing type information. The array representation
/// uses [f64; 4] which is sufficient for all standard distributions (most use 1-2 parameters).
///
/// # Design Rationale
///
/// MCMC and other inference algorithms need to store distributions in traces for replay
/// and proposal generation. Using a uniform array representation enables:
/// - Cache-efficient storage (24 bytes fits in 3/8 cache line)
/// - Fast comparison and dispatch
/// - No heap allocations
///
/// The conversion is only done once when storing in the trace, not repeatedly during
/// inference, so the cost is negligible.
pub trait DistributionParams: Copy + Send + Sync {
    /// Convert parameters to array representation.
    ///
    /// Unused array elements should be set to 0.0.
    fn to_array(&self) -> [f64; 4];

    /// Reconstruct parameters from array representation.
    ///
    /// Implementations should ignore unused array elements.
    fn from_array(arr: [f64; 4]) -> Self;
}

// Default implementation for [f64; 4] itself
impl DistributionParams for [f64; 4] {
    fn to_array(&self) -> [f64; 4] {
        *self
    }

    fn from_array(arr: [f64; 4]) -> Self {
        arr
    }
}
