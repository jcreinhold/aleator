//! Core error type for context operations.
//!
//! This module contains only the minimal error type needed by the Context trait.
//! Algorithm-specific errors should be defined in their respective modules.

use crate::distributions::DistributionError;

/// Error type for context operations.
///
/// Represents errors that can occur during probabilistic program execution
/// within a context. This is intentionally minimal - algorithms should define
/// their own richer error types that can wrap or extend this.
#[derive(Debug)]
#[cfg_attr(feature = "std", derive(thiserror::Error))]
pub enum ContextError {
    /// Error from a distribution operation.
    #[cfg_attr(feature = "std", error("distribution error: {0}"))]
    Distribution(#[from] DistributionError),

    /// Address provided is invalid or malformed.
    #[cfg_attr(feature = "std", error("invalid address: {0}"))]
    InvalidAddress(String),

    /// Custom error from user code.
    #[cfg_attr(feature = "std", error("custom error: {0}"))]
    Custom(String),

    /// Context is in an invalid state for the requested operation.
    #[cfg_attr(feature = "std", error("invalid state: {0}"))]
    InvalidState(String),

    /// Address was not found in the trace.
    #[cfg_attr(feature = "std", error("address not found: {0}"))]
    AddressNotFound(String),

    /// Failed to update the execution trace.
    #[cfg_attr(feature = "std", error("trace update failed: {0}"))]
    TraceUpdateFailed(String),

    /// Attempt to reuse an address that already exists.
    #[cfg_attr(feature = "std", error("address already in use: {0:?}"))]
    AddressReuse(crate::Address),

    /// Address is missing from the trace.
    #[cfg_attr(feature = "std", error("address missing from trace: {0:?}"))]
    AddressMissing(crate::Address),
}

// Manual From impl for no_std compatibility
#[cfg(not(feature = "std"))]
impl From<DistributionError> for ContextError {
    fn from(err: DistributionError) -> Self {
        ContextError::Distribution(err)
    }
}
