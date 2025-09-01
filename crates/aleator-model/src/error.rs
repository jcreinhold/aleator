//! Core error type for context operations.
//!
//! This module contains only the minimal error type needed by the Context trait.
//! Algorithm-specific errors should be defined in their respective modules.

#[cfg(not(feature = "std"))]
use alloc::string::String;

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
    Distribution(String),

    /// Address provided is invalid or malformed.
    #[cfg_attr(feature = "std", error("invalid address: {0}"))]
    InvalidAddress(String),

    /// Custom error from user code.
    #[cfg_attr(feature = "std", error("custom error: {0}"))]
    Custom(String),

    /// Context is in an invalid state for the requested operation.
    #[cfg_attr(feature = "std", error("invalid state: {0}"))]
    InvalidState(String),

    /// Required address not found in trace.
    #[cfg_attr(feature = "std", error("address not found: {0}"))]
    AddressNotFound(String),

    /// Failed to update trace.
    #[cfg_attr(feature = "std", error("trace update failed: {0}"))]
    TraceUpdateFailed(String),

    /// Non-finite value encountered.
    #[cfg_attr(feature = "std", error("non-finite value: {0}"))]
    NonFiniteValue(&'static str),

    /// Duplicate parameter name in model.
    #[cfg_attr(feature = "std", error("duplicate parameter name: {0}"))]
    DuplicateName(String),
}

impl ContextError {
    /// Create a custom error with a message.
    pub fn custom(msg: impl Into<String>) -> Self {
        Self::Custom(msg.into())
    }

    /// Create an invalid address error.
    pub fn invalid_address(addr: impl Into<String>) -> Self {
        Self::InvalidAddress(addr.into())
    }

    /// Create an invalid state error.
    pub fn invalid_state(msg: impl Into<String>) -> Self {
        Self::InvalidState(msg.into())
    }
}
