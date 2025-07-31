//! Core traits and types shared across all inference algorithms.
//!
//! This module contains only the minimal abstractions that are truly generic
//! across all algorithms. Algorithm-specific functionality belongs in the
//! algorithm's own module.

pub mod address;

// Re-export core address functionality
pub use address::{Address, AddressId, IntoAddress, auto, get_address_string, intern_string};

use aleator_core::distributions::Distribution;

/// Error type for context operations.
#[derive(Debug, thiserror::Error)]
pub enum ContextError {
    /// Error from a distribution operation.
    #[error("distribution error: {0}")]
    Distribution(#[from] aleator_core::distributions::DistributionError),

    /// Address provided is invalid or malformed.
    #[error("invalid address: {0}")]
    InvalidAddress(String),

    /// Custom error from user code.
    #[error("custom error: {0}")]
    Custom(String),

    /// Context is in an invalid state for the requested operation.
    #[error("invalid state: {0}")]
    InvalidState(String),

    /// Address was not found in the trace.
    #[error("address not found: {0}")]
    AddressNotFound(String),

    /// Failed to update the execution trace.
    #[error("trace update failed: {0}")]
    TraceUpdateFailed(String),
}

/// A probabilistic program that can be executed by inference algorithms.
pub trait Program<Ctx> {
    /// The output type of the program.
    type Output;

    /// Execute the program with the given context.
    ///
    /// # Errors
    ///
    /// Returns `ContextError` if the program encounters an error during execution,
    /// such as invalid distributions or sampling failures.
    fn run(&self, ctx: &mut Ctx) -> Result<Self::Output, ContextError>;
}

// Implement Program for closures
impl<Ctx, T, F> Program<Ctx> for F
where
    F: Fn(&mut Ctx) -> Result<T, ContextError>,
{
    type Output = T;

    fn run(&self, ctx: &mut Ctx) -> Result<Self::Output, ContextError> {
        self(ctx)
    }
}

/// Minimal context trait that all inference algorithms must provide.
///
/// This trait defines only the essential operations that probabilistic
/// programs need: sampling from distributions and observing data.
pub trait Context {
    /// Sample a value from a distribution.
    ///
    /// # Errors
    ///
    /// Returns `ContextError` if sampling fails, the address is invalid,
    /// or the distribution parameters are invalid.
    fn sample<A, D>(&mut self, address: A, distribution: &D) -> Result<f64, ContextError>
    where
        A: Into<Address>,
        D: Distribution;

    /// Observe a value from a distribution (condition on data).
    ///
    /// # Errors
    ///
    /// Returns `ContextError` if the observation fails, the address is invalid,
    /// or the distribution cannot compute the log probability of the value.
    fn observe<A, D>(&mut self, address: A, distribution: &D, value: f64) -> Result<(), ContextError>
    where
        A: Into<Address>,
        D: Distribution;
}
