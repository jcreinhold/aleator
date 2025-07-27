//! Traits for abstracting over different context types.

use super::{ContextError, ExecutionTrace};
use crate::address::Address;
use aleator_core::distributions::Distribution;

/// Trait for contexts that can be used in probabilistic programs.
///
/// This trait abstracts over `Context` and `MCMCContext` to allow
/// algorithms to work with either type efficiently.
pub trait ProbabilisticContext {
    /// Sample from a distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if the sampling process fails.
    fn sample<D>(&mut self, address: Address, distribution: &D) -> Result<f64, ContextError>
    where
        D: Distribution;

    /// Observe a value from a distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if the observation process fails.
    fn observe<D>(&mut self, address: Address, distribution: &D, observed_value: f64) -> Result<(), ContextError>
    where
        D: Distribution;

    /// Enter a new scope.
    fn enter_scope(&mut self, scope: Address);

    /// Exit the current scope.
    fn exit_scope(&mut self);

    /// Execute within a scope.
    ///
    /// # Errors
    ///
    /// Returns an error if the closure execution fails.
    fn with_scope<T, F>(&mut self, scope: Address, f: F) -> Result<T, ContextError>
    where
        F: FnOnce(&mut Self) -> Result<T, ContextError>;

    /// Get the current execution trace.
    fn execution_trace(&self) -> ExecutionTrace;

    /// Get the current total log probability.
    fn log_prob(&self) -> f64;

    /// Clear the trace.
    ///
    /// # Errors
    ///
    /// Returns an error if the clearing operation fails.
    fn clear_trace(&mut self) -> Result<(), ContextError>;
}
