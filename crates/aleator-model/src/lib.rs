//! Model definition and execution traits for Aleator probabilistic programming.
//!
//! This crate provides the fundamental abstractions that connect probabilistic
//! models with inference algorithms. It defines the contract between user-defined
//! models and the various inference methods available in Aleator.
//!
//! ## Core Abstractions
//!
//! - **`Program`**: The trait that probabilistic models implement
//! - **`Context`**: The interface that inference algorithms provide to models
//! - **`ContextError`**: Errors that can occur during model execution
//!
//! ## Design Philosophy
//!
//! This crate follows the principle of deep modules: simple interfaces that hide
//! powerful functionality. The traits here are intentionally minimal, providing
//! just enough structure for models and inference algorithms to interact.

#![cfg_attr(not(feature = "std"), no_std)]

#[cfg(not(feature = "std"))]
extern crate alloc;

mod error;

use aleator_distributions::Distribution;
pub use error::ContextError;

/// A probabilistic program that can be executed by inference algorithms.
///
/// This trait represents the interface between user-defined probabilistic
/// models and inference algorithms. The simple interface (just `run`) hides
/// the complexity of probabilistic program execution.
///
/// # Implementation Note
///
/// This trait is implemented for closures, enabling the ergonomic API where
/// users can define models as simple functions.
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

// Implement Program for closures - this enables the ergonomic API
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
/// This trait defines the essential operations that probabilistic programs
/// need: sampling from distributions, observing data, and adding custom
/// log probability contributions.
///
/// # Design Rationale
///
/// Each inference algorithm (MCMC, SMC, forward sampling) implements this
/// trait differently, hiding their complex internal mechanics behind these
/// simple methods. This is the key abstraction that enables vertical
/// slice architecture - algorithms share this interface but nothing else.
///
/// # Automatic Addressing
///
/// The Context trait no longer requires manual addresses. Each implementation
/// uses Rust's `#[track_caller]` attribute combined with execution counters
/// to automatically generate unique, deterministic addresses for each sample
/// and observe call. This eliminates the need for users to think about
/// addressing while maintaining the determinism required for inference.
///
/// # Type Parameters
///
/// The trait is not generic over the sample type - it always works with `f64`.
/// This keeps the trait simple and avoids complex associated types. Algorithms
/// that need to work with other types can wrap or transform values as needed.
pub trait Context {
    /// Sample a value from a distribution.
    ///
    /// This method generates a new sample from the given distribution.
    /// The implementation automatically assigns a unique address based on
    /// the call site and execution count, eliminating the need for manual
    /// address specification.
    ///
    /// # Type Parameters
    ///
    /// - `D`: Any type that represents a distribution
    ///
    /// # Errors
    ///
    /// Returns `ContextError` if:
    /// - The distribution parameters are invalid
    /// - The context is in an invalid state
    fn sample<D>(&mut self, distribution: &D) -> Result<f64, ContextError>
    where
        D: Distribution;

    /// Observe a value from a distribution (condition on data).
    ///
    /// This method conditions the probabilistic program on observed data by
    /// computing the log probability of the value under the distribution.
    /// The implementation automatically assigns a unique address based on
    /// the call site and execution count.
    ///
    /// # Type Parameters
    ///
    /// - `D`: Any type that represents a distribution
    ///
    /// # Errors
    ///
    /// Returns `ContextError` if:
    /// - The distribution cannot compute the log probability
    /// - The value is invalid for the distribution
    fn observe<D>(&mut self, distribution: &D, value: f64) -> Result<(), ContextError>
    where
        D: Distribution;

    /// Add an arbitrary log probability contribution.
    ///
    /// This method adds a custom log probability value to the total, enabling
    /// models that cannot be expressed using standard distributions alone.
    /// Common uses include custom likelihoods, potentials, and constraints.
    ///
    /// # Why Factor?
    ///
    /// The name "factor" comes from factor graphs in probabilistic graphical
    /// models, where factors represent arbitrary positive functions that
    /// contribute to the joint probability. In log space, these become
    /// additive contributions to the log probability.
    ///
    /// # Errors
    ///
    /// Returns `ContextError` if:
    /// - The log probability is non-finite (NaN or infinite)
    /// - The context is in an invalid state
    fn factor(&mut self, log_prob: f64) -> Result<(), ContextError>;
}
