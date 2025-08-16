//! Value-based distributions for automatic differentiation.
//!
//! This module provides a parallel ecosystem of distributions that mirror
//! those in aleator-core but work with Value types for automatic differentiation.
//! Users can write the same code they would for other inference methods, just
//! importing from this module instead of `aleator_core::distributions`.
//!
//! # Design Philosophy
//!
//! - **Complete decoupling**: These distributions are independent of aleator-core
//! - **Identical interface**: Same function names and usage patterns
//! - **Value-aware**: Accept and return Value types for autodiff support
//! - **Zero overhead**: In execution mode, operations compile to simple f64 math

use crate::autodiff::api::values::Value;
use fastrand::Rng;

pub mod continuous;
pub mod discrete;

// Re-export distribution types and factory functions
pub use continuous::{Beta, Gamma, Normal, Uniform};
pub use continuous::{beta, gamma, normal, uniform};
pub use discrete::{Bernoulli, Categorical};
pub use discrete::{bernoulli, categorical};

/// Trait for distributions that work with Value types.
///
/// This trait mirrors `aleator_core::Distribution` but operates on Value types
/// for automatic differentiation support.
pub trait ValueDistribution: Send + Sync {
    /// Sample a value from this distribution.
    ///
    /// In execution mode, this returns an immediate value.
    /// In recording mode, this would create graph nodes (though sampling
    /// typically happens through the context).
    fn sample(&self, rng: &mut Rng) -> Value;

    /// Compute the log probability at the given value.
    ///
    /// Returns a Value that represents either an immediate log probability
    /// or a graph node for the log probability computation.
    fn log_prob(&self, value: Value) -> Value;

    /// Get distribution information for graph building.
    ///
    /// Returns information about the distribution type and its parameters
    /// as Values. This is used during recording mode to build the computation graph.
    fn dist_info(&self) -> DistInfo;
}

/// Distribution information for graph building.
pub struct DistInfo {
    /// Distribution type name (e.g., "Normal", "Gamma")
    pub type_name: &'static str,
    /// Parameters as Values
    pub params: Vec<Value>,
}

impl DistInfo {
    /// Create new distribution info.
    pub fn new(type_name: &'static str, params: Vec<Value>) -> Self {
        Self { type_name, params }
    }
}
