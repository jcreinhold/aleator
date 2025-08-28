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

use crate::api::values::TrackedValue;
use crate::infrastructure::distributions::{DistributionFamily, DistributionKind};
use fastrand::Rng;

pub mod continuous;
pub mod discrete;

// Re-export continuous distribution types
pub use continuous::{
    Beta, Cauchy, ChiSquare, Exponential, FDistribution, Gamma, HalfCauchy, InverseGamma, Laplace, Logistic, Lognormal,
    Normal, StudentT, Uniform, Weibull,
};

// Re-export continuous distribution factory functions
pub use continuous::{
    beta, cauchy, chi_square, exponential, f_distribution, gamma, half_cauchy, inverse_gamma, laplace, logistic,
    lognormal, normal, student_t, uniform, weibull,
};

// Re-export discrete distribution types
pub use discrete::{Bernoulli, Binomial, Categorical, DiscreteUniform, Geometric, NegativeBinomial, Poisson};

// Re-export discrete distribution factory functions
pub use discrete::{
    bernoulli, binomial, categorical, discrete_uniform, fair_coin, geometric, negative_binomial, poisson,
    uniform_categorical,
};

/// Trait for distributions that work with Value types.
///
/// This trait mirrors `aleator_core::Distribution` but operates on Value types
/// for automatic differentiation support.
///
/// # Type Safety Through Families
///
/// The `Family` associated type creates a compile-time connection to the
/// unified distribution type system. This ensures that:
/// - API and JIT layers reference the same distribution families
/// - New distributions must be added to the central `DistributionKind` enum
/// - The compiler enforces consistency across all layers
pub trait ValueDistribution: Send + Sync {
    /// The distribution family this implementation belongs to.
    ///
    /// This creates the type-safe connection to `IRDistribution`.
    /// When you implement `ValueDistribution` for a type like `Normal`,
    /// you must specify its family (e.g., `NormalFamily`), which
    /// ensures it corresponds to the same distribution in the JIT layer.
    type Family: DistributionFamily;

    /// Sample a value from this distribution.
    ///
    /// In execution mode, this returns an immediate value.
    /// In recording mode, this would create graph nodes (though sampling
    /// typically happens through the context).
    fn sample(&self, rng: &mut Rng) -> TrackedValue;

    /// Compute the log probability at the given value.
    ///
    /// Returns a Value that represents either an immediate log probability
    /// or a graph node for the log probability computation.
    fn log_prob(&self, value: TrackedValue) -> TrackedValue;

    /// Get distribution information for graph building.
    ///
    /// Returns information about the distribution type and its parameters
    /// as Values. This is used during recording mode to build the computation graph.
    fn dist_info(&self) -> DistInfo;

    /// Get the distribution kind for pattern matching and serialization.
    ///
    /// This allows us to go from a trait object to a matchable enum value.
    /// It's automatically derived from the Family associated type, ensuring
    /// consistency between the type and its kind.
    fn kind(&self) -> DistributionKind {
        Self::Family::KIND
    }
}

/// Distribution information for graph building.
pub struct DistInfo {
    /// Distribution type name (e.g., "Normal", "Gamma")
    pub type_name: &'static str,
    /// Parameters as Values
    pub params: Vec<TrackedValue>,
}

impl DistInfo {
    /// Create new distribution info.
    pub fn new(type_name: &'static str, params: Vec<TrackedValue>) -> Self {
        Self { type_name, params }
    }
}
