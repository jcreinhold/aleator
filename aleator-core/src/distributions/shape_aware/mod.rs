//! Shape-aware probability distributions.
//!
//! This module provides distributions that work with both scalars and tensors,
//! supporting automatic broadcasting and batch sampling.

#![allow(clippy::missing_const_for_fn)]
#![allow(clippy::use_self)]
#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]

use crate::backend::ComputationBackend;
use crate::shape::Shape;
use crate::value::Value;
use rand::Rng;

/// Trait for shape-aware probability distributions.
///
/// This trait extends the distribution concept to work with both scalar
/// and tensor values, supporting automatic broadcasting.
pub trait ShapeAwareDistribution<B: ComputationBackend>: Send + Sync {
    /// Sample a value from this distribution.
    ///
    /// The output shape is determined by the parameter shapes through broadcasting.
    fn sample<R: Rng>(&self, rng: &mut R) -> Value<B>;

    /// Sample multiple values in a batch.
    ///
    /// The output shape is the concatenation of `batch_shape` and the distribution's event shape.
    fn sample_batch<R: Rng>(&self, rng: &mut R, batch_shape: &Shape) -> Value<B>;

    /// Compute the log probability density/mass at the given value.
    ///
    /// The output shape is determined by broadcasting the input value with the parameters.
    fn log_prob(&self, value: &Value<B>) -> Value<B>;
}

pub mod continuous;
pub mod discrete;

// Re-export distributions for convenience
pub use continuous::{Gamma, Normal, Uniform};
pub use discrete::Bernoulli;
