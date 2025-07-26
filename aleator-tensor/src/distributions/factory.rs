//! Factory functions for creating distributions with the new backend.
//!
//! This module provides convenient factory functions that are the primary
//! interface for creating distributions. These functions handle parameter
//! validation and provide a clean API.

use super::{
    continuous::{Beta, Gamma, Normal, Uniform},
    discrete::{Bernoulli, Categorical},
};
use crate::backend::{ComputeBackend, IntoScalar};

// === Continuous Distributions ===

/// Create a normal (Gaussian) distribution.
///
/// # Arguments
///
/// * `backend` - The computation backend
/// * `mean` - The mean (μ) of the distribution
/// * `std` - The standard deviation (σ), must be > 0
///
/// # Panics
///
/// Panics if `std <= 0`.
///
/// # Examples
///
/// ```rust
/// use crate::distributions::normal;
/// use crate::backend::NativeBackend;
///
/// let backend = BurnBackend::<Autodiff<NdArray<f64>>>::new();
/// let dist = normal(&backend, 100.0, 15.0);
/// ```
#[must_use]
pub fn normal<B: ComputeBackend + Clone, M, S>(backend: &B, mean: M, std: S) -> Normal<B>
where
    M: IntoScalar<B>,
    S: IntoScalar<B>,
{
    Normal::new(backend.clone(), mean.into_scalar(), std.into_scalar())
}

/// Create a uniform distribution over [min, max).
///
/// # Arguments
///
/// * `backend` - The computation backend
/// * `min` - The minimum value (inclusive)
/// * `max` - The maximum value (exclusive)
///
/// # Panics
///
/// Panics if `min >= max`.
///
/// # Examples
///
/// ```rust
/// use crate::distributions::uniform;
/// use crate::backend::NativeBackend;
///
/// let backend = BurnBackend::<Autodiff<NdArray<f64>>>::new();
/// let dist = uniform(&backend, 0.0, 1.0);
/// ```
#[must_use]
pub fn uniform<B: ComputeBackend + Clone, Min, Max>(backend: &B, min: Min, max: Max) -> Uniform<B>
where
    Min: IntoScalar<B>,
    Max: IntoScalar<B>,
{
    Uniform::new(backend.clone(), min.into_scalar(), max.into_scalar())
}

/// Create a beta distribution.
///
/// # Arguments
///
/// * `backend` - The computation backend
/// * `alpha` - The alpha parameter, must be > 0
/// * `beta` - The beta parameter, must be > 0
///
/// # Panics
///
/// Panics if `alpha <= 0` or `beta <= 0`.
///
/// # Examples
///
/// ```rust
/// use crate::distributions::beta;
/// use crate::backend::NativeBackend;
///
/// let backend = BurnBackend::<Autodiff<NdArray<f64>>>::new();
/// // Uniform prior over probabilities
/// let dist = beta(&backend, 1.0, 1.0);
/// ```
#[must_use]
pub fn beta<B: ComputeBackend + Clone, A, Be>(backend: &B, alpha: A, beta: Be) -> Beta<B>
where
    A: IntoScalar<B>,
    Be: IntoScalar<B>,
{
    Beta::new(backend.clone(), alpha.into_scalar(), beta.into_scalar())
}

/// Create a gamma distribution.
///
/// # Arguments
///
/// * `backend` - The computation backend
/// * `shape` - The shape parameter (α), must be > 0
/// * `rate` - The rate parameter (β), must be > 0
///
/// # Panics
///
/// Panics if `shape <= 0` or `rate <= 0`.
///
/// # Examples
///
/// ```rust
/// use crate::distributions::gamma;
/// use crate::backend::NativeBackend;
///
/// let backend = BurnBackend::<Autodiff<NdArray<f64>>>::new();
/// // Exponential distribution (shape = 1)
/// let dist = gamma(&backend, 1.0, 2.0);
/// ```
#[must_use]
pub fn gamma<B: ComputeBackend + Clone, S, R>(backend: &B, shape: S, rate: R) -> Gamma<B>
where
    S: IntoScalar<B>,
    R: IntoScalar<B>,
{
    Gamma::new(backend.clone(), shape.into_scalar(), rate.into_scalar())
}

// === Discrete Distributions ===

/// Create a Bernoulli distribution.
///
/// # Arguments
///
/// * `backend` - The computation backend
/// * `p` - The probability of success, must be in [0, 1]
///
/// # Panics
///
/// Panics if `p` is not in [0, 1].
///
/// # Examples
///
/// ```rust
/// use crate::distributions::bernoulli;
/// use crate::backend::NativeBackend;
///
/// let backend = BurnBackend::<Autodiff<NdArray<f64>>>::new();
/// // Biased coin
/// let dist = bernoulli(&backend, 0.7);
/// ```
#[must_use]
pub fn bernoulli<B: ComputeBackend + Clone, P>(backend: &B, p: P) -> Bernoulli<B>
where
    P: IntoScalar<B>,
{
    // Use safe constructor to avoid edge case issues with transforms
    Bernoulli::new_safe(backend.clone(), p.into_scalar())
}

/// Create a categorical distribution.
///
/// # Arguments
///
/// * `backend` - The computation backend
/// * `probs` - The probabilities for each category, must sum to 1
///
/// # Panics
///
/// Panics if:
/// - `probs` is empty
/// - Any probability is negative
/// - Probabilities don't sum to 1 (within tolerance)
///
/// # Examples
///
/// ```rust
/// use crate::distributions::categorical;
/// use crate::backend::NativeBackend;
///
/// let backend = BurnBackend::<Autodiff<NdArray<f64>>>::new();
/// // Weighted die
/// let dist = categorical(&backend, &[0.1, 0.2, 0.3, 0.4]);
/// ```
#[must_use]
pub fn categorical<B: ComputeBackend + Clone>(backend: &B, probs: &[f64]) -> Categorical<B> {
    Categorical::new(backend.clone(), probs)
}

// === Convenience constructors for common cases ===

/// Create a standard normal distribution (mean=0, std=1).
///
/// # Examples
///
/// ```rust
/// use crate::distributions::standard_normal;
/// use crate::backend::NativeBackend;
///
/// let backend = BurnBackend::<Autodiff<NdArray<f64>>>::new();
/// let dist = standard_normal(&backend);
/// ```
#[must_use]
pub fn standard_normal<B: ComputeBackend + Clone>(backend: &B) -> Normal<B> {
    Normal::standard(backend.clone())
}

/// Create a standard uniform distribution over [0, 1).
///
/// # Examples
///
/// ```rust
/// use crate::distributions::standard_uniform;
/// use crate::backend::NativeBackend;
///
/// let backend = BurnBackend::<Autodiff<NdArray<f64>>>::new();
/// let dist = standard_uniform(&backend);
/// ```
#[must_use]
pub fn standard_uniform<B: ComputeBackend + Clone>(backend: &B) -> Uniform<B> {
    Uniform::standard(backend.clone())
}

/// Create a fair Bernoulli distribution (p=0.5).
///
/// # Examples
///
/// ```rust
/// use crate::distributions::fair_coin;
/// use crate::backend::NativeBackend;
///
/// let backend = BurnBackend::<Autodiff<NdArray<f64>>>::new();
/// let dist = fair_coin(&backend);
/// ```
#[must_use]
pub fn fair_coin<B: ComputeBackend + Clone>(backend: &B) -> Bernoulli<B> {
    Bernoulli::fair(backend.clone())
}

/// Create a uniform categorical distribution.
///
/// # Arguments
///
/// * `backend` - The computation backend
/// * `n` - The number of categories
///
/// # Panics
///
/// Panics if `n == 0`.
///
/// # Examples
///
/// ```rust
/// use crate::distributions::uniform_categorical;
/// use crate::backend::NativeBackend;
///
/// let backend = BurnBackend::<Autodiff<NdArray<f64>>>::new();
/// // Fair 6-sided die
/// let dist = uniform_categorical(&backend, 6);
/// ```
#[must_use]
pub fn uniform_categorical<B: ComputeBackend + Clone>(backend: &B, n: usize) -> Categorical<B> {
    Categorical::uniform(backend.clone(), n)
}
