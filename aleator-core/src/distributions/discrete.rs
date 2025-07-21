//! Discrete probability distributions using the new backend.

use super::{Distribution, DistributionInfo};
use crate::backend::{ComputeBackend, TensorOps};
use rand::Rng;
use rand_distr::Bernoulli as RandBernoulli;

/// Bernoulli distribution (coin flip).
///
/// Models binary outcomes with probability `p` of success.
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::{Bernoulli, Distribution};
/// use aleator_core::backend::{ComputeBackend, NativeBackend, TensorOps};
/// use rand::rng;
///
/// let backend = NativeBackend::<f64>::new();
/// let p = backend.scalar(0.5);
/// // Fair coin
/// let fair_coin = Bernoulli::new(backend.clone(), 0.5);
/// let mut rng = rng();
/// let flip = fair_coin.sample(&mut rng);
/// let result = flip.as_scalar();
/// assert!((result - 0.0).abs() < f64::EPSILON || (result - 1.0).abs() < f64::EPSILON);
/// ```
#[derive(Debug, Clone)]
pub struct Bernoulli<B: ComputeBackend> {
    backend: B,
    p: B::Tensor,
    // Cached for log_prob computation
    log_p: B::Tensor,
    log_1_minus_p: B::Tensor,
}

impl<B: ComputeBackend> Bernoulli<B> {
    /// Create a new Bernoulli distribution.
    ///
    /// # Panics
    ///
    /// Panics if `p` is not in [0, 1].
    #[must_use]
    pub fn new(backend: B, p: f64) -> Self {
        assert!((0.0..=1.0).contains(&p), "Probability must be in [0, 1]");

        let p_tensor = backend.scalar(p);
        let one = backend.scalar(1.0);
        let one_minus_p = backend.sub(&one, &p_tensor);

        // Precompute log probabilities
        let log_p = if p > 0.0 {
            backend.log(&p_tensor)
        } else {
            backend.scalar(f64::NEG_INFINITY)
        };

        let log_1_minus_p = if p < 1.0 {
            backend.log(&one_minus_p)
        } else {
            backend.scalar(f64::NEG_INFINITY)
        };

        Self {
            backend,
            p: p_tensor,
            log_p,
            log_1_minus_p,
        }
    }

    /// Create from tensor with safety checks for MCMC.
    ///
    /// Clamps probability to (epsilon, 1-epsilon) to avoid numerical issues
    /// with transforms during MCMC sampling.
    #[must_use]
    pub fn new_safe(backend: B, p: f64) -> Self {
        const EPSILON: f64 = 1e-10;
        let p_clamped = p.clamp(EPSILON, 1.0 - EPSILON);
        Self::new(backend, p_clamped)
    }

    /// Create from tensor (for internal use).
    #[must_use]
    #[allow(dead_code)]
    pub(crate) fn from_tensor(backend: B, p: B::Tensor) -> Self {
        let one = backend.scalar(1.0);
        let one_minus_p = backend.sub(&one, &p);

        // Handle edge cases for log probabilities
        let p_scalar = p.as_scalar();
        let log_p = if p_scalar > 0.0 {
            backend.log(&p)
        } else {
            backend.scalar(f64::NEG_INFINITY)
        };

        let log_1_minus_p = if p_scalar < 1.0 {
            backend.log(&one_minus_p)
        } else {
            backend.scalar(f64::NEG_INFINITY)
        };

        Self {
            backend,
            p,
            log_p,
            log_1_minus_p,
        }
    }

    /// Fair coin (p = 0.5).
    #[must_use]
    pub fn fair(backend: B) -> Self {
        Self::new(backend, 0.5)
    }

    /// Get the probability parameter.
    #[must_use]
    pub const fn p(&self) -> &B::Tensor {
        &self.p
    }
}

impl<B: ComputeBackend> Distribution<B> for Bernoulli<B> {
    fn sample<R: Rng>(&self, rng: &mut R) -> B::Tensor {
        let p = self.p.as_scalar();
        let dist = RandBernoulli::new(p).expect("Valid Bernoulli parameter");
        self.backend.scalar(if rng.sample(dist) { 1.0 } else { 0.0 })
    }

    fn log_prob(&self, value: &B::Tensor) -> B::Tensor {
        let value_f64 = value.as_scalar();

        if (value_f64 - 1.0).abs() < f64::EPSILON {
            // value = 1
            self.log_p.clone()
        } else if value_f64.abs() < f64::EPSILON {
            // value = 0
            self.log_1_minus_p.clone()
        } else {
            // Invalid value
            self.backend.scalar(f64::NEG_INFINITY)
        }
    }

    fn dist_info(&self) -> DistributionInfo {
        DistributionInfo::new("Bernoulli", vec![self.p.as_scalar()])
    }
}

/// Categorical distribution (discrete distribution over K categories).
///
/// Models selection from K mutually exclusive categories.
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::{Categorical, Distribution};
/// use aleator_core::backend::{ComputeBackend, NativeBackend, TensorOps};
/// use rand::rng;
///
/// let backend = NativeBackend::<f64>::new();
/// // Dice roll (uniform over 6 outcomes)
/// let probs = &[1.0/6.0; 6];
/// let dice = Categorical::new(backend.clone(), probs);
/// let mut rng = rng();
/// let roll = dice.sample(&mut rng);
/// let category = roll.as_scalar() as usize;
/// assert!(category < 6);
/// ```
#[derive(Debug, Clone)]
pub struct Categorical<B: ComputeBackend> {
    backend: B,
    probs: Vec<B::Tensor>,
    // Cached for log_prob computation
    log_probs: Vec<B::Tensor>,
    // Cumulative probabilities for sampling
    cumsum: Vec<f64>,
}

impl<B: ComputeBackend> Categorical<B> {
    /// Create a new categorical distribution.
    ///
    /// # Panics
    ///
    /// Panics if:
    /// - `probs` is empty
    /// - Any probability is negative
    /// - Probabilities don't sum to 1 (within tolerance)
    #[must_use]
    pub fn new(backend: B, probs: &[f64]) -> Self {
        assert!(!probs.is_empty(), "Probabilities cannot be empty");
        assert!(probs.iter().all(|&p| p >= 0.0), "Probabilities must be non-negative");

        let sum: f64 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6, "Probabilities must sum to 1, got {sum}");

        // Convert to tensors
        let prob_tensors: Vec<B::Tensor> = probs.iter().map(|&p| backend.scalar(p)).collect();

        // Compute log probabilities
        let log_probs: Vec<B::Tensor> = prob_tensors.iter().map(|p| backend.log(p)).collect();

        // Compute cumulative sum for sampling
        let mut cumsum = Vec::with_capacity(probs.len());
        let mut acc = 0.0;
        for &p in probs {
            acc += p;
            cumsum.push(acc);
        }

        Self {
            backend,
            probs: prob_tensors,
            log_probs,
            cumsum,
        }
    }

    /// Create a uniform categorical distribution over n categories.
    ///
    /// # Panics
    ///
    /// Panics if n is 0.
    #[must_use]
    pub fn uniform(backend: B, n: usize) -> Self {
        assert!(n > 0, "Number of categories must be positive");
        let prob = 1.0 / n as f64;
        let probs = vec![prob; n];
        Self::new(backend, &probs)
    }

    /// Get the number of categories.
    #[must_use]
    pub const fn num_categories(&self) -> usize {
        self.probs.len()
    }

    /// Get the probability of a specific category.
    #[must_use]
    pub fn prob(&self, category: usize) -> Option<&B::Tensor> {
        self.probs.get(category)
    }
}

impl<B: ComputeBackend> Distribution<B> for Categorical<B> {
    fn sample<R: Rng>(&self, rng: &mut R) -> B::Tensor {
        let u: f64 = rng.random();

        // Binary search for the category
        let category = self
            .cumsum
            .binary_search_by(|&cum| {
                if cum <= u {
                    std::cmp::Ordering::Less
                } else {
                    std::cmp::Ordering::Greater
                }
            })
            .unwrap_or_else(|i| i);

        self.backend.scalar(category as f64)
    }

    fn log_prob(&self, value: &B::Tensor) -> B::Tensor {
        let value_f64 = value.as_scalar();
        #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
        let category = value_f64.round() as usize;

        if category < self.log_probs.len() && (value_f64 - category as f64).abs() < f64::EPSILON {
            self.log_probs[category].clone()
        } else {
            self.backend.scalar(f64::NEG_INFINITY)
        }
    }

    fn dist_info(&self) -> DistributionInfo {
        let probs: Vec<f64> = self
            .probs
            .iter()
            .map(super::super::backend::tensor_ops::TensorOps::as_scalar)
            .collect();
        DistributionInfo::new("Categorical", probs)
    }
}
