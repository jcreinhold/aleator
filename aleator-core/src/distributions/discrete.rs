//! Discrete probability distributions using the new backend.

use super::{Distribution, DistributionInfo};
use crate::backend::{ComputeBackend, TensorOps, float_type::AleatorFloat};
use once_cell::sync::OnceCell;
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
    #[allow(dead_code)]
    backend: B,
    p: B::Tensor,
    // Cached for log_prob computation
    log_p: B::Tensor,
    log_1_minus_p: B::Tensor,
    // Cached distribution object for efficient sampling
    cached_dist: OnceCell<RandBernoulli>,
}

impl<B: ComputeBackend> Bernoulli<B> {
    /// Create a new Bernoulli distribution.
    ///
    /// # Panics
    ///
    /// Panics if `p` is not in [0, 1].
    #[must_use]
    pub fn new(backend: B, p: B::Scalar) -> Self {
        assert!(
            p >= B::Scalar::zero() && p <= B::Scalar::one(),
            "Probability must be in [0, 1]"
        );

        let p_tensor = B::Tensor::scalar(p);
        let one = B::Tensor::scalar(B::Scalar::one());
        let one_minus_p = backend.sub(&one, &p_tensor);

        // Precompute log probabilities
        let log_p = if p > B::Scalar::zero() {
            backend.log(&p_tensor)
        } else {
            B::Tensor::scalar(B::Scalar::neg_infinity())
        };

        let log_1_minus_p = if p < B::Scalar::one() {
            backend.log(&one_minus_p)
        } else {
            B::Tensor::scalar(B::Scalar::neg_infinity())
        };

        Self {
            backend,
            p: p_tensor,
            log_p,
            log_1_minus_p,
            cached_dist: OnceCell::new(),
        }
    }

    /// Create from tensor with safety checks for MCMC.
    ///
    /// Clamps probability to (epsilon, 1-epsilon) to avoid numerical issues
    /// with transforms during MCMC sampling.
    #[must_use]
    pub fn new_safe(backend: B, p: B::Scalar) -> Self {
        let epsilon = B::Scalar::from_f64(1e-10);
        let one = B::Scalar::one();
        let p_clamped = if p < epsilon {
            epsilon
        } else if p > one - epsilon {
            one - epsilon
        } else {
            p
        };
        Self::new(backend, p_clamped)
    }

    /// Create from tensor (for internal use).
    #[must_use]
    #[allow(dead_code)]
    pub(crate) fn from_tensor(backend: B, p: B::Tensor) -> Self {
        let one = B::Tensor::scalar(B::Scalar::one());
        let one_minus_p = backend.sub(&one, &p);

        // Handle edge cases for log probabilities
        let p_scalar = p.as_scalar();
        let log_p = if p_scalar > B::Scalar::zero() {
            backend.log(&p)
        } else {
            B::Tensor::scalar(B::Scalar::neg_infinity())
        };

        let log_1_minus_p = if p_scalar < B::Scalar::one() {
            backend.log(&one_minus_p)
        } else {
            B::Tensor::scalar(B::Scalar::neg_infinity())
        };

        Self {
            backend,
            p,
            log_p,
            log_1_minus_p,
            cached_dist: OnceCell::new(),
        }
    }

    /// Fair coin (p = 0.5).
    #[must_use]
    pub fn fair(backend: B) -> Self {
        Self::new(backend, B::Scalar::from_f64(0.5))
    }

    /// Get the probability parameter.
    #[must_use]
    pub const fn p(&self) -> &B::Tensor {
        &self.p
    }
}

impl<B: ComputeBackend> Distribution<B> for Bernoulli<B> {
    #[inline]
    fn sample<R: Rng>(&self, rng: &mut R) -> B::Tensor {
        // Get or create the cached distribution
        let dist = self.cached_dist.get_or_init(|| {
            let p = B::Scalar::to_f64(self.p.as_scalar());
            RandBernoulli::new(p).expect("Valid Bernoulli parameter")
        });

        // Sample from the cached distribution
        B::Tensor::scalar(if rng.sample(dist) {
            B::Scalar::one()
        } else {
            B::Scalar::zero()
        })
    }

    #[inline]
    fn log_prob(&self, value: &B::Tensor) -> B::Tensor {
        let value_scalar = value.as_scalar();
        let epsilon = B::Scalar::from_f64(f64::EPSILON);

        if (value_scalar - B::Scalar::one()).abs() < epsilon {
            // value = 1
            self.log_p.clone()
        } else if value_scalar.abs() < epsilon {
            // value = 0
            self.log_1_minus_p.clone()
        } else {
            // Invalid value
            B::Tensor::scalar(B::Scalar::neg_infinity())
        }
    }

    fn dist_info(&self) -> DistributionInfo {
        DistributionInfo::new("Bernoulli", vec![B::Scalar::to_f64(self.p.as_scalar())])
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
    #[allow(dead_code)]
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
        let prob_tensors: Vec<B::Tensor> = probs
            .iter()
            .map(|&p| B::Tensor::scalar(B::Scalar::from_f64(p)))
            .collect();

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
    #[inline]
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

        B::Tensor::scalar(B::Scalar::from_f64(category as f64))
    }

    #[inline]
    fn log_prob(&self, value: &B::Tensor) -> B::Tensor {
        let value_scalar = value.as_scalar();
        let value_f64 = B::Scalar::to_f64(value_scalar);
        #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
        let category = value_f64.round() as usize;

        if category < self.log_probs.len() && (value_f64 - category as f64).abs() < f64::EPSILON {
            self.log_probs[category].clone()
        } else {
            B::Tensor::scalar(B::Scalar::neg_infinity())
        }
    }

    fn dist_info(&self) -> DistributionInfo {
        let probs: Vec<f64> = self.probs.iter().map(|t| B::Scalar::to_f64(t.as_scalar())).collect();
        DistributionInfo::new("Categorical", probs)
    }
}
