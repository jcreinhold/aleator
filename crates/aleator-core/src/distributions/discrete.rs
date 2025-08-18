//! Discrete probability distributions optimized for scalar operations.
//!
//! All distributions work directly with f64 values, eliminating the 10-100x
//! overhead of tensor abstractions.

#![allow(clippy::arithmetic_side_effects)]

use super::{Distribution, DistributionError, DistributionInfo, type_ids};
use crate::math::log_gamma;

/// Bernoulli distribution (coin flip).
///
/// Models binary outcomes with probability `p` of success.
/// Returns 1.0 for success and 0.0 for failure.
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::{Bernoulli, Distribution};
/// use aleator_core::sampling::new_rng;
///
/// // Fair coin
/// let fair_coin = Bernoulli::new(0.5);
/// let mut rng = new_rng();
/// let flip = fair_coin.sample(&mut rng);
/// assert!(flip == 0.0 || flip == 1.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bernoulli {
    p: f64,
    /// Precomputed log(p) for efficiency
    log_p: f64,
    /// Precomputed log(1-p) for efficiency
    log_1_minus_p: f64,
}

impl Bernoulli {
    /// Create a new Bernoulli distribution.
    ///
    /// # Panics
    ///
    /// Panics if `p` is not in [0, 1].
    #[must_use]
    #[allow(clippy::panic, clippy::expect_used)]
    pub fn new(p: f64) -> Self {
        Self::try_new(p).expect("Invalid Bernoulli distribution parameters")
    }

    /// Try to create a new Bernoulli distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if `p` is not in [0, 1].
    pub fn try_new(p: f64) -> Result<Self, DistributionError> {
        if !(0.0..=1.0).contains(&p) {
            return Err(DistributionError::InvalidParameter(format!(
                "Probability must be in [0, 1], got {p}"
            )));
        }

        // Precompute log probabilities, handling edge cases
        let log_p = if p > 0.0 { p.ln() } else { f64::NEG_INFINITY };
        let log_1_minus_p = if p < 1.0 { (1.0 - p).ln() } else { f64::NEG_INFINITY };

        Ok(Self {
            p,
            log_p,
            log_1_minus_p,
        })
    }

    /// Create from probability with safety checks for MCMC.
    ///
    /// Clamps probability to [epsilon, 1-epsilon] to avoid numerical issues
    /// with transforms during MCMC sampling.
    #[must_use]
    pub fn new_safe(p: f64) -> Self {
        const EPSILON: f64 = 1e-10;
        let p_clamped = p.clamp(EPSILON, 1.0 - EPSILON);
        Self::new(p_clamped)
    }

    /// Fair coin (p = 0.5).
    #[must_use]
    pub fn fair() -> Self {
        Self {
            p: 0.5,
            log_p: -core::f64::consts::LN_2,
            log_1_minus_p: -core::f64::consts::LN_2,
        }
    }

    /// Always true (p = 1).
    #[must_use]
    pub const fn always() -> Self {
        Self {
            p: 1.0,
            log_p: 0.0, // ln(1) = 0
            log_1_minus_p: f64::NEG_INFINITY,
        }
    }

    /// Never true (p = 0).
    #[must_use]
    pub const fn never() -> Self {
        Self {
            p: 0.0,
            log_p: f64::NEG_INFINITY,
            log_1_minus_p: 0.0, // ln(1) = 0
        }
    }

    /// Get the probability parameter.
    #[must_use]
    #[inline]
    pub const fn p(&self) -> f64 {
        self.p
    }
}

impl Distribution for Bernoulli {
    #[inline]
    fn sample(&self, rng: &mut fastrand::Rng) -> f64 {
        crate::profile_zone!("bernoulli_sample", {
            // More efficient than generating a uniform and comparing
            // Uses the fact that fastrand generates integers uniformly
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let threshold = (self.p * 18_446_744_073_709_551_616.0) as u64;
            if rng.u64(..) < threshold { 1.0 } else { 0.0 }
        })
    }

    #[inline]
    fn log_prob(&self, value: f64) -> f64 {
        crate::profile_zone!("bernoulli_log_prob", {
            if (value - 1.0).abs() < f64::EPSILON {
                self.log_p
            } else if value.abs() < f64::EPSILON {
                self.log_1_minus_p
            } else {
                f64::NEG_INFINITY
            }
        })
    }

    #[inline]
    fn dist_info(&self) -> DistributionInfo {
        DistributionInfo::new("Bernoulli", [self.p, 0.0, 0.0, 0.0], 1, Some(type_ids::BERNOULLI))
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "Bernoulli"
    }
}

/// Categorical distribution (discrete choice).
///
/// Models selection from a finite set of categories with given probabilities.
/// Returns the selected category index as a f64 (0.0, 1.0, 2.0, ...).
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::{Categorical, Distribution};
/// use aleator_core::sampling::new_rng;
///
/// // Biased die: 1=10%, 2=20%, 3=30%, 4=10%, 5=10%, 6=20%
/// let die = Categorical::new(&[0.1, 0.2, 0.3, 0.1, 0.1, 0.2]);
/// let mut rng = new_rng();
/// let roll = die.sample(&mut rng) as usize + 1; // Convert to 1-based
/// assert!((1..=6).contains(&roll));
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Categorical {
    /// Normalized probabilities
    probs: Vec<f64>,
    /// Cumulative distribution function for sampling
    cdf: Vec<f64>,
    /// Precomputed log probabilities
    log_probs: Vec<f64>,
}

impl Categorical {
    /// Create a new categorical distribution.
    ///
    /// Weights are automatically normalized to sum to 1.
    ///
    /// # Panics
    ///
    /// Panics if weights are empty or all non-positive.
    #[must_use]
    #[allow(clippy::panic, clippy::expect_used)]
    pub fn new(weights: &[f64]) -> Self {
        Self::try_new(weights).expect("Invalid Categorical distribution parameters")
    }

    /// Try to create a new categorical distribution.
    ///
    /// Weights are automatically normalized to sum to 1.
    ///
    /// # Errors
    ///
    /// Returns an error if weights are empty or all non-positive.
    pub fn try_new(weights: &[f64]) -> Result<Self, DistributionError> {
        if weights.is_empty() {
            return Err(DistributionError::InvalidParameter(
                "Weights cannot be empty".to_string(),
            ));
        }

        // Compute sum for normalization
        let sum: f64 = weights.iter().sum();
        if sum <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Weights must sum to positive value, got {sum}"
            )));
        }

        // Normalize probabilities
        let probs: Vec<f64> = weights.iter().map(|&w| w / sum).collect();

        // Compute CDF for efficient sampling
        let mut cdf = Vec::with_capacity(probs.len());
        let mut cumsum = 0.0;
        for &p in &probs {
            cumsum += p;
            cdf.push(cumsum);
        }
        // Ensure last element is exactly 1.0 to avoid edge cases
        if let Some(last) = cdf.last_mut() {
            *last = 1.0;
        }

        // Compute log probabilities
        let log_probs: Vec<f64> = probs
            .iter()
            .map(|&p| if p > 0.0 { p.ln() } else { f64::NEG_INFINITY })
            .collect();

        Ok(Self { probs, cdf, log_probs })
    }

    /// Create a uniform categorical distribution.
    ///
    /// All categories have equal probability 1/n.
    ///
    /// # Panics
    ///
    /// Panics if `n == 0`.
    #[must_use]
    #[allow(clippy::panic, clippy::expect_used)]
    pub fn uniform(n: usize) -> Self {
        Self::try_uniform(n).expect("Invalid Categorical distribution parameters")
    }

    /// Try to create a uniform categorical distribution.
    ///
    /// All categories have equal probability 1/n.
    ///
    /// # Errors
    ///
    /// Returns an error if `n == 0`.
    pub fn try_uniform(n: usize) -> Result<Self, DistributionError> {
        if n == 0 {
            return Err(DistributionError::InvalidParameter(
                "Number of categories must be positive".to_string(),
            ));
        }

        #[allow(clippy::cast_precision_loss)] // Safe for reasonable category counts
        let p = 1.0 / n as f64;
        let probs = vec![p; n];
        let log_p = p.ln();
        let log_probs = vec![log_p; n];

        // CDF for uniform is just i/n
        #[allow(clippy::cast_precision_loss)] // Safe for reasonable category counts
        let cdf: Vec<f64> = (1..=n).map(|i| i as f64 / n as f64).collect();

        Ok(Self { probs, cdf, log_probs })
    }

    /// Get the number of categories.
    #[must_use]
    #[inline]
    pub const fn num_categories(&self) -> usize {
        self.probs.len()
    }

    /// Get the probability of category k.
    #[must_use]
    #[inline]
    pub fn prob(&self, k: usize) -> Option<f64> {
        self.probs.get(k).copied()
    }

    /// Get all probabilities.
    #[must_use]
    #[inline]
    pub fn probs(&self) -> &[f64] {
        &self.probs
    }
}

impl Distribution for Categorical {
    #[inline]
    fn sample(&self, rng: &mut fastrand::Rng) -> f64 {
        let u = rng.f64();

        // Binary search for efficiency with many categories
        // Find the first CDF value > u
        match self.cdf.binary_search_by(|&cdf_val| {
            if cdf_val <= u {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Greater
            }
        }) {
            #[allow(clippy::cast_precision_loss)] // Category indices fit in f64 mantissa
            Ok(i) | Err(i) => i as f64, // Insert position is the category
        }
    }

    #[inline]
    fn log_prob(&self, value: f64) -> f64 {
        // Check if value is a valid integer index
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let k = value as usize;
        #[allow(clippy::cast_precision_loss)] // Category indices fit in f64 mantissa
        if (value - k as f64).abs() < f64::EPSILON {
            self.log_probs.get(k).copied().unwrap_or(f64::NEG_INFINITY)
        } else {
            f64::NEG_INFINITY
        }
    }

    #[inline]
    fn dist_info(&self) -> DistributionInfo {
        // CRITICAL OPTIMIZATION: Store only count, not full probability vector
        // This eliminates potentially large Vec cloning overhead for high-dimensional categorical
        DistributionInfo::new(
            "Categorical",
            [self.probs.len() as f64, 0.0, 0.0, 0.0],
            1,
            Some(type_ids::CATEGORICAL),
        )
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "Categorical"
    }
}

impl crate::distributions::DiscreteDistribution for Bernoulli {
    #[inline]
    fn support(&self) -> Vec<f64> {
        vec![0.0, 1.0]
    }

    #[inline]
    fn support_size(&self) -> usize {
        2
    }

    #[inline]
    fn has_tractable_support(&self) -> bool {
        true // Always tractable with only 2 values
    }
}

impl crate::distributions::DiscreteDistribution for Categorical {
    #[inline]
    fn support(&self) -> Vec<f64> {
        #[allow(clippy::cast_precision_loss)] // Safe for reasonable category counts
        (0..self.num_categories()).map(|i| i as f64).collect()
    }

    #[inline]
    fn support_size(&self) -> usize {
        self.num_categories()
    }

    #[inline]
    fn has_tractable_support(&self) -> bool {
        self.num_categories() <= 10
    }
}

/// Binomial distribution.
///
/// Models the number of successes in n independent Bernoulli trials,
/// each with probability p of success.
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::{Binomial, Distribution};
/// use aleator_core::sampling::new_rng;
///
/// // 10 coin flips with p=0.5
/// let binomial = Binomial::new(10, 0.5);
/// let mut rng = new_rng();
/// let successes = binomial.sample(&mut rng);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Binomial {
    /// Number of trials
    n: u32,
    /// Probability of success in each trial
    p: f64,
    /// Precomputed log(p) for efficiency
    log_p: f64,
    /// Precomputed log(1-p) for efficiency
    log_1_minus_p: f64,
}

impl Binomial {
    /// Create a new binomial distribution.
    ///
    /// # Panics
    ///
    /// Panics if `p` is not in [0, 1].
    #[must_use]
    #[allow(clippy::panic, clippy::expect_used)]
    pub fn new(n: u32, p: f64) -> Self {
        Self::try_new(n, p).expect("Invalid Binomial distribution parameters")
    }

    /// Try to create a new binomial distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if `p` is not in [0, 1].
    pub fn try_new(n: u32, p: f64) -> Result<Self, DistributionError> {
        if !(0.0..=1.0).contains(&p) {
            return Err(DistributionError::InvalidParameter(format!(
                "Probability must be in [0, 1], got {p}"
            )));
        }

        let log_p = if p > 0.0 { p.ln() } else { f64::NEG_INFINITY };
        let log_1_minus_p = if p < 1.0 { (1.0 - p).ln() } else { f64::NEG_INFINITY };

        Ok(Self {
            n,
            p,
            log_p,
            log_1_minus_p,
        })
    }

    /// Get the number of trials.
    #[must_use]
    #[inline]
    pub const fn n(&self) -> u32 {
        self.n
    }

    /// Get the probability of success.
    #[must_use]
    #[inline]
    pub const fn p(&self) -> f64 {
        self.p
    }
}

impl Distribution for Binomial {
    #[inline]
    fn sample(&self, rng: &mut fastrand::Rng) -> f64 {
        // For small n, use direct sampling
        if self.n <= 30 {
            let mut successes = 0u32;
            for _ in 0..self.n {
                if rng.f64() < self.p {
                    successes += 1;
                }
            }
            f64::from(successes)
        } else {
            // For large n, use normal approximation (when np and n(1-p) are both > 5)
            let np = f64::from(self.n) * self.p;
            let nq = f64::from(self.n) * (1.0 - self.p);

            if np > 5.0 && nq > 5.0 {
                // Normal approximation with continuity correction
                let mean = np;
                let std = (np * (1.0 - self.p)).sqrt();
                let normal = crate::sampling::rng::ziggurat_normal(rng);
                std.mul_add(normal, mean).round().clamp(0.0, f64::from(self.n))
            } else {
                // Fall back to direct sampling
                let mut successes = 0u32;
                for _ in 0..self.n {
                    if rng.f64() < self.p {
                        successes += 1;
                    }
                }
                f64::from(successes)
            }
        }
    }

    #[inline]
    fn log_prob(&self, value: f64) -> f64 {
        let k = value.round() as u32;
        if value < 0.0 || k > self.n || (value - f64::from(k)).abs() > f64::EPSILON {
            return f64::NEG_INFINITY;
        }

        // log(n choose k) + k*log(p) + (n-k)*log(1-p)
        // Using log_gamma: log(n choose k) = log_gamma(n+1) - log_gamma(k+1) - log_gamma(n-k+1)
        let log_binomial_coeff =
            log_gamma(f64::from(self.n + 1)) - log_gamma(f64::from(k + 1)) - log_gamma(f64::from(self.n - k + 1));
        f64::from(self.n - k).mul_add(self.log_1_minus_p, f64::from(k).mul_add(self.log_p, log_binomial_coeff))
    }

    #[inline]
    fn dist_info(&self) -> DistributionInfo {
        DistributionInfo::new("Binomial", [f64::from(self.n), self.p, 0.0, 0.0], 2, None)
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "Binomial"
    }
}

/// Geometric distribution.
///
/// Models the number of failures before the first success in a sequence
/// of independent Bernoulli trials with probability p of success.
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::{Geometric, Distribution};
/// use aleator_core::sampling::new_rng;
///
/// // Number of failures before first success with p=0.3
/// let geometric = Geometric::new(0.3);
/// let mut rng = new_rng();
/// let failures = geometric.sample(&mut rng);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Geometric {
    /// Probability of success
    p: f64,
    /// Precomputed log(p) for efficiency
    log_p: f64,
    /// Precomputed log(1-p) for efficiency
    log_1_minus_p: f64,
}

impl Geometric {
    /// Create a new geometric distribution.
    ///
    /// # Panics
    ///
    /// Panics if `p` is not in (0, 1].
    #[must_use]
    #[allow(clippy::panic, clippy::expect_used)]
    pub fn new(p: f64) -> Self {
        Self::try_new(p).expect("Invalid Geometric distribution parameters")
    }

    /// Try to create a new geometric distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if `p` is not in (0, 1].
    pub fn try_new(p: f64) -> Result<Self, DistributionError> {
        if p <= 0.0 || p > 1.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Probability must be in (0, 1], got {p}"
            )));
        }

        let log_p = p.ln();
        let log_1_minus_p = if p < 1.0 { (1.0 - p).ln() } else { f64::NEG_INFINITY };

        Ok(Self {
            p,
            log_p,
            log_1_minus_p,
        })
    }

    /// Get the probability of success.
    #[must_use]
    #[inline]
    pub const fn p(&self) -> f64 {
        self.p
    }
}

impl Distribution for Geometric {
    #[inline]
    fn sample(&self, rng: &mut fastrand::Rng) -> f64 {
        // Use inverse CDF method
        let u = rng.f64();
        if self.p >= 1.0 {
            0.0
        } else {
            (u.ln() / self.log_1_minus_p).floor()
        }
    }

    #[inline]
    fn log_prob(&self, value: f64) -> f64 {
        if value < 0.0 || value.fract() != 0.0 {
            return f64::NEG_INFINITY;
        }
        // log(p * (1-p)^k)
        value.mul_add(self.log_1_minus_p, self.log_p)
    }

    #[inline]
    fn dist_info(&self) -> DistributionInfo {
        DistributionInfo::new("Geometric", [self.p, 0.0, 0.0, 0.0], 1, None)
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "Geometric"
    }
}

/// Discrete uniform distribution.
///
/// Generates integers uniformly in the range [min, max] (inclusive).
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::{DiscreteUniform, Distribution};
/// use aleator_core::sampling::new_rng;
///
/// // Roll a six-sided die
/// let die = DiscreteUniform::new(1, 6);
/// let mut rng = new_rng();
/// let roll = die.sample(&mut rng);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiscreteUniform {
    /// Minimum value (inclusive)
    min: i32,
    /// Maximum value (inclusive)
    max: i32,
    /// Number of possible values
    n_values: u32,
    /// Precomputed log probability
    log_prob_val: f64,
}

impl DiscreteUniform {
    /// Create a new discrete uniform distribution.
    ///
    /// # Panics
    ///
    /// Panics if `min > max`.
    #[must_use]
    #[allow(clippy::panic, clippy::expect_used)]
    pub fn new(min: i32, max: i32) -> Self {
        Self::try_new(min, max).expect("Invalid DiscreteUniform distribution parameters")
    }

    /// Try to create a new discrete uniform distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if `min > max`.
    pub fn try_new(min: i32, max: i32) -> Result<Self, DistributionError> {
        if min > max {
            return Err(DistributionError::InvalidParameter(format!(
                "Min must be <= max, got min={min}, max={max}"
            )));
        }

        let n_values = (max - min + 1) as u32;
        let log_prob_val = -f64::from(n_values).ln();

        Ok(Self {
            min,
            max,
            n_values,
            log_prob_val,
        })
    }

    /// Get the minimum value.
    #[must_use]
    #[inline]
    pub const fn min(&self) -> i32 {
        self.min
    }

    /// Get the maximum value.
    #[must_use]
    #[inline]
    pub const fn max(&self) -> i32 {
        self.max
    }
}

impl Distribution for DiscreteUniform {
    #[inline]
    fn sample(&self, rng: &mut fastrand::Rng) -> f64 {
        f64::from(self.min + rng.u32(0..self.n_values) as i32)
    }

    #[inline]
    fn log_prob(&self, value: f64) -> f64 {
        let val = value.round() as i32;
        if value.fract().abs() > f64::EPSILON || val < self.min || val > self.max {
            f64::NEG_INFINITY
        } else {
            self.log_prob_val
        }
    }

    #[inline]
    fn dist_info(&self) -> DistributionInfo {
        DistributionInfo::new(
            "DiscreteUniform",
            [f64::from(self.min), f64::from(self.max), 0.0, 0.0],
            2,
            None,
        )
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "DiscreteUniform"
    }
}

impl crate::distributions::DiscreteDistribution for DiscreteUniform {
    fn support(&self) -> Vec<f64> {
        (self.min..=self.max).map(f64::from).collect()
    }
}

/// Negative Binomial distribution.
///
/// Models the number of failures before the r-th success in a sequence
/// of independent Bernoulli trials with probability p of success.
/// This is the Gamma-Poisson mixture representation.
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::{NegativeBinomial, Distribution};
/// use aleator_core::sampling::new_rng;
///
/// // Number of failures before 5th success with p=0.3
/// let nb = NegativeBinomial::new(5.0, 0.3);
/// let mut rng = new_rng();
/// let failures = nb.sample(&mut rng);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NegativeBinomial {
    /// Number of successes required (r parameter)
    r: f64,
    /// Probability of success in each trial
    p: f64,
    /// Precomputed log(p) for efficiency
    log_p: f64,
    /// Precomputed log(1-p) for efficiency
    log_1_minus_p: f64,
}

impl NegativeBinomial {
    /// Create a new negative binomial distribution.
    ///
    /// # Panics
    ///
    /// Panics if `r <= 0` or `p` is not in (0, 1).
    #[must_use]
    #[allow(clippy::panic, clippy::expect_used)]
    pub fn new(r: f64, p: f64) -> Self {
        Self::try_new(r, p).expect("Invalid NegativeBinomial distribution parameters")
    }

    /// Try to create a new negative binomial distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if `r <= 0` or `p` is not in (0, 1).
    pub fn try_new(r: f64, p: f64) -> Result<Self, DistributionError> {
        if r <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Number of successes r must be positive, got {r}"
            )));
        }
        if p <= 0.0 || p >= 1.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Probability must be in (0, 1), got {p}"
            )));
        }

        let log_p = p.ln();
        let log_1_minus_p = (1.0 - p).ln();

        Ok(Self {
            r,
            p,
            log_p,
            log_1_minus_p,
        })
    }

    /// Get the number of successes required.
    #[must_use]
    #[inline]
    pub const fn r(&self) -> f64 {
        self.r
    }

    /// Get the probability of success.
    #[must_use]
    #[inline]
    pub const fn p(&self) -> f64 {
        self.p
    }
}

impl Distribution for NegativeBinomial {
    #[inline]
    fn sample(&self, rng: &mut fastrand::Rng) -> f64 {
        // Use Gamma-Poisson mixture:
        // Sample lambda ~ Gamma(r, p/(1-p))
        // Then sample k ~ Poisson(lambda)
        let rate = self.p / (1.0 - self.p);
        let lambda = crate::sampling::gamma_with_rng(self.r, 1.0 / rate, rng);

        // Sample from Poisson(lambda) - use thread-local RNG for now
        // TODO: Consider adding poisson_with_rng to avoid thread-local access
        crate::sampling::rng::poisson(lambda) as f64
    }

    #[inline]
    fn log_prob(&self, value: f64) -> f64 {
        if value < 0.0 || value.fract() != 0.0 {
            return f64::NEG_INFINITY;
        }

        let k = value;
        // log PMF: log(C(k+r-1, k)) + r*log(p) + k*log(1-p)
        // where C(n,k) is binomial coefficient
        use crate::math::log_gamma;
        let log_binom = log_gamma(k + self.r) - log_gamma(k + 1.0) - log_gamma(self.r);
        k.mul_add(self.log_1_minus_p, self.r.mul_add(self.log_p, log_binom))
    }

    #[inline]
    fn dist_info(&self) -> DistributionInfo {
        DistributionInfo::new("NegativeBinomial", [self.r, self.p, 0.0, 0.0], 2, None)
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "NegativeBinomial"
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
mod tests {
    use super::*;
    use crate::sampling::new_rng;

    #[test]
    fn test_bernoulli_fair() {
        let dist = Bernoulli::fair();
        assert!((dist.p() - 0.5).abs() < f64::EPSILON);

        let mut rng = new_rng();
        let mut successes = 0;
        let n = 10000;

        for _ in 0..n {
            if (dist.sample(&mut rng) - 1.0).abs() < f64::EPSILON {
                successes += 1;
            }
        }

        // Should be approximately 50%
        let rate = f64::from(successes) / f64::from(n);
        assert!((rate - 0.5).abs() < 0.02);
    }

    #[test]
    fn test_bernoulli_extreme() {
        let always = Bernoulli::always();
        let never = Bernoulli::never();
        let mut rng = new_rng();

        // Always should always return 1
        for _ in 0..100 {
            assert!((always.sample(&mut rng) - 1.0).abs() < f64::EPSILON);
        }

        // Never should always return 0
        for _ in 0..100 {
            assert!((never.sample(&mut rng) - 0.0).abs() < f64::EPSILON);
        }
    }

    #[test]
    fn test_bernoulli_log_prob() {
        let dist = Bernoulli::new(0.7);

        // Log prob of success
        let log_p_1 = dist.log_prob(1.0);
        assert!((log_p_1 - 0.7_f64.ln()).abs() < 1e-10);

        // Log prob of failure
        let log_p_0 = dist.log_prob(0.0);
        assert!((log_p_0 - 0.3_f64.ln()).abs() < 1e-10);

        // Invalid values
        assert!((dist.log_prob(0.5)).is_infinite() && (dist.log_prob(0.5)).is_sign_negative());
        assert!((dist.log_prob(2.0)).is_infinite() && (dist.log_prob(2.0)).is_sign_negative());
    }

    #[test]
    fn test_categorical_uniform() {
        let dist = Categorical::uniform(6);
        assert!(dist.num_categories() == 6);

        // All probabilities should be 1/6
        for i in 0..6 {
            assert!((dist.prob(i).expect("prob should exist for valid index") - 1.0 / 6.0).abs() < 1e-10);
        }

        let mut rng = new_rng();
        let mut counts = vec![0; 6];
        let n = 60000;

        for _ in 0..n {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let k = dist.sample(&mut rng) as usize;
            counts[k] += 1;
        }

        // Each category should get approximately 1/6 of samples
        for count in counts {
            let rate = f64::from(count) / f64::from(n);
            assert!((rate - 1.0 / 6.0).abs() < 0.01);
        }
    }

    #[test]
    fn test_categorical_weighted() {
        // Weights don't need to sum to 1
        let dist = Categorical::new(&[1.0, 2.0, 3.0, 4.0]);
        assert!(dist.num_categories() == 4);

        // Check normalized probabilities
        assert!((dist.prob(0).expect("prob should exist for index 0") - 0.1).abs() < 1e-10);
        assert!((dist.prob(1).expect("prob should exist for index 1") - 0.2).abs() < 1e-10);
        assert!((dist.prob(2).expect("prob should exist for index 2") - 0.3).abs() < 1e-10);
        assert!((dist.prob(3).expect("prob should exist for index 3") - 0.4).abs() < 1e-10);
    }

    #[test]
    fn test_categorical_log_prob() {
        let dist = Categorical::new(&[0.1, 0.3, 0.6]);

        // Valid categories
        assert!((dist.log_prob(0.0) - 0.1_f64.ln()).abs() < 1e-10);
        assert!((dist.log_prob(1.0) - 0.3_f64.ln()).abs() < 1e-10);
        assert!((dist.log_prob(2.0) - 0.6_f64.ln()).abs() < 1e-10);

        // Invalid categories
        assert!((dist.log_prob(3.0)).is_infinite() && (dist.log_prob(3.0)).is_sign_negative());
        assert!((dist.log_prob(-1.0)).is_infinite() && (dist.log_prob(-1.0)).is_sign_negative());
        assert!((dist.log_prob(0.5)).is_infinite() && (dist.log_prob(0.5)).is_sign_negative());
    }

    #[test]
    #[should_panic(expected = "Probability must be in [0, 1]")]
    fn test_bernoulli_invalid_p() {
        let _ = Bernoulli::new(1.5);
    }

    #[test]
    #[should_panic(expected = "Weights cannot be empty")]
    fn test_categorical_empty() {
        let _ = Categorical::new(&[]);
    }

    #[test]
    #[should_panic(expected = "Weights must sum to positive value")]
    fn test_categorical_all_zero() {
        let _ = Categorical::new(&[0.0, 0.0, 0.0]);
    }

    #[test]
    #[should_panic(expected = "Number of categories must be positive")]
    fn test_categorical_uniform_zero() {
        let _ = Categorical::uniform(0);
    }
}
