#![allow(clippy::arithmetic_side_effects)]

use crate::{Distribution, DistributionError, DistributionInfo, DistributionParams, type_ids};
use aleator_math::log_gamma;

/// Binomial distribution.
///
/// Models the number of successes in n independent Bernoulli trials,
/// each with probability p of success.
///
/// # Examples
///
/// ```rust
/// use aleator_distributions::{Binomial, Distribution};
/// use aleator_distributions::sampling::new_rng;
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

#[derive(Clone, Copy)]
pub struct BinomialParams {
    pub n: u32,
    pub p: f64,
}

impl DistributionParams for BinomialParams {
    fn to_array(&self) -> [f64; 4] {
        [f64::from(self.n), self.p, 0.0, 0.0]
    }

    fn from_array(arr: [f64; 4]) -> Self {
        Self {
            n: arr[0] as u32,
            p: arr[1],
        }
    }
}

impl BinomialParams {
    /// Try to create new distribution parameters.
    ///
    /// # Errors
    ///
    /// Returns an error if `n == 0` or `p` is not in the range [0, 1].
    pub fn try_new(n: u32, p: f64) -> Result<Self, DistributionError> {
        if !(0.0..=1.0).contains(&p) {
            return Err(DistributionError::InvalidParameter(format!(
                "Probability must be in [0, 1], got {p}"
            )));
        }
        Ok(Self { n, p })
    }
}

impl Distribution for Binomial {
    type Value = f64;
    type Params = BinomialParams;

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
    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        let parameters = BinomialParams::try_new(self.n, self.p)?;
        Ok(DistributionInfo {
            type_name: "Binomial",
            parameters,
            type_id: Some(type_ids::BINOMIAL),
        })
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "Binomial"
    }
}
