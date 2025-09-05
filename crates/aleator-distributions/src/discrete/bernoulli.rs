#![allow(clippy::arithmetic_side_effects)]

use crate::{Distribution, DistributionError, DistributionInfo, DistributionParams, type_ids};

/// Bernoulli distribution (coin flip).
///
/// Models binary outcomes with probability `p` of success.
/// Returns 1.0 for success and 0.0 for failure.
///
/// # Examples
///
/// ```rust
/// use aleator_distributions::{Bernoulli, Distribution};
/// use aleator_distributions::sampling::new_rng;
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

#[derive(Clone, Copy)]
pub struct BernoulliParams {
    pub p: f64,
}

impl DistributionParams for BernoulliParams {
    fn to_array(&self) -> [f64; 4] {
        [self.p, 0.0, 0.0, 0.0]
    }

    fn from_array(arr: [f64; 4]) -> Self {
        Self { p: arr[0] }
    }
}

impl BernoulliParams {
    /// Try to create new distribution parameters.
    ///
    /// # Errors
    ///
    /// Returns an error if `p` is not in the range [0, 1].
    pub fn try_new(p: f64) -> Result<Self, DistributionError> {
        if !(0.0..=1.0).contains(&p) {
            return Err(DistributionError::InvalidParameter(format!(
                "Probability must be in [0, 1], got {p}"
            )));
        }
        Ok(Self { p })
    }
}

impl Distribution for Bernoulli {
    type Value = f64;
    type Params = BernoulliParams;

    #[inline]
    fn sample(&self, rng: &mut fastrand::Rng) -> f64 {
        // More efficient than generating a uniform and comparing
        // Uses the fact that fastrand generates integers uniformly
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let threshold = (self.p * 18_446_744_073_709_551_616.0) as u64;
        if rng.u64(..) < threshold { 1.0 } else { 0.0 }
    }

    #[inline]
    fn log_prob(&self, value: f64) -> f64 {
        if (value - 1.0).abs() < f64::EPSILON {
            self.log_p
        } else if value.abs() < f64::EPSILON {
            self.log_1_minus_p
        } else {
            f64::NEG_INFINITY
        }
    }

    #[inline]
    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        let parameters = BernoulliParams::try_new(self.p)?;
        Ok(DistributionInfo {
            type_name: "Bernoulli",
            parameters,
            type_id: Some(type_ids::BERNOULLI),
        })
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "Bernoulli"
    }
}

impl crate::traits::DiscreteDistribution for Bernoulli {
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
