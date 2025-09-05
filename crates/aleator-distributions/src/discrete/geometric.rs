#![allow(clippy::arithmetic_side_effects)]

use crate::{Distribution, DistributionError, DistributionInfo, DistributionParams, type_ids};

/// Geometric distribution.
///
/// Models the number of failures before the first success in a sequence
/// of independent Bernoulli trials with probability p of success.
///
/// # Examples
///
/// ```rust
/// use aleator_distributions::{Geometric, Distribution};
/// use aleator_distributions::sampling::new_rng;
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

#[derive(Clone, Copy)]
pub struct GeometricParams {
    pub p: f64,
}

impl DistributionParams for GeometricParams {
    fn to_array(&self) -> [f64; 4] {
        [self.p, 0.0, 0.0, 0.0]
    }

    fn from_array(arr: [f64; 4]) -> Self {
        Self { p: arr[0] }
    }
}

impl GeometricParams {
    /// Try to create new distribution parameters.
    ///
    /// # Errors
    ///
    /// Returns an error if `p` is not in the range (0, 1].
    pub fn try_new(p: f64) -> Result<Self, DistributionError> {
        if p <= 0.0 || p > 1.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Probability must be in (0, 1], got {p}"
            )));
        }
        Ok(Self { p })
    }
}

impl Distribution for Geometric {
    type Value = f64;
    type Params = GeometricParams;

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
    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        let parameters = GeometricParams::try_new(self.p)?;
        Ok(DistributionInfo {
            type_name: "Geometric",
            parameters,
            type_id: Some(type_ids::GEOMETRIC),
        })
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "Geometric"
    }
}
