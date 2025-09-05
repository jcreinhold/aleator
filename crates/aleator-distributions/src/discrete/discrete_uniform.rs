#![allow(clippy::arithmetic_side_effects)]

use crate::{Distribution, DistributionError, DistributionInfo, DistributionParams, type_ids};

/// Discrete uniform distribution.
///
/// Generates integers uniformly in the range [min, max] (inclusive).
///
/// # Examples
///
/// ```rust
/// use aleator_distributions::{DiscreteUniform, Distribution};
/// use aleator_distributions::sampling::new_rng;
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

#[derive(Clone, Copy)]
pub struct DiscreteUniformParams {
    pub min: i32,
    pub max: i32,
}

impl DistributionParams for DiscreteUniformParams {
    fn to_array(&self) -> [f64; 4] {
        [f64::from(self.min), f64::from(self.max), 0.0, 0.0]
    }

    fn from_array(arr: [f64; 4]) -> Self {
        Self {
            min: arr[0] as i32,
            max: arr[1] as i32,
        }
    }
}

impl DiscreteUniformParams {
    /// Try to create new distribution parameters.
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
        Ok(Self { min, max })
    }
}

impl Distribution for DiscreteUniform {
    type Value = f64;
    type Params = DiscreteUniformParams;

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
    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        let parameters = DiscreteUniformParams::try_new(self.min, self.max)?;
        Ok(DistributionInfo {
            type_name: "DiscreteUniform",
            parameters,
            type_id: Some(type_ids::DISCRETE_UNIFORM),
        })
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "DiscreteUniform"
    }
}

impl crate::traits::DiscreteDistribution for DiscreteUniform {
    fn support(&self) -> Vec<f64> {
        (self.min..=self.max).map(f64::from).collect()
    }
}
