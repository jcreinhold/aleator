use crate::{Distribution, DistributionError, DistributionInfo, DistributionParams, type_ids};

/// Uniform distribution over [min, max).
///
/// Every value in the range has equal probability.
///
/// # Examples
///
/// ```rust
/// use aleator_distributions::{Uniform, Distribution};
/// use aleator_distributions::sampling::new_rng;
///
/// let uniform = Uniform::new(0.0, 1.0);
/// let mut rng = new_rng();
/// let sample = uniform.sample(&mut rng);
/// assert!((0.0..1.0).contains(&sample));
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Uniform {
    min: f64,
    max: f64,
    /// Precomputed width for efficiency
    width: f64,
    /// Precomputed -log(width) for `log_prob`
    neg_log_width: f64,
}

impl Uniform {
    /// Create a new uniform distribution.
    ///
    /// # Panics
    ///
    /// Panics if `min >= max`.
    #[must_use]
    #[allow(clippy::panic, clippy::expect_used)]
    pub fn new(min: f64, max: f64) -> Self {
        Self::try_new(min, max).expect("Invalid Uniform distribution parameters")
    }

    /// Try to create a new uniform distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if `min >= max`.
    pub fn try_new(min: f64, max: f64) -> Result<Self, DistributionError> {
        if min >= max {
            return Err(DistributionError::InvalidParameter(format!(
                "min must be less than max, got [{min}, {max})"
            )));
        }
        let width = max - min;
        Ok(Self {
            min,
            max,
            width,
            neg_log_width: -(width.ln()),
        })
    }

    /// Standard uniform distribution over [0, 1).
    #[must_use]
    pub const fn standard() -> Self {
        Self {
            min: 0.0,
            max: 1.0,
            width: 1.0,
            neg_log_width: 0.0, // -ln(1) = 0
        }
    }

    /// Get the minimum parameter.
    #[must_use]
    #[inline]
    pub const fn min(&self) -> f64 {
        self.min
    }

    /// Get the maximum parameter.
    #[must_use]
    #[inline]
    pub const fn max(&self) -> f64 {
        self.max
    }
}

#[derive(Clone, Copy)]
pub struct UniformParams {
    pub min: f64,
    pub max: f64,
}

impl DistributionParams for UniformParams {
    fn to_array(&self) -> [f64; 4] {
        [self.min, self.max, 0.0, 0.0]
    }

    fn from_array(arr: [f64; 4]) -> Self {
        Self {
            min: arr[0],
            max: arr[1],
        }
    }
}

impl UniformParams {
    /// Try to create new distribution parameters.
    ///
    /// # Errors
    ///
    /// Returns an error if `min >= max`.
    pub fn try_new(min: f64, max: f64) -> Result<Self, DistributionError> {
        if min >= max {
            return Err(DistributionError::InvalidParameter(format!(
                "min must be less than max, got [{min}, {max})"
            )));
        }
        Ok(Self { min, max })
    }
}

impl Distribution for Uniform {
    type Value = f64;
    type Params = UniformParams;

    #[inline]
    fn sample(&self, rng: &mut fastrand::Rng) -> f64 {
        // Direct transformation: min + width * U(0,1)
        let u = rng.f64();
        u.mul_add(self.width, self.min)
    }

    #[inline]
    fn log_prob(&self, value: f64) -> f64 {
        if value >= self.min && value < self.max {
            self.neg_log_width
        } else {
            f64::NEG_INFINITY
        }
    }

    #[inline]
    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        let parameters = UniformParams::try_new(self.min, self.max)?;
        Ok(DistributionInfo {
            type_name: "Uniform",
            parameters,
            type_id: Some(type_ids::UNIFORM),
        })
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "Uniform"
    }
}
