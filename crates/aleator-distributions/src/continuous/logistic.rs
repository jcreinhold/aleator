use crate::{Distribution, DistributionError, DistributionInfo, DistributionParams, type_ids};

/// Logistic distribution.
///
/// The logistic distribution is similar to the normal distribution but with
/// heavier tails. It's commonly used in logistic regression and neural networks.
///
/// # Examples
///
/// ```rust
/// use aleator_distributions::{Logistic, Distribution};
/// use aleator_distributions::sampling::new_rng;
///
/// let logistic = Logistic::new(0.0, 1.0);
///
/// let mut rng = new_rng();
/// let sample = logistic.sample(&mut rng);
/// println!("Logistic sample: {}", sample);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Logistic {
    /// Location parameter (mean)
    location: f64,
    /// Scale parameter (must be positive)
    scale: f64,
}

impl Logistic {
    /// Create a new logistic distribution.
    ///
    /// # Panics
    ///
    /// Panics if `scale <= 0`.
    #[must_use]
    #[allow(clippy::panic, clippy::expect_used)]
    pub fn new(location: f64, scale: f64) -> Self {
        Self::try_new(location, scale).expect("Invalid Logistic distribution parameters")
    }

    /// Try to create a new logistic distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if `scale <= 0`.
    pub fn try_new(location: f64, scale: f64) -> Result<Self, DistributionError> {
        if scale <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Scale must be positive, got {scale}"
            )));
        }
        Ok(Self { location, scale })
    }

    /// Get the location parameter.
    #[must_use]
    #[inline]
    pub const fn location(&self) -> f64 {
        self.location
    }

    /// Get the scale parameter.
    #[must_use]
    #[inline]
    pub const fn scale(&self) -> f64 {
        self.scale
    }
}

#[derive(Clone, Copy)]
pub struct LogisticParams {
    pub location: f64,
    pub scale: f64,
}

impl DistributionParams for LogisticParams {
    fn to_array(&self) -> [f64; 4] {
        [self.location, self.scale, 0.0, 0.0]
    }

    fn from_array(arr: [f64; 4]) -> Self {
        Self {
            location: arr[0],
            scale: arr[1],
        }
    }
}

impl LogisticParams {
    /// Try to create new distribution parameters.
    ///
    /// # Errors
    ///
    /// Returns an error if `scale <= 0`.
    pub fn try_new(location: f64, scale: f64) -> Result<Self, DistributionError> {
        if scale <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Scale must be positive, got {scale}"
            )));
        }
        Ok(Self { location, scale })
    }
}

impl Distribution for Logistic {
    type Value = f64;
    type Params = LogisticParams;

    #[inline]
    fn sample(&self, rng: &mut fastrand::Rng) -> f64 {
        // Use inverse CDF method
        let u = rng.f64();
        self.scale.mul_add((u / (1.0 - u)).ln(), self.location)
    }

    #[inline]
    fn log_prob(&self, value: f64) -> f64 {
        // log PDF: -(x - location)/scale - log(scale) - 2*log(1 + exp(-(x - location)/scale))
        let z = (value - self.location) / self.scale;
        2.0f64.mul_add(-(-z).exp().ln_1p(), -z - self.scale.ln())
    }

    #[inline]
    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        let parameters = LogisticParams::try_new(self.location, self.scale)?;
        Ok(DistributionInfo {
            type_name: "Logistic",
            parameters,
            type_id: Some(type_ids::LOGISTIC),
        })
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "Logistic"
    }
}
