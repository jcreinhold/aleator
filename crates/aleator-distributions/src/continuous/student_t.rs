use crate::{Distribution, DistributionError, DistributionInfo, DistributionParams, type_ids};
use aleator_math::log_gamma;
use core::f64::consts::PI;

/// Student's t-distribution.
///
/// The Student's t-distribution arises when estimating the mean of a normally
/// distributed population with unknown variance. It has heavier tails than
/// the normal distribution, making it robust to outliers.
///
/// # Examples
///
/// ```rust
/// use aleator_distributions::{StudentT, Distribution};
/// use aleator_distributions::sampling::new_rng;
///
/// let t_dist = StudentT::new(10.0);
///
/// let mut rng = new_rng();
/// let sample = t_dist.sample(&mut rng);
/// println!("Student's t sample: {}", sample);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StudentT {
    /// Degrees of freedom (must be positive)
    df: f64,
    /// Precomputed log normalization constant for efficiency
    log_norm: f64,
}

impl StudentT {
    /// Create a new Student's t-distribution with given degrees of freedom.
    ///
    /// # Panics
    ///
    /// Panics if `df <= 0`.
    #[must_use]
    #[allow(clippy::panic, clippy::expect_used)]
    pub fn new(df: f64) -> Self {
        Self::try_new(df).expect("Invalid StudentT distribution parameters")
    }

    /// Try to create a new Student's t-distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if `df <= 0`.
    pub fn try_new(df: f64) -> Result<Self, DistributionError> {
        if df <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Degrees of freedom must be positive, got {df}"
            )));
        }

        // Precompute log normalization constant: log(Gamma((df + 1)/2) / (sqrt(df * pi) * Gamma(df/2)))
        let log_norm = 0.5f64.mul_add(-(df * PI).ln(), log_gamma(f64::midpoint(df, 1.0)) - log_gamma(df / 2.0));

        Ok(Self { df, log_norm })
    }

    /// Get the degrees of freedom.
    #[must_use]
    #[inline]
    pub const fn df(&self) -> f64 {
        self.df
    }
}

#[derive(Clone, Copy)]
pub struct StudentTParams {
    pub df: f64,
}

impl DistributionParams for StudentTParams {
    fn to_array(&self) -> [f64; 4] {
        [self.df, 0.0, 0.0, 0.0]
    }

    fn from_array(arr: [f64; 4]) -> Self {
        Self { df: arr[0] }
    }
}

impl StudentTParams {
    /// Try to create new distribution parameters.
    ///
    /// # Errors
    ///
    /// Returns an error if `df <= 0`.
    pub fn try_new(df: f64) -> Result<Self, DistributionError> {
        if df <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Degrees of freedom must be positive, got {df}"
            )));
        }
        Ok(Self { df })
    }
}

impl Distribution for StudentT {
    type Value = f64;
    type Params = StudentTParams;

    #[inline]
    fn sample(&self, rng: &mut fastrand::Rng) -> f64 {
        // Sample using the Normal-Gamma mixture representation:
        // t ~ N(0, 1) / sqrt(chi2(df) / df)
        let normal = crate::sampling::rng::ziggurat_normal(rng);
        let chi2 = crate::sampling::gamma_with_rng(self.df / 2.0, 2.0, rng);
        normal / (chi2 / self.df).sqrt()
    }

    #[inline]
    fn log_prob(&self, value: f64) -> f64 {
        // log PDF: log_norm - ((df + 1) / 2) * log(1 + x^2 / df)
        f64::midpoint(self.df, 1.0).mul_add(-(value * value / self.df).ln_1p(), self.log_norm)
    }

    #[inline]
    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        let parameters = StudentTParams::try_new(self.df)?;
        Ok(DistributionInfo {
            type_name: "StudentT",
            parameters,
            type_id: Some(type_ids::STUDENT_T),
        })
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "StudentT"
    }
}
