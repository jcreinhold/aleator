use super::ChiSquare;
use crate::{Distribution, DistributionError, DistributionInfo, DistributionParams, type_ids};
use aleator_math::log_gamma;

/// F-distribution.
///
/// The F-distribution arises in the testing of whether two observed samples
/// have the same variance. It's the ratio of two chi-square distributions.
///
/// # Examples
///
/// ```rust
/// use aleator_distributions::{FDistribution, Distribution};
/// use aleator_distributions::sampling::new_rng;
///
/// let f_dist = FDistribution::new(5.0, 10.0);
///
/// let mut rng = new_rng();
/// let sample = f_dist.sample(&mut rng);
/// println!("F-distribution sample: {}", sample);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FDistribution {
    /// Degrees of freedom for numerator
    df1: f64,
    /// Degrees of freedom for denominator
    df2: f64,
    /// Internal chi-square distributions for efficient sampling
    chi2_1: ChiSquare,
    chi2_2: ChiSquare,
    /// Precomputed log normalization constant
    log_norm: f64,
}

impl FDistribution {
    /// Create a new F-distribution.
    ///
    /// # Panics
    ///
    /// Panics if `df1 <= 0` or `df2 <= 0`.
    #[must_use]
    #[allow(clippy::panic, clippy::expect_used)]
    pub fn new(df1: f64, df2: f64) -> Self {
        Self::try_new(df1, df2).expect("Invalid FDistribution parameters")
    }

    /// Try to create a new F-distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if `df1 <= 0` or `df2 <= 0`.
    pub fn try_new(df1: f64, df2: f64) -> Result<Self, DistributionError> {
        if df1 <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "df1 must be positive, got {df1}"
            )));
        }
        if df2 <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "df2 must be positive, got {df2}"
            )));
        }

        // Create chi-square distributions for sampling
        let chi2_1 = ChiSquare::new(df1 as u32);
        let chi2_2 = ChiSquare::new(df2 as u32);

        // Precompute log normalization constant
        let log_norm = 0.5f64.mul_add(df1.mul_add(df1.ln(), df2 * df2.ln()), log_gamma(0.5 * (df1 + df2)))
            - log_gamma(0.5 * df1)
            - log_gamma(0.5 * df2);

        Ok(Self {
            df1,
            df2,
            chi2_1,
            chi2_2,
            log_norm,
        })
    }

    /// Get the first degrees of freedom parameter.
    #[must_use]
    #[inline]
    pub const fn df1(&self) -> f64 {
        self.df1
    }

    /// Get the second degrees of freedom parameter.
    #[must_use]
    #[inline]
    pub const fn df2(&self) -> f64 {
        self.df2
    }
}

#[derive(Clone, Copy)]
pub struct FDistributionParams {
    pub df1: f64,
    pub df2: f64,
}

impl DistributionParams for FDistributionParams {
    fn to_array(&self) -> [f64; 4] {
        [self.df1, self.df2, 0.0, 0.0]
    }

    fn from_array(arr: [f64; 4]) -> Self {
        Self {
            df1: arr[0],
            df2: arr[1],
        }
    }
}

impl FDistributionParams {
    /// Try to create new distribution parameters.
    ///
    /// # Errors
    ///
    /// Returns an error if `df1 <= 0` or `df2 <= 0`.
    pub fn try_new(df1: f64, df2: f64) -> Result<Self, DistributionError> {
        if df1 <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "df1 must be positive, got {df1}"
            )));
        }
        if df2 <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "df2 must be positive, got {df2}"
            )));
        }
        Ok(Self { df1, df2 })
    }
}

impl Distribution for FDistribution {
    type Value = f64;
    type Params = FDistributionParams;

    #[inline]
    fn sample(&self, rng: &mut fastrand::Rng) -> f64 {
        // F ~ (chi2_1/df1) / (chi2_2/df2)
        let x1 = self.chi2_1.sample(rng) / self.df1;
        let x2 = self.chi2_2.sample(rng) / self.df2;
        x1 / x2
    }

    #[inline]
    fn log_prob(&self, value: f64) -> f64 {
        if value <= 0.0 {
            return f64::NEG_INFINITY;
        }
        // log PDF computation
        (0.5 * (self.df1 + self.df2)).mul_add(
            -(self.df1 * value / self.df2).ln_1p(),
            (0.5 * (self.df1 - 2.0)).mul_add(value.ln(), self.log_norm),
        )
    }

    #[inline]
    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        let parameters = FDistributionParams::try_new(self.df1, self.df2)?;
        Ok(DistributionInfo {
            type_name: "FDistribution",
            parameters,
            type_id: Some(type_ids::F_DISTRIBUTION),
        })
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "FDistribution"
    }
}
