use super::Gamma;
use crate::{Distribution, DistributionError, DistributionInfo, DistributionParams};

/// Chi-square distribution.
///
/// The chi-square distribution is a special case of the gamma distribution
/// with shape = df/2 and rate = 1/2, where df is the degrees of freedom.
/// It arises naturally in hypothesis testing and confidence intervals.
///
/// # Examples
///
/// ```rust
/// use aleator_distributions::{ChiSquare, Distribution};
/// use aleator_distributions::sampling::new_rng;
///
/// let chi2 = ChiSquare::new(5);
///
/// let mut rng = new_rng();
/// let sample = chi2.sample(&mut rng);
/// println!("Chi-square sample: {}", sample);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChiSquare {
    /// Degrees of freedom (must be positive)
    df: u32,
    /// Internal gamma distribution for efficient sampling
    gamma: Gamma,
}

impl ChiSquare {
    /// Create a new chi-square distribution with given degrees of freedom.
    ///
    /// # Panics
    ///
    /// Panics if `df == 0`.
    #[must_use]
    #[allow(clippy::panic, clippy::expect_used)]
    pub fn new(df: u32) -> Self {
        Self::try_new(df).expect("Invalid ChiSquare distribution parameters")
    }

    /// Try to create a new chi-square distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if `df == 0`.
    pub fn try_new(df: u32) -> Result<Self, DistributionError> {
        if df == 0 {
            return Err(DistributionError::InvalidParameter(
                "Degrees of freedom must be positive".to_string(),
            ));
        }
        // Chi-square(df) = Gamma(df/2, 1/2)
        let gamma = Gamma::try_new(f64::from(df) / 2.0, 0.5)?;
        Ok(Self { df, gamma })
    }

    /// Get the degrees of freedom.
    #[must_use]
    #[inline]
    pub const fn df(&self) -> u32 {
        self.df
    }
}

#[derive(Clone, Copy)]
pub struct ChiSquareParams {
    pub df: u32,
}

impl DistributionParams for ChiSquareParams {
    fn to_array(&self) -> [f64; 4] {
        [f64::from(self.df), 0.0, 0.0, 0.0]
    }

    fn from_array(arr: [f64; 4]) -> Self {
        Self { df: arr[0] as u32 }
    }
}

impl ChiSquareParams {
    /// Try to create a new chi-square distribution parameters.
    ///
    /// # Errors
    ///
    /// Returns an error if `df == 0`.
    pub fn try_new(df: u32) -> Result<Self, DistributionError> {
        if df == 0 {
            return Err(DistributionError::InvalidParameter(
                "Degrees of freedom must be positive".to_string(),
            ));
        }
        Ok(Self { df })
    }
}

impl Distribution for ChiSquare {
    type Value = f64;
    type Params = ChiSquareParams;

    #[inline]
    fn sample(&self, rng: &mut fastrand::Rng) -> f64 {
        self.gamma.sample(rng)
    }

    #[inline]
    fn log_prob(&self, value: f64) -> f64 {
        self.gamma.log_prob(value)
    }

    #[inline]
    fn dist_info(&self) -> Result<DistributionInfo<ChiSquareParams>, DistributionError> {
        let parameters = ChiSquareParams::try_new(self.df)?;
        Ok(DistributionInfo {
            type_name: "ChiSquare",
            parameters,
            type_id: None,
        })
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "ChiSquare"
    }
}
