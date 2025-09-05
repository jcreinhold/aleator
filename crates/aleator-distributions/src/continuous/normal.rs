use crate::{Distribution, DistributionError, DistributionInfo, DistributionParams, type_ids};
use core::f64::consts::PI;

/// Normal (Gaussian) distribution.
///
/// The most common continuous distribution, arising from the central limit theorem.
/// This implementation works directly with f64 values for maximum performance.
///
/// # Examples
///
/// ```rust
/// use aleator_distributions::{Normal, Distribution};
/// use aleator_distributions::sampling::new_rng;
///
/// let normal = Normal::new(100.0, 20.0);
///
/// let mut rng = new_rng();
/// let sample = normal.sample(&mut rng);
/// println!("Sampled: {}", sample);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Normal {
    mean: f64,
    std: f64,
    /// Precomputed log(std) for efficiency in `log_prob`
    log_std: f64,
    /// Precomputed log(2π * std²) for efficiency
    log_2pi_std_sq: f64,
}

impl Normal {
    /// Create a new normal distribution.
    ///
    /// # Panics
    ///
    /// Panics if `std <= 0`.
    #[must_use]
    #[allow(clippy::panic, clippy::expect_used)]
    pub fn new(mean: f64, std: f64) -> Self {
        Self::try_new(mean, std).expect("Invalid Normal distribution parameters")
    }

    /// Try to create a new normal distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if `std <= 0`.
    pub fn try_new(mean: f64, std: f64) -> Result<Self, DistributionError> {
        if std <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Standard deviation must be positive, got {std}"
            )));
        }
        Ok(Self {
            mean,
            std,
            log_std: std.ln(),
            log_2pi_std_sq: (2.0 * PI * std * std).ln(),
        })
    }

    /// Standard normal distribution (mean=0, std=1).
    #[must_use]
    pub fn standard() -> Self {
        Self {
            mean: 0.0,
            std: 1.0,
            log_std: 0.0, // ln(1) = 0
            log_2pi_std_sq: (2.0 * PI).ln(),
        }
    }

    /// Get the mean parameter.
    #[must_use]
    #[inline]
    pub const fn mean(&self) -> f64 {
        self.mean
    }

    /// Get the standard deviation parameter.
    #[must_use]
    #[inline]
    pub const fn std(&self) -> f64 {
        self.std
    }
}

#[derive(Clone, Copy)]
pub struct NormalParams {
    pub mean: f64,
    pub std: f64,
}

impl DistributionParams for NormalParams {
    fn to_array(&self) -> [f64; 4] {
        [self.mean, self.std, 0.0, 0.0]
    }

    fn from_array(arr: [f64; 4]) -> Self {
        Self {
            mean: arr[0],
            std: arr[1],
        }
    }
}

impl NormalParams {
    /// Try to create new distribution parameters.
    ///
    /// # Errors
    ///
    /// Returns an error if `sigma <= 0`.
    pub fn try_new(mean: f64, std: f64) -> Result<Self, DistributionError> {
        if std <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Standard deviation must be positive, got {std}"
            )));
        }
        Ok(Self { mean, std })
    }
}

impl Distribution for Normal {
    type Value = f64;
    type Params = NormalParams;

    #[inline]
    fn sample(&self, rng: &mut fastrand::Rng) -> f64 {
        // Use deterministic Ziggurat sampling with the provided RNG
        let z = crate::sampling::ziggurat_normal(rng);
        z.mul_add(self.std, self.mean)
    }

    #[inline]
    fn log_prob(&self, value: f64) -> f64 {
        // Standardize: z = (x - μ) / σ
        let z = (value - self.mean) / self.std;

        // log(pdf) = -0.5 * z² - 0.5 * log(2π * σ²)
        (-0.5 * z).mul_add(z, -(0.5 * self.log_2pi_std_sq))
    }

    #[inline]
    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        let parameters = NormalParams::try_new(self.mean, self.std)?;
        Ok(DistributionInfo {
            type_name: "Normal",
            parameters,
            type_id: Some(type_ids::NORMAL),
        })
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "Normal"
    }
}
