#![allow(clippy::arithmetic_side_effects)]

use crate::{Distribution, DistributionError, DistributionInfo, DistributionParams, type_ids};

/// Categorical distribution (discrete choice).
///
/// Models selection from a finite set of categories with given probabilities.
/// Returns the selected category index as a f64 (0.0, 1.0, 2.0, ...).
///
/// # Examples
///
/// ```rust
/// use aleator_distributions::{Categorical, Distribution};
/// use aleator_distributions::sampling::new_rng;
///
/// // Biased die: 1=10%, 2=20%, 3=30%, 4=10%, 5=10%, 6=20%
/// let die = Categorical::new(&[0.1, 0.2, 0.3, 0.1, 0.1, 0.2]);
/// let mut rng = new_rng();
/// let roll = die.sample(&mut rng) as usize + 1; // Convert to 1-based
/// assert!((1..=6).contains(&roll));
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Categorical {
    /// Normalized probabilities
    probs: Vec<f64>,
    /// Cumulative distribution function for sampling
    cdf: Vec<f64>,
    /// Precomputed log probabilities
    log_probs: Vec<f64>,
}

impl Categorical {
    /// Create a new categorical distribution.
    ///
    /// Weights are automatically normalized to sum to 1.
    ///
    /// # Panics
    ///
    /// Panics if weights are empty or all non-positive.
    #[must_use]
    #[allow(clippy::panic, clippy::expect_used)]
    pub fn new(weights: &[f64]) -> Self {
        Self::try_new(weights).expect("Invalid Categorical distribution parameters")
    }

    /// Try to create a new categorical distribution.
    ///
    /// Weights are automatically normalized to sum to 1.
    ///
    /// # Errors
    ///
    /// Returns an error if weights are empty or all non-positive.
    pub fn try_new(weights: &[f64]) -> Result<Self, DistributionError> {
        if weights.is_empty() {
            return Err(DistributionError::InvalidParameter(
                "Weights cannot be empty".to_string(),
            ));
        }

        // Compute sum for normalization
        let sum: f64 = weights.iter().sum();
        if sum <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Weights must sum to positive value, got {sum}"
            )));
        }

        // Normalize probabilities
        let probs: Vec<f64> = weights.iter().map(|&w| w / sum).collect();

        // Compute CDF for efficient sampling
        let mut cdf = Vec::with_capacity(probs.len());
        let mut cumsum = 0.0;
        for &p in &probs {
            cumsum += p;
            cdf.push(cumsum);
        }
        // Ensure last element is exactly 1.0 to avoid edge cases
        if let Some(last) = cdf.last_mut() {
            *last = 1.0;
        }

        // Compute log probabilities
        let log_probs: Vec<f64> = probs
            .iter()
            .map(|&p| if p > 0.0 { p.ln() } else { f64::NEG_INFINITY })
            .collect();

        Ok(Self { probs, cdf, log_probs })
    }

    /// Create a uniform categorical distribution.
    ///
    /// All categories have equal probability 1/n.
    ///
    /// # Panics
    ///
    /// Panics if `n == 0`.
    #[must_use]
    #[allow(clippy::panic, clippy::expect_used)]
    pub fn uniform(n: usize) -> Self {
        Self::try_uniform(n).expect("Invalid Categorical distribution parameters")
    }

    /// Try to create a uniform categorical distribution.
    ///
    /// All categories have equal probability 1/n.
    ///
    /// # Errors
    ///
    /// Returns an error if `n == 0`.
    pub fn try_uniform(n: usize) -> Result<Self, DistributionError> {
        if n == 0 {
            return Err(DistributionError::InvalidParameter(
                "Number of categories must be positive".to_string(),
            ));
        }

        #[allow(clippy::cast_precision_loss)] // Safe for reasonable category counts
        let p = 1.0 / n as f64;
        let probs = vec![p; n];
        let log_p = p.ln();
        let log_probs = vec![log_p; n];

        // CDF for uniform is just i/n
        #[allow(clippy::cast_precision_loss)] // Safe for reasonable category counts
        let cdf: Vec<f64> = (1..=n).map(|i| i as f64 / n as f64).collect();

        Ok(Self { probs, cdf, log_probs })
    }

    /// Get the number of categories.
    #[must_use]
    #[inline]
    pub const fn num_categories(&self) -> usize {
        self.probs.len()
    }

    /// Get the probability of category k.
    #[must_use]
    #[inline]
    pub fn prob(&self, k: usize) -> Option<f64> {
        self.probs.get(k).copied()
    }

    /// Get all probabilities.
    #[must_use]
    #[inline]
    pub fn probs(&self) -> &[f64] {
        &self.probs
    }
}

#[derive(Clone, Copy)]
pub struct CategoricalParams {
    pub num_categories: usize,
}

impl DistributionParams for CategoricalParams {
    fn to_array(&self) -> [f64; 4] {
        [self.num_categories as f64, 0.0, 0.0, 0.0]
    }

    fn from_array(arr: [f64; 4]) -> Self {
        Self {
            num_categories: arr[0] as usize,
        }
    }
}

impl CategoricalParams {
    /// Try to create new distribution parameters.
    ///
    /// # Errors
    ///
    /// Returns an error if `num_categories == 0`.
    pub fn try_new(weights: &[f64]) -> Result<Self, DistributionError> {
        if weights.is_empty() {
            return Err(DistributionError::InvalidParameter(
                "Weights cannot be empty".to_string(),
            ));
        }
        let sum: f64 = weights.iter().sum();
        if sum <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Weights must sum to positive value, got {sum}"
            )));
        }
        Ok(Self {
            num_categories: weights.len(),
        })
    }
}

impl Distribution for Categorical {
    type Value = f64;
    type Params = CategoricalParams;

    #[inline]
    fn sample(&self, rng: &mut fastrand::Rng) -> f64 {
        let u = rng.f64();

        // Binary search for efficiency with many categories
        // Find the first CDF value > u
        match self.cdf.binary_search_by(|&cdf_val| {
            if cdf_val <= u {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Greater
            }
        }) {
            #[allow(clippy::cast_precision_loss)] // Category indices fit in f64 mantissa
            Ok(i) | Err(i) => i as f64, // Insert position is the category
        }
    }

    #[inline]
    fn log_prob(&self, value: f64) -> f64 {
        // Check if value is a valid integer index
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let k = value as usize;
        #[allow(clippy::cast_precision_loss)] // Category indices fit in f64 mantissa
        if (value - k as f64).abs() < f64::EPSILON {
            self.log_probs.get(k).copied().unwrap_or(f64::NEG_INFINITY)
        } else {
            f64::NEG_INFINITY
        }
    }

    #[inline]
    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        let parameters = CategoricalParams {
            num_categories: self.probs.len(),
        };
        Ok(DistributionInfo {
            type_name: "Categorical",
            parameters,
            type_id: Some(type_ids::CATEGORICAL),
        })
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "Categorical"
    }
}
