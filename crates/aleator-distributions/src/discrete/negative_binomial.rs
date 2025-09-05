use crate::{Distribution, DistributionError, DistributionInfo, DistributionParams, type_ids};

/// Negative Binomial distribution.
///
/// Models the number of failures before the r-th success in a sequence
/// of independent Bernoulli trials with probability p of success.
/// This is the Gamma-Poisson mixture representation.
///
/// # Examples
///
/// ```rust
/// use aleator_distributions::{NegativeBinomial, Distribution};
/// use aleator_distributions::sampling::new_rng;
///
/// // Number of failures before 5th success with p=0.3
/// let nb = NegativeBinomial::new(5.0, 0.3);
/// let mut rng = new_rng();
/// let failures = nb.sample(&mut rng);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NegativeBinomial {
    /// Number of successes required (r parameter)
    r: f64,
    /// Probability of success in each trial
    p: f64,
    /// Precomputed log(p) for efficiency
    log_p: f64,
    /// Precomputed log(1-p) for efficiency
    log_1_minus_p: f64,
}

impl NegativeBinomial {
    /// Create a new negative binomial distribution.
    ///
    /// # Panics
    ///
    /// Panics if `r <= 0` or `p` is not in (0, 1).
    #[must_use]
    #[allow(clippy::panic, clippy::expect_used)]
    pub fn new(r: f64, p: f64) -> Self {
        Self::try_new(r, p).expect("Invalid NegativeBinomial distribution parameters")
    }

    /// Try to create a new negative binomial distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if `r <= 0` or `p` is not in (0, 1).
    pub fn try_new(r: f64, p: f64) -> Result<Self, DistributionError> {
        if r <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Number of successes r must be positive, got {r}"
            )));
        }
        if p <= 0.0 || p >= 1.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Probability must be in (0, 1), got {p}"
            )));
        }

        let log_p = p.ln();
        let log_1_minus_p = (1.0 - p).ln();

        Ok(Self {
            r,
            p,
            log_p,
            log_1_minus_p,
        })
    }

    /// Get the number of successes required.
    #[must_use]
    #[inline]
    pub const fn r(&self) -> f64 {
        self.r
    }

    /// Get the probability of success.
    #[must_use]
    #[inline]
    pub const fn p(&self) -> f64 {
        self.p
    }
}

#[derive(Clone, Copy)]
pub struct NegativeBinomialParams {
    pub r: f64,
    pub p: f64,
}

impl DistributionParams for NegativeBinomialParams {
    fn to_array(&self) -> [f64; 4] {
        [self.r, self.p, 0.0, 0.0]
    }

    fn from_array(arr: [f64; 4]) -> Self {
        Self { r: arr[0], p: arr[1] }
    }
}

impl NegativeBinomialParams {
    /// Try to create new distribution parameters.
    ///
    /// # Errors
    ///
    /// Returns an error if `r <= 0` or `p` is not in the range (0, 1].
    pub fn try_new(r: f64, p: f64) -> Result<Self, DistributionError> {
        if r <= 0.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Number of successes r must be positive, got {r}"
            )));
        }
        if p <= 0.0 || p >= 1.0 {
            return Err(DistributionError::InvalidParameter(format!(
                "Probability must be in (0, 1), got {p}"
            )));
        }
        Ok(Self { r, p })
    }
}

impl Distribution for NegativeBinomial {
    type Value = f64;
    type Params = NegativeBinomialParams;

    #[inline]
    fn sample(&self, rng: &mut fastrand::Rng) -> f64 {
        // Use Gamma-Poisson mixture:
        // Sample lambda ~ Gamma(r, p/(1-p))
        // Then sample k ~ Poisson(lambda)
        let rate = self.p / (1.0 - self.p);
        let lambda = crate::sampling::gamma_with_rng(self.r, 1.0 / rate, rng);

        // Sample from Poisson(lambda) - use thread-local RNG for now
        // TODO: Consider adding poisson_with_rng to avoid thread-local access
        crate::sampling::rng::poisson(lambda) as f64
    }

    #[inline]
    fn log_prob(&self, value: f64) -> f64 {
        if value < 0.0 || value.fract() != 0.0 {
            return f64::NEG_INFINITY;
        }

        let k = value;
        // log PMF: log(C(k+r-1, k)) + r*log(p) + k*log(1-p)
        // where C(n,k) is binomial coefficient
        use aleator_math::log_gamma;
        let log_binom = log_gamma(k + self.r) - log_gamma(k + 1.0) - log_gamma(self.r);
        k.mul_add(self.log_1_minus_p, self.r.mul_add(self.log_p, log_binom))
    }

    #[inline]
    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        let parameters = NegativeBinomialParams::try_new(self.r, self.p)?;
        Ok(DistributionInfo {
            type_name: "NegativeBinomial",
            parameters,
            type_id: Some(type_ids::NEGATIVE_BINOMIAL),
        })
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "NegativeBinomial"
    }
}
