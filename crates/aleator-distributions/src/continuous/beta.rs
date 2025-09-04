use crate::{ContinuousDistribution, Distribution, DistributionError, DistributionInfo, type_ids};
use crate::macros::UniformSample;
use aleator_math::log_gamma;
use num_traits::{Float, FloatConst, cast::FromPrimitive};

/// Beta distribution generic over float types.
///
/// Common for modeling probabilities and proportions.
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::{Beta, Distribution};
/// use aleator_core::sampling::new_rng;
///
/// // Uniform prior over probabilities
/// let beta = Beta::new(1.0, 1.0);
/// let mut rng = new_rng();
/// let sample = beta.sample(&mut rng);
/// assert!((0.0..=1.0).contains(&sample));
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Beta<F: Float = f64> {
    alpha: F,
    beta: F,
}

impl<F: Float> Beta<F> {
    /// Create a new beta distribution.
    ///
    /// # Panics
    ///
    /// Panics if `alpha <= 0` or `beta <= 0`.
    #[must_use]
    #[allow(clippy::panic, clippy::expect_used)]
    pub fn new(alpha: F, beta: F) -> Self {
        Self::try_new(alpha, beta).expect("Invalid Beta distribution parameters")
    }

    /// Try to create a new beta distribution.
    ///
    /// # Errors
    ///
    /// Returns an error if `alpha <= 0` or `beta <= 0`.
    pub fn try_new(alpha: F, beta: F) -> Result<Self, DistributionError> {
        if alpha <= F::zero() {
            return Err(DistributionError::InvalidParameter(format!(
                "Alpha must be positive, got {}",
                alpha.to_f64().unwrap_or(f64::NAN)
            )));
        }
        if beta <= F::zero() {
            return Err(DistributionError::InvalidParameter(format!(
                "Beta must be positive, got {}",
                beta.to_f64().unwrap_or(f64::NAN)
            )));
        }
        Ok(Self { alpha, beta })
    }

    /// Uniform distribution (Beta(1, 1)).
    #[must_use]
    pub fn uniform() -> Self {
        Self {
            alpha: F::one(),
            beta: F::one(),
        }
    }

    /// Jeffreys prior (Beta(0.5, 0.5)).
    #[must_use]
    pub fn jeffreys() -> Self
    where
        F: FromPrimitive,
    {
        let half = F::from_f64(0.5).expect("0.5 should be representable");
        Self {
            alpha: half,
            beta: half,
        }
    }

    /// Get the alpha parameter.
    #[must_use]
    #[inline]
    pub const fn alpha(&self) -> F {
        self.alpha
    }

    /// Get the beta parameter.
    #[must_use]
    #[inline]
    pub const fn beta(&self) -> F {
        self.beta
    }
}

#[derive(Clone, Copy)]
pub struct BetaParams<F> {
    pub alpha: F,
    pub beta: F,
}

impl<F: Float> BetaParams<F> {
    pub fn try_new(alpha: F, beta: F) -> Result<Self, DistributionError> {
        if alpha <= F::zero() {
            return Err(DistributionError::InvalidParameter(format!(
                "Alpha must be positive, got {}",
                alpha.to_f64().unwrap_or(f64::NAN)
            )));
        }
        if beta <= F::zero() {
            return Err(DistributionError::InvalidParameter(format!(
                "Beta must be positive, got {}",
                beta.to_f64().unwrap_or(f64::NAN)
            )));
        }
        Ok(Self { alpha, beta })
    }
}

impl<F: Float + FloatConst + FromPrimitive + UniformSample> Distribution for Beta<F>
where
    F: Send + Sync + 'static,
{
    type Value = F;
    type Params = BetaParams<F>;
    type LogProb = F;

    #[inline]
    fn sample(&self, rng: &mut fastrand::Rng) -> F {
        // Native precision Beta sampling
        match (self.alpha, self.beta) {
            (a, b) if a == F::one() && b == F::one() => F::uniform(rng),
            (a, b) if a == F::one() => F::one() - F::uniform(rng).powf(F::one() / b),
            (a, b) if b == F::one() => F::uniform(rng).powf(F::one() / a),
            (a, b) if a < F::one() && b < F::one() => {
                // Johnk's method for small parameters
                loop {
                    let u = F::uniform(rng).powf(F::one() / a);
                    let v = F::uniform(rng).powf(F::one() / b);
                    let sum = u + v;
                    if sum <= F::one() {
                        return if sum > F::zero() { u / sum } else { F::from(0.5).unwrap() };
                    }
                }
            }
            _ => {
                // Gamma ratio method - we'll need to implement generic gamma sampling
                // For now, fall back to f64 conversion
                let alpha_f64 = self.alpha.to_f64().expect("Alpha should convert to f64");
                let beta_f64 = self.beta.to_f64().expect("Beta should convert to f64");
                let sample_f64 = crate::sampling::beta_with_rng(alpha_f64, beta_f64, rng);
                F::from_f64(sample_f64).expect("Sample should convert to Float type")
            }
        }
    }

    #[inline]
    fn log_prob(&self, value: F) -> F {
        if value <= F::zero() || value >= F::one() {
            return F::neg_infinity();
        }

        // Convert to f64 for log_gamma calculation (until we have generic log_gamma)
        let value_f64 = value.to_f64().expect("Value should convert to f64");
        let alpha_f64 = self.alpha.to_f64().expect("Alpha should convert to f64");
        let beta_f64 = self.beta.to_f64().expect("Beta should convert to f64");

        // Use lgamma for numerical stability
        let log_beta = log_gamma(alpha_f64) + log_gamma(beta_f64) - log_gamma(alpha_f64 + beta_f64);

        let result = (alpha_f64 - 1.0).mul_add(value_f64.ln(), (beta_f64 - 1.0) * (1.0 - value_f64).ln()) - log_beta;
        F::from_f64(result).unwrap_or(F::neg_infinity())
    }

    #[inline]
    fn dist_info(&self) -> Result<DistributionInfo<Self::Params>, DistributionError> {
        let parameters = BetaParams::try_new(self.alpha, self.beta)?;
        Ok(DistributionInfo {
            type_name: "Beta",
            parameters,
            type_id: Some(type_ids::BETA),
        })
    }

    #[inline]
    fn type_name(&self) -> &'static str {
        "Beta"
    }
}

impl<F: Float + FloatConst + FromPrimitive + UniformSample> ContinuousDistribution for Beta<F>
where
    F: Send + Sync + 'static,
{
    /// Compute gradient of log probability density with respect to the value.
    ///
    /// Mathematical correspondence: ∂log p(x) / ∂x where p(x) is Beta PDF
    ///
    /// For Beta(α, β), log p(x) = (α-1)log(x) + (β-1)log(1-x) - log B(α,β)
    /// ∂log p(x) / ∂x = (α-1)/x - (β-1)/(1-x)
    #[inline]
    fn log_prob_grad(&self, value: f64) -> f64 {
        if value <= 0.0 || value >= 1.0 {
            // Return 0 for values outside support (gradient is undefined but we need a value)
            return 0.0;
        }

        let alpha_f64 = self.alpha.to_f64().expect("Alpha should convert to f64");
        let beta_f64 = self.beta.to_f64().expect("Beta should convert to f64");
        (alpha_f64 - 1.0) / value - (beta_f64 - 1.0) / (1.0 - value)
    }

    /// Compute both log probability and its gradient efficiently.
    ///
    /// For Beta distribution, we can reuse some computations between `log_prob` and gradient.
    #[inline]
    fn log_prob_and_grad(&self, value: f64) -> (f64, f64) {
        if value <= 0.0 || value >= 1.0 {
            return (f64::NEG_INFINITY, 0.0);
        }

        let alpha_f64 = self.alpha.to_f64().expect("Alpha should convert to f64");
        let beta_f64 = self.beta.to_f64().expect("Beta should convert to f64");

        let log_x = value.ln();
        let log_1_minus_x = (1.0 - value).ln();

        // Use lgamma for numerical stability
        let log_beta = log_gamma(alpha_f64) + log_gamma(beta_f64) - log_gamma(alpha_f64 + beta_f64);

        // log_prob = (α-1)log(x) + (β-1)log(1-x) - log B(α,β)
        let log_prob = (alpha_f64 - 1.0).mul_add(log_x, (beta_f64 - 1.0) * log_1_minus_x) - log_beta;

        // grad = (α-1)/x - (β-1)/(1-x)
        let grad = (alpha_f64 - 1.0) / value - (beta_f64 - 1.0) / (1.0 - value);

        (log_prob, grad)
    }
}
