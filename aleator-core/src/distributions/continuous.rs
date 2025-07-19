//! Continuous probability distributions.

use crate::backend::ComputationBackend;
use crate::distributions::Distribution;
use crate::types::PositiveReal;
use core::f64::consts::PI;
use rand::Rng;
use rand_distr::{Beta as RandBeta, Gamma as RandGamma, Normal as RandNormal};

/// Normal (Gaussian) distribution.
///
/// The most common continuous distribution, arising from the central limit theorem.
///
/// # Examples
///
/// ```
/// use aleator_core::distributions::continuous::Normal;
/// use aleator_core::distributions::Distribution;
/// use aleator_core::types::PositiveReal;
/// use aleator_core::backend::{NativeBackend, ComputationBackend};
/// use rand::rng;
///
/// let mean = NativeBackend::from_f64(100.0);
/// let std = PositiveReal::<NativeBackend>::from_f64(20.0).unwrap();
/// let normal = Normal::new(mean, std);
///
/// let mut rng = rng();
/// let sample = normal.sample(&mut rng);
/// ```
#[derive(Debug, Clone)]
pub struct Normal<B: ComputationBackend = crate::backend::NativeBackend> {
    mean: B::Scalar,
    std: PositiveReal<B>,
}

impl<B: ComputationBackend> Normal<B> {
    /// Create a new normal distribution.
    #[must_use]
    pub const fn new(mean: B::Scalar, std: PositiveReal<B>) -> Self {
        Self { mean, std }
    }

    /// Standard normal distribution (mean=0, std=1).
    #[must_use]
    pub fn standard() -> Self {
        Self {
            mean: B::from_f64(0.0),
            std: unsafe { PositiveReal::new_unchecked(B::from_f64(1.0)) },
        }
    }

    /// Get the mean parameter.
    #[must_use]
    pub const fn mean(&self) -> &B::Scalar {
        &self.mean
    }

    /// Get the standard deviation parameter.
    #[must_use]
    pub const fn std(&self) -> &PositiveReal<B> {
        &self.std
    }
}

impl<B: ComputationBackend> Distribution<B> for Normal<B> {
    fn sample<R: Rng>(&self, rng: &mut R) -> B::Scalar {
        let dist = RandNormal::<f64>::new(B::to_f64(&self.mean), self.std.to_f64()).expect("Valid normal parameters");
        B::from_f64(rng.sample(dist))
    }

    fn log_prob(&self, value: &B::Scalar) -> B::Scalar {
        let std_val = self.std.value();

        // Standardize: z = (x - μ) / σ
        let z = B::div(&B::sub(value, &self.mean), std_val);

        // log(pdf) = -0.5 * z² - log(σ) - 0.5 * log(2π)
        let neg_half = B::from_f64(-0.5);
        let half = B::from_f64(0.5);
        let z_squared = B::mul(&z, &z);
        let log_2pi = B::from_f64((2.0 * PI).ln());

        B::sub(
            &B::sub(&B::mul(&neg_half, &z_squared), &B::log(std_val)),
            &B::mul(&half, &log_2pi),
        )
    }
}

/// Uniform distribution over [min, max).
///
/// Every value in the range has equal probability.
///
/// # Examples
///
/// ```
/// use aleator_core::distributions::continuous::Uniform;
/// use aleator_core::distributions::Distribution;
/// use aleator_core::backend::{NativeBackend, ComputationBackend};
/// use rand::rng;
///
/// let uniform = Uniform::<NativeBackend>::new(
///     NativeBackend::from_f64(0.0),
///     NativeBackend::from_f64(1.0)
/// );
///
/// let mut rng = rng();
/// let sample = uniform.sample(&mut rng);
/// assert!(0.0 <= NativeBackend::to_f64(&sample) && NativeBackend::to_f64(&sample) < 1.0);
/// ```
#[derive(Debug, Clone)]
pub struct Uniform<B: ComputationBackend = crate::backend::NativeBackend> {
    min: B::Scalar,
    max: B::Scalar,
}

impl<B: ComputationBackend> Uniform<B> {
    /// Create a new uniform distribution.
    ///
    /// # Panics
    ///
    /// Panics if min >= max.
    #[must_use]
    pub fn new(min: B::Scalar, max: B::Scalar) -> Self {
        let min_f64 = B::to_f64(&min);
        let max_f64 = B::to_f64(&max);
        assert!(min_f64 < max_f64, "Uniform requires min < max");
        Self { min, max }
    }

    /// Get the minimum parameter.
    #[must_use]
    pub const fn min(&self) -> &B::Scalar {
        &self.min
    }

    /// Get the maximum parameter.
    #[must_use]
    pub const fn max(&self) -> &B::Scalar {
        &self.max
    }
}

impl<B: ComputationBackend> Distribution<B> for Uniform<B> {
    fn sample<R: Rng>(&self, rng: &mut R) -> B::Scalar {
        B::from_f64(rng.random_range(B::to_f64(&self.min)..B::to_f64(&self.max)))
    }

    fn log_prob(&self, value: &B::Scalar) -> B::Scalar {
        let value_f64 = B::to_f64(value);
        let min_f64 = B::to_f64(&self.min);
        let max_f64 = B::to_f64(&self.max);

        if value_f64 >= min_f64 && value_f64 < max_f64 {
            // log(1 / (max - min))
            B::neg(&B::log(&B::sub(&self.max, &self.min)))
        } else {
            B::from_f64(f64::NEG_INFINITY)
        }
    }
}

/// Gamma distribution.
///
/// Models waiting times and positive-valued phenomena.
///
/// # Examples
///
/// ```
/// use aleator_core::distributions::continuous::Gamma;
/// use aleator_core::distributions::Distribution;
/// use aleator_core::types::PositiveReal;
/// use aleator_core::backend::{NativeBackend, ComputationBackend};
/// use rand::rng;
///
/// let shape = PositiveReal::<NativeBackend>::from_f64(2.0).unwrap();
/// let rate = PositiveReal::<NativeBackend>::from_f64(0.5).unwrap();
/// let gamma = Gamma::new(shape, rate);
///
/// let mut rng = rng();
/// let sample = gamma.sample(&mut rng);
/// assert!(NativeBackend::to_f64(&sample) > 0.0);
/// ```
#[derive(Debug, Clone)]
pub struct Gamma<B: ComputationBackend = crate::backend::NativeBackend> {
    shape: PositiveReal<B>,
    rate: PositiveReal<B>,
}

impl<B: ComputationBackend> Gamma<B> {
    /// Create a new gamma distribution.
    #[must_use]
    pub const fn new(shape: PositiveReal<B>, rate: PositiveReal<B>) -> Self {
        Self { shape, rate }
    }

    /// Get the shape parameter.
    #[must_use]
    pub const fn shape(&self) -> &PositiveReal<B> {
        &self.shape
    }

    /// Get the rate parameter.
    #[must_use]
    pub const fn rate(&self) -> &PositiveReal<B> {
        &self.rate
    }
}

impl<B: ComputationBackend> Distribution<B> for Gamma<B> {
    fn sample<R: Rng>(&self, rng: &mut R) -> B::Scalar {
        // rand_distr uses scale = 1/rate parameterization
        let scale = 1.0 / self.rate.to_f64();
        let dist = RandGamma::<f64>::new(self.shape.to_f64(), scale).expect("Valid gamma parameters");
        B::from_f64(rng.sample(dist))
    }

    fn log_prob(&self, value: &B::Scalar) -> B::Scalar {
        let value_f64 = B::to_f64(value);

        if value_f64 <= 0.0 {
            return B::from_f64(f64::NEG_INFINITY);
        }

        let shape_val = self.shape.value();
        let rate_val = self.rate.value();

        // log(pdf) = (α-1)log(x) + α*log(β) - β*x - log(Γ(α))
        // where α = shape, β = rate

        let shape_minus_one = B::sub(shape_val, &B::from_f64(1.0));
        let term1 = B::mul(&shape_minus_one, &B::log(value));
        let term2 = B::mul(shape_val, &B::log(rate_val));
        let term3 = B::neg(&B::mul(rate_val, value));

        // For log(Gamma(shape)), we use the libm computation
        let log_gamma_shape = B::from_f64(libm::lgamma(self.shape.to_f64()));

        B::sub(&B::add(&B::add(&term1, &term2), &term3), &log_gamma_shape)
    }
}

/// Beta distribution.
///
/// Models probabilities and values constrained to [0, 1].
///
/// # Examples
///
/// ```
/// use aleator_core::distributions::continuous::Beta;
/// use aleator_core::distributions::Distribution;
/// use aleator_core::types::PositiveReal;
/// use aleator_core::backend::{NativeBackend, ComputationBackend};
/// use rand::rng;
///
/// let alpha = PositiveReal::<NativeBackend>::from_f64(2.0).unwrap();
/// let beta = PositiveReal::<NativeBackend>::from_f64(5.0).unwrap();
/// let dist = Beta::new(alpha, beta);
///
/// let mut rng = rng();
/// let sample = dist.sample(&mut rng);
/// let value = NativeBackend::to_f64(&sample);
/// assert!(0.0 <= value && value <= 1.0);
/// ```
#[derive(Debug, Clone)]
pub struct Beta<B: ComputationBackend = crate::backend::NativeBackend> {
    alpha: PositiveReal<B>,
    beta: PositiveReal<B>,
}

impl<B: ComputationBackend> Beta<B> {
    /// Create a new beta distribution.
    #[must_use]
    pub const fn new(alpha: PositiveReal<B>, beta: PositiveReal<B>) -> Self {
        Self { alpha, beta }
    }

    /// Get the alpha parameter.
    #[must_use]
    pub const fn alpha(&self) -> &PositiveReal<B> {
        &self.alpha
    }

    /// Get the beta parameter.
    #[must_use]
    pub const fn beta(&self) -> &PositiveReal<B> {
        &self.beta
    }
}

impl<B: ComputationBackend> Distribution<B> for Beta<B> {
    fn sample<R: Rng>(&self, rng: &mut R) -> B::Scalar {
        let dist = RandBeta::<f64>::new(self.alpha.to_f64(), self.beta.to_f64()).expect("Valid beta parameters");
        B::from_f64(rng.sample(dist))
    }

    fn log_prob(&self, value: &B::Scalar) -> B::Scalar {
        let value_f64 = B::to_f64(value);

        if !(0.0..=1.0).contains(&value_f64) {
            return B::from_f64(f64::NEG_INFINITY);
        }

        let alpha_val = self.alpha.value();
        let beta_val = self.beta.value();

        // log(pdf) = (α-1)log(x) + (β-1)log(1-x) - log(B(α,β))
        // where B(α,β) is the beta function

        let alpha_minus_one = B::sub(alpha_val, &B::from_f64(1.0));
        let beta_minus_one = B::sub(beta_val, &B::from_f64(1.0));
        let one_minus_x = B::sub(&B::from_f64(1.0), value);

        let term1 = B::mul(&alpha_minus_one, &B::log(value));
        let term2 = B::mul(&beta_minus_one, &B::log(&one_minus_x));

        // log(B(α,β)) = log(Γ(α)) + log(Γ(β)) - log(Γ(α+β))
        let log_beta_fn = B::from_f64(
            libm::lgamma(self.alpha.to_f64()) + libm::lgamma(self.beta.to_f64())
                - libm::lgamma(self.alpha.to_f64() + self.beta.to_f64()),
        );

        B::sub(&B::add(&term1, &term2), &log_beta_fn)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::NativeBackend;
    use approx::assert_relative_eq;

    #[test]
    fn test_normal_distribution() {
        let mean = NativeBackend::from_f64(10.0);
        let std = PositiveReal::<NativeBackend>::from_f64(2.0).unwrap();
        let normal = Normal::new(mean, std);

        // Test log_prob at mean
        let log_p = normal.log_prob(&mean);
        // At mean, z = 0, so log(pdf) = -log(σ) - 0.5 * log(2π)
        let expected = 0.5f64.mul_add(-(2.0 * PI).ln(), -(2.0_f64.ln()));
        assert_relative_eq!(NativeBackend::to_f64(&log_p), expected, epsilon = 1e-10);

        // Test sampling
        let mut rng = rand::rng();
        for _ in 0..100 {
            let sample = normal.sample(&mut rng);
            assert!(NativeBackend::is_finite(&sample));
        }
    }

    #[test]
    fn test_uniform_distribution() {
        let min = NativeBackend::from_f64(5.0);
        let max = NativeBackend::from_f64(10.0);
        let uniform = Uniform::<NativeBackend>::new(min, max);

        // Test log_prob inside range
        let value = NativeBackend::from_f64(7.0);
        let log_p = uniform.log_prob(&value);
        assert_relative_eq!(NativeBackend::to_f64(&log_p), -(5.0_f64.ln()), epsilon = 1e-10);

        // Test log_prob outside range
        let outside = NativeBackend::from_f64(11.0);
        let log_p_outside = uniform.log_prob(&outside);
        assert!(NativeBackend::to_f64(&log_p_outside).is_infinite() && NativeBackend::to_f64(&log_p_outside) < 0.0);
    }

    #[test]
    fn test_gamma_distribution() {
        let shape = PositiveReal::<NativeBackend>::from_f64(2.0).unwrap();
        let rate = PositiveReal::from_f64(1.0).unwrap();
        let gamma = Gamma::new(shape, rate);

        // Test at x = 1
        let value = NativeBackend::from_f64(1.0);
        let log_p = gamma.log_prob(&value);
        // For Gamma(2, 1), pdf(1) = 1 * e^(-1) = e^(-1)
        let expected = -1.0;
        assert_relative_eq!(NativeBackend::to_f64(&log_p), expected, epsilon = 1e-10);
    }

    #[test]
    fn test_beta_distribution() {
        let alpha = PositiveReal::<NativeBackend>::from_f64(2.0).unwrap();
        let beta = PositiveReal::from_f64(2.0).unwrap();
        let dist = Beta::new(alpha, beta);

        // For Beta(2, 2), pdf(0.5) = 6 * 0.5 * 0.5 = 1.5
        let value = NativeBackend::from_f64(0.5);
        let log_p = dist.log_prob(&value);
        let expected = 1.5_f64.ln();
        assert_relative_eq!(NativeBackend::to_f64(&log_p), expected, epsilon = 1e-10);
    }
}
