//! Continuous probability distributions using the new backend.

use super::{Distribution, DistributionInfo};
use crate::backend::{ComputeBackend, TensorOps};
use core::f64::consts::PI;
use rand::Rng;
use rand_distr::{Beta as RandBeta, Gamma as RandGamma, Normal as RandNormal};

/// Normal (Gaussian) distribution.
///
/// The most common continuous distribution, arising from the central limit theorem.
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::{Normal, Distribution};
/// use aleator_core::backend::{ComputeBackend, NativeBackend, TensorOps};
/// use rand::rng;
///
/// let backend = NativeBackend::<f64>::new();
/// let normal = Normal::new(backend.clone(), 100.0, 20.0);
///
/// let mut rng = rng();
/// let sample = normal.sample(&mut rng);
/// println!("Sampled: {}", sample.as_scalar());
/// ```
#[derive(Debug, Clone)]
pub struct Normal<B: ComputeBackend> {
    backend: B,
    mean: B::Tensor,
    std: B::Tensor,
}

impl<B: ComputeBackend> Normal<B> {
    /// Create a new normal distribution.
    ///
    /// # Panics
    ///
    /// Panics if `std <= 0`.
    #[must_use]
    pub fn new(backend: B, mean: f64, std: f64) -> Self {
        assert!(std > 0.0, "Standard deviation must be positive");
        Self {
            mean: backend.scalar(mean),
            std: backend.scalar(std),
            backend,
        }
    }

    /// Create from tensors (for internal use).
    #[must_use]
    #[allow(dead_code)]
    pub(crate) const fn from_tensors(backend: B, mean: B::Tensor, std: B::Tensor) -> Self {
        // TODO: Add runtime check that std > 0
        Self { backend, mean, std }
    }

    /// Standard normal distribution (mean=0, std=1).
    #[must_use]
    pub fn standard(backend: B) -> Self {
        Self::new(backend, 0.0, 1.0)
    }

    /// Get the mean parameter.
    #[must_use]
    pub const fn mean(&self) -> &B::Tensor {
        &self.mean
    }

    /// Get the standard deviation parameter.
    #[must_use]
    pub const fn std(&self) -> &B::Tensor {
        &self.std
    }

    /// Get the backend reference.
    #[must_use]
    pub const fn backend(&self) -> &B {
        &self.backend
    }
}

impl<B: ComputeBackend> Distribution<B> for Normal<B> {
    fn sample<R: Rng>(&self, rng: &mut R) -> B::Tensor {
        let mean_f64 = self.mean.as_scalar();
        let std_f64 = self.std.as_scalar();
        let dist = RandNormal::<f64>::new(mean_f64, std_f64).expect("Valid normal parameters");
        self.backend.scalar(rng.sample(dist))
    }

    fn log_prob(&self, value: &B::Tensor) -> B::Tensor {
        // Standardize: z = (x - μ) / σ
        let diff = self.backend.sub(value, &self.mean);
        let z = self.backend.div(&diff, &self.std);

        // log(pdf) = -0.5 * z² - log(σ) - 0.5 * log(2π)
        let neg_half = self.backend.scalar(-0.5);
        let half = self.backend.scalar(0.5);
        let z_squared = self.backend.mul(&z, &z);
        let log_2pi = self.backend.scalar((2.0 * PI).ln());

        let term1 = self.backend.mul(&neg_half, &z_squared);
        let term2 = self.backend.log(&self.std);
        let term3 = self.backend.mul(&half, &log_2pi);

        let result = self.backend.sub(&term1, &term2);
        self.backend.sub(&result, &term3)
    }

    fn dist_info(&self) -> DistributionInfo {
        DistributionInfo::new("Normal", vec![self.mean.as_scalar(), self.std.as_scalar()])
    }
}

/// Uniform distribution over [min, max).
///
/// Every value in the range has equal probability.
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::{Uniform, Distribution};
/// use aleator_core::backend::{ComputeBackend, NativeBackend, TensorOps};
/// use rand::rng;
///
/// let backend = NativeBackend::<f64>::new();
/// let uniform = Uniform::new(backend.clone(), 0.0, 1.0);
/// let mut rng = rng();
/// let sample = uniform.sample(&mut rng);
/// assert!((0.0..1.0).contains(&sample.as_scalar()));
/// ```
#[derive(Debug, Clone)]
pub struct Uniform<B: ComputeBackend> {
    backend: B,
    min: B::Tensor,
    max: B::Tensor,
}

impl<B: ComputeBackend> Uniform<B> {
    /// Create a new uniform distribution.
    ///
    /// # Panics
    ///
    /// Panics if `min >= max`.
    #[must_use]
    pub fn new(backend: B, min: f64, max: f64) -> Self {
        assert!(min < max, "min must be less than max");
        Self {
            min: backend.scalar(min),
            max: backend.scalar(max),
            backend,
        }
    }

    /// Standard uniform distribution over [0, 1).
    #[must_use]
    pub fn standard(backend: B) -> Self {
        Self::new(backend, 0.0, 1.0)
    }

    /// Get the minimum parameter.
    #[must_use]
    pub const fn min(&self) -> &B::Tensor {
        &self.min
    }

    /// Get the maximum parameter.
    #[must_use]
    pub const fn max(&self) -> &B::Tensor {
        &self.max
    }
}

impl<B: ComputeBackend> Distribution<B> for Uniform<B> {
    fn sample<R: Rng>(&self, rng: &mut R) -> B::Tensor {
        let u: f64 = rng.random();
        let min_f64 = self.min.as_scalar();
        let max_f64 = self.max.as_scalar();
        self.backend.scalar(u.mul_add(max_f64 - min_f64, min_f64))
    }

    fn log_prob(&self, value: &B::Tensor) -> B::Tensor {
        let value_f64 = value.as_scalar();
        let min_f64 = self.min.as_scalar();
        let max_f64 = self.max.as_scalar();

        if value_f64 >= min_f64 && value_f64 < max_f64 {
            let width = self.backend.sub(&self.max, &self.min);
            self.backend.neg(&self.backend.log(&width))
        } else {
            self.backend.scalar(f64::NEG_INFINITY)
        }
    }

    fn dist_info(&self) -> DistributionInfo {
        DistributionInfo::new("Uniform", vec![self.min.as_scalar(), self.max.as_scalar()])
    }
}

/// Beta distribution.
///
/// Common for modeling probabilities and proportions.
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::{Beta, Distribution};
/// use aleator_core::backend::{ComputeBackend, NativeBackend, TensorOps};
/// use rand::rng;
///
/// let backend = NativeBackend::<f64>::new();
/// // Uniform prior over probabilities
/// let beta = Beta::new(backend.clone(), 1.0, 1.0);
/// let mut rng = rng();
/// let sample = beta.sample(&mut rng);
/// assert!((0.0..=1.0).contains(&sample.as_scalar()));
/// ```
#[derive(Debug, Clone)]
#[allow(clippy::struct_field_names)] // 'alpha' and 'beta' are the standard mathematical parameter names
pub struct Beta<B: ComputeBackend> {
    backend: B,
    alpha: B::Tensor,
    beta: B::Tensor,
    // Cached for log_prob computation
    log_beta_fn: B::Tensor,
}

impl<B: ComputeBackend> Beta<B> {
    /// Create a new beta distribution.
    ///
    /// # Panics
    ///
    /// Panics if `alpha <= 0` or `beta <= 0`.
    #[must_use]
    pub fn new(backend: B, alpha: f64, beta: f64) -> Self {
        assert!(alpha > 0.0, "Alpha must be positive");
        assert!(beta > 0.0, "Beta must be positive");

        let alpha_tensor = backend.scalar(alpha);
        let beta_tensor = backend.scalar(beta);

        // Precompute log(B(α, β)) for efficiency
        let log_beta_fn = backend.scalar(ln_beta(alpha, beta));

        Self {
            backend,
            alpha: alpha_tensor,
            beta: beta_tensor,
            log_beta_fn,
        }
    }

    /// Get the alpha parameter.
    #[must_use]
    pub const fn alpha(&self) -> &B::Tensor {
        &self.alpha
    }

    /// Get the beta parameter.
    #[must_use]
    pub const fn beta(&self) -> &B::Tensor {
        &self.beta
    }
}

impl<B: ComputeBackend> Distribution<B> for Beta<B> {
    fn sample<R: Rng>(&self, rng: &mut R) -> B::Tensor {
        let alpha = self.alpha.as_scalar();
        let beta = self.beta.as_scalar();
        let dist = RandBeta::<f64>::new(alpha, beta).expect("Valid beta parameters");
        self.backend.scalar(rng.sample(dist))
    }

    fn log_prob(&self, value: &B::Tensor) -> B::Tensor {
        let value_f64 = value.as_scalar();

        if value_f64 <= 0.0 || value_f64 >= 1.0 {
            self.backend.scalar(f64::NEG_INFINITY)
        } else {
            // log(pdf) = (α-1)log(x) + (β-1)log(1-x) - log(B(α,β))
            let one = self.backend.scalar(1.0);
            let alpha_minus_one = self.backend.sub(&self.alpha, &one);
            let beta_minus_one = self.backend.sub(&self.beta, &one);

            let log_x = self.backend.log(value);
            let one_minus_x = self.backend.sub(&one, value);
            let log_one_minus_x = self.backend.log(&one_minus_x);

            let term1 = self.backend.mul(&alpha_minus_one, &log_x);
            let term2 = self.backend.mul(&beta_minus_one, &log_one_minus_x);

            let sum = self.backend.add(&term1, &term2);
            self.backend.sub(&sum, &self.log_beta_fn)
        }
    }

    fn dist_info(&self) -> DistributionInfo {
        DistributionInfo::new("Beta", vec![self.alpha.as_scalar(), self.beta.as_scalar()])
    }
}

/// Gamma distribution.
///
/// Common for modeling waiting times and positive-valued data.
///
/// # Examples
///
/// ```rust
/// use aleator_core::distributions::{Gamma, Distribution};
/// use aleator_core::backend::{ComputeBackend, NativeBackend, TensorOps};
/// use rand::rng;
///
/// let backend = NativeBackend::<f64>::new();
/// // Model request processing time
/// let gamma = Gamma::new(backend.clone(), 2.0, 0.5);
/// let mut rng = rng();
/// let sample = gamma.sample(&mut rng);
/// assert!(sample.as_scalar() > 0.0);
/// ```
#[derive(Debug, Clone)]
pub struct Gamma<B: ComputeBackend> {
    backend: B,
    shape: B::Tensor,
    rate: B::Tensor,
    // Cached for log_prob computation
    log_normalizer: B::Tensor,
}

impl<B: ComputeBackend> Gamma<B> {
    /// Create a new gamma distribution.
    ///
    /// # Panics
    ///
    /// Panics if `shape <= 0` or `rate <= 0`.
    #[must_use]
    pub fn new(backend: B, shape: f64, rate: f64) -> Self {
        assert!(shape > 0.0, "Shape must be positive");
        assert!(rate > 0.0, "Rate must be positive");

        let shape_tensor = backend.scalar(shape);
        let rate_tensor = backend.scalar(rate);

        // Precompute log normalizer: shape * log(rate) - log(Γ(shape))
        let log_normalizer = backend.scalar(shape.mul_add(rate.ln(), -ln_gamma(shape)));

        Self {
            backend,
            shape: shape_tensor,
            rate: rate_tensor,
            log_normalizer,
        }
    }

    /// Get the shape parameter.
    #[must_use]
    pub const fn shape(&self) -> &B::Tensor {
        &self.shape
    }

    /// Get the rate parameter.
    #[must_use]
    pub const fn rate(&self) -> &B::Tensor {
        &self.rate
    }
}

impl<B: ComputeBackend> Distribution<B> for Gamma<B> {
    fn sample<R: Rng>(&self, rng: &mut R) -> B::Tensor {
        let shape = self.shape.as_scalar();
        let rate = self.rate.as_scalar();
        let scale = 1.0 / rate;
        let dist = RandGamma::<f64>::new(shape, scale).expect("Valid gamma parameters");
        self.backend.scalar(rng.sample(dist))
    }

    fn log_prob(&self, value: &B::Tensor) -> B::Tensor {
        let value_f64 = value.as_scalar();

        if value_f64 <= 0.0 {
            self.backend.scalar(f64::NEG_INFINITY)
        } else {
            // log(pdf) = (shape - 1) * log(x) - rate * x + log_normalizer
            let one = self.backend.scalar(1.0);
            let shape_minus_one = self.backend.sub(&self.shape, &one);
            let log_x = self.backend.log(value);
            let rate_x = self.backend.mul(&self.rate, value);

            let term1 = self.backend.mul(&shape_minus_one, &log_x);
            let term2 = self.backend.sub(&term1, &rate_x);
            self.backend.add(&term2, &self.log_normalizer)
        }
    }

    fn dist_info(&self) -> DistributionInfo {
        DistributionInfo::new("Gamma", vec![self.shape.as_scalar(), self.rate.as_scalar()])
    }
}

// Helper functions for special functions
fn ln_beta(a: f64, b: f64) -> f64 {
    ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b)
}

fn ln_gamma(x: f64) -> f64 {
    // Use Stirling's approximation with correction terms
    // This is accurate for x > 0.5
    if x < 0.5 {
        // Use reflection formula: ln(Γ(x)) = ln(π) - ln(sin(πx)) - ln(Γ(1-x))
        let pi_x = PI * x;
        (PI / pi_x.sin()).ln() - ln_gamma(1.0 - x)
    } else if x > 170.0 {
        // Simple Stirling's approximation for very large x
        let ln_2pi = (2.0 * PI).ln();
        0.5f64.mul_add(ln_2pi, (x - 0.5).mul_add(x.ln(), -x))
    } else {
        // Lanczos approximation for moderate x
        // Coefficients from Numerical Recipes
        const G: f64 = 7.0;
        const LANCZOS_COEF: [f64; 9] = [
            0.999_999_999_999_809_9,
            676.520_368_121_885_1,
            -1_259.139_216_722_402_9,
            771.323_428_777_653_1,
            -176.615_029_162_140_64,
            12.507_343_278_686_905,
            -0.138_571_095_265_720_12,
            9.984_369_578_019_572e-6,
            1.505_632_735_149_311e-7,
        ];

        let z = x - 1.0;
        let mut x_sum = LANCZOS_COEF[0];
        for (i, &coef) in LANCZOS_COEF.iter().enumerate().skip(1) {
            x_sum += coef / (z + i as f64);
        }

        let t = z + G + 0.5;
        let sqrt_2pi = (2.0 * PI).sqrt();
        ((z + 0.5).mul_add(t.ln(), -t)) + (sqrt_2pi * x_sum).ln()
    }
}
