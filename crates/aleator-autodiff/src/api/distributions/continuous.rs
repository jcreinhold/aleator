//! Continuous distributions that work with Value types.

use super::{DistInfo, ValueDistribution};
use crate::api::values::TrackedValue;
use fastrand::Rng;
use std::f64::consts::PI;

/// Normal (Gaussian) distribution with Value parameters.
///
/// This mirrors `aleator_core::distributions::Normal` but works with Value types.
/// Uses the same high-performance algorithms including ziggurat sampling.
#[derive(Clone, Debug)]
pub struct Normal {
    /// Mean of the distribution
    pub mean: TrackedValue,
    /// Standard deviation (must be positive)
    pub std: TrackedValue,
}

impl Normal {
    /// Create a new normal distribution.
    pub fn new(mean: impl Into<TrackedValue>, std: impl Into<TrackedValue>) -> Self {
        Self {
            mean: mean.into(),
            std: std.into(),
        }
    }
}

impl ValueDistribution for Normal {
    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        // For sampling, we need concrete f64 values
        // This is typically only called in execution mode
        let mean = self.mean.as_f64();
        let std = self.std.as_f64();

        // Use the same high-performance ziggurat algorithm as aleator-core
        // This is 3-4x faster than Box-Muller
        let z = aleator_core::sampling::rng::ziggurat_normal(rng);
        TrackedValue::immediate(z.mul_add(std, mean))
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        // This can work with both immediate and node values
        // In execution mode: immediate computation
        // In recording mode: would build graph nodes

        // For now, simplified implementation for execution mode
        if value.is_immediate() {
            let x = value.as_f64();
            let mean = self.mean.as_f64();
            let std = self.std.as_f64();

            let z = (x - mean) / std;
            let log_prob = 0.5f64.mul_add(-(2.0 * PI).ln(), (-0.5 * z).mul_add(z, -std.ln()));

            TrackedValue::immediate(log_prob)
        } else {
            // Graph-based log_prob computation for autodiff
            // log p(x | μ, σ) = -0.5 * log(2π) - log(σ) - 0.5 * ((x - μ) / σ)²

            use std::f64::consts::PI;

            let diff = value - self.mean;
            let z = diff / self.std;
            let z_squared = z * z;

            let log_2pi = TrackedValue::immediate((2.0 * PI).ln());
            let log_std = self.std.ln();
            let half_z_squared = TrackedValue::immediate(0.5) * z_squared;

            TrackedValue::immediate(-0.5) * log_2pi - log_std - half_z_squared
        }
    }

    fn dist_info(&self) -> DistInfo {
        DistInfo::new("Normal", vec![self.mean, self.std])
    }
}

/// Factory function for creating a normal distribution.
///
/// This mirrors `aleator_core::distributions::normal` but accepts Value types.
pub fn normal(mean: impl Into<TrackedValue>, std: impl Into<TrackedValue>) -> Normal {
    Normal::new(mean, std)
}

/// Gamma distribution with Value parameters.
#[derive(Clone, Debug)]
pub struct Gamma {
    /// Shape parameter (α > 0)
    pub shape: TrackedValue,
    /// Rate parameter (β > 0)
    pub rate: TrackedValue,
}

impl Gamma {
    /// Create a new gamma distribution.
    pub fn new(shape: impl Into<TrackedValue>, rate: impl Into<TrackedValue>) -> Self {
        Self {
            shape: shape.into(),
            rate: rate.into(),
        }
    }
}

impl ValueDistribution for Gamma {
    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        // Extract f64 values for sampling
        let shape = self.shape.as_f64();
        let rate = self.rate.as_f64();
        let scale = 1.0 / rate; // aleator-core uses scale parameterization

        // Use the same high-performance algorithm as aleator-core
        let sample = aleator_core::sampling::rng::gamma_with_rng(shape, scale, rng);
        TrackedValue::immediate(sample)
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        if value.is_immediate() {
            let x = value.as_f64();
            let shape = self.shape.as_f64();
            let rate = self.rate.as_f64();

            if x <= 0.0 {
                return TrackedValue::immediate(f64::NEG_INFINITY);
            }

            let log_prob = rate.mul_add(-x, shape.mul_add(rate.ln(), (shape - 1.0) * x.ln()))
                - aleator_core::math::log_gamma(shape);

            TrackedValue::immediate(log_prob)
        } else {
            // Graph-based log_prob computation for autodiff
            // log p(x | shape, rate) = shape * log(rate) + (shape - 1) * log(x) - rate * x - log Γ(shape)

            let log_x = value.ln();
            let log_rate = self.rate.ln();
            let shape_minus_one = self.shape - TrackedValue::immediate(1.0);

            let first_term = self.shape * log_rate;
            let second_term = shape_minus_one * log_x;
            let third_term = self.rate * value;

            // For log_gamma, we can now compute it exactly for both immediate and graph nodes
            let log_gamma_val = self.shape.log_gamma();

            first_term + second_term - third_term - log_gamma_val
        }
    }

    fn dist_info(&self) -> DistInfo {
        DistInfo::new("Gamma", vec![self.shape, self.rate])
    }
}

/// Factory function for creating a gamma distribution.
pub fn gamma(shape: impl Into<TrackedValue>, rate: impl Into<TrackedValue>) -> Gamma {
    Gamma::new(shape, rate)
}

/// Beta distribution with Value parameters.
#[derive(Clone, Debug)]
pub struct Beta {
    /// First shape parameter (α > 0)
    pub alpha: TrackedValue,
    /// Second shape parameter (β > 0)
    pub beta: TrackedValue,
}

impl Beta {
    /// Create a new beta distribution.
    pub fn new(alpha: impl Into<TrackedValue>, beta: impl Into<TrackedValue>) -> Self {
        Self {
            alpha: alpha.into(),
            beta: beta.into(),
        }
    }
}

impl ValueDistribution for Beta {
    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let alpha = self.alpha.as_f64();
        let beta_param = self.beta.as_f64();

        // Use the same high-performance algorithm as aleator-core
        // This includes optimizations for special cases and Cheng's BB algorithm
        let sample = aleator_core::sampling::rng::beta_with_rng(alpha, beta_param, rng);
        TrackedValue::immediate(sample)
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        if value.is_immediate() {
            let x = value.as_f64();
            let alpha = self.alpha.as_f64();
            let beta_param = self.beta.as_f64();

            if x <= 0.0 || x >= 1.0 {
                return TrackedValue::immediate(f64::NEG_INFINITY);
            }

            use aleator_core::math::log_beta;
            let log_beta_val = log_beta(alpha, beta_param);
            let log_prob = (alpha - 1.0).mul_add(x.ln(), (beta_param - 1.0) * (1.0 - x).ln()) - log_beta_val;

            TrackedValue::immediate(log_prob)
        } else {
            // Graph-based log_prob computation for autodiff
            // log p(x | α, β) = (α - 1) * log(x) + (β - 1) * log(1 - x) - log B(α, β)

            // For graph nodes, we can't check bounds at compile time,
            // so we trust that transforms keep values in valid range

            let log_x = value.ln();
            let one_minus_x = TrackedValue::immediate(1.0) - value;
            let log_one_minus_x = one_minus_x.ln();

            let alpha_minus_one = self.alpha - TrackedValue::immediate(1.0);
            let beta_minus_one = self.beta - TrackedValue::immediate(1.0);

            let first_term = alpha_minus_one * log_x;
            let second_term = beta_minus_one * log_one_minus_x;

            // For log_beta function, use the identity:
            // log B(α, β) = log Γ(α) + log Γ(β) - log Γ(α + β)
            // Now we can compute this exactly for both immediate and graph nodes
            let log_gamma_alpha = self.alpha.log_gamma();
            let log_gamma_beta = self.beta.log_gamma();
            let alpha_plus_beta = self.alpha + self.beta;
            let log_gamma_alpha_plus_beta = alpha_plus_beta.log_gamma();
            let log_beta_val = log_gamma_alpha + log_gamma_beta - log_gamma_alpha_plus_beta;

            first_term + second_term - log_beta_val
        }
    }

    fn dist_info(&self) -> DistInfo {
        DistInfo::new("Beta", vec![self.alpha, self.beta])
    }
}

/// Factory function for creating a beta distribution.
pub fn beta(alpha: impl Into<TrackedValue>, beta: impl Into<TrackedValue>) -> Beta {
    Beta::new(alpha, beta)
}

/// Uniform distribution with Value parameters.
#[derive(Clone, Debug)]
pub struct Uniform {
    /// Minimum value (inclusive)
    pub min: TrackedValue,
    /// Maximum value (exclusive)
    pub max: TrackedValue,
}

impl Uniform {
    /// Create a new uniform distribution.
    pub fn new(min: impl Into<TrackedValue>, max: impl Into<TrackedValue>) -> Self {
        Self {
            min: min.into(),
            max: max.into(),
        }
    }
}

impl ValueDistribution for Uniform {
    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let min = self.min.as_f64();
        let max = self.max.as_f64();

        TrackedValue::immediate((max - min).mul_add(rng.f64(), min))
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        if value.is_immediate() {
            let x = value.as_f64();
            let min = self.min.as_f64();
            let max = self.max.as_f64();

            if x >= min && x < max {
                TrackedValue::immediate(-(max - min).ln())
            } else {
                TrackedValue::immediate(f64::NEG_INFINITY)
            }
        } else {
            // Graph-based log_prob computation for autodiff
            // log p(x | min, max) = -log(max - min) if min ≤ x < max, else -∞

            // For graph mode, we can't check bounds at compile time, so we assume
            // the transform keeps values in valid range and compute -log(max - min)
            let range = self.max - self.min;
            let log_range = range.ln();
            -log_range
        }
    }

    fn dist_info(&self) -> DistInfo {
        DistInfo::new("Uniform", vec![self.min, self.max])
    }
}

/// Factory function for creating a uniform distribution.
pub fn uniform(min: impl Into<TrackedValue>, max: impl Into<TrackedValue>) -> Uniform {
    Uniform::new(min, max)
}

/// Inverse Gamma distribution with Value parameters.
#[derive(Clone, Debug)]
pub struct InverseGamma {
    /// Shape parameter (α > 0)
    pub shape: TrackedValue,
    /// Rate parameter (β > 0)
    pub rate: TrackedValue,
}

impl InverseGamma {
    /// Create a new inverse gamma distribution.
    pub fn new(shape: impl Into<TrackedValue>, rate: impl Into<TrackedValue>) -> Self {
        Self {
            shape: shape.into(),
            rate: rate.into(),
        }
    }
}

impl ValueDistribution for InverseGamma {
    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let shape = self.shape.as_f64();
        let rate = self.rate.as_f64();

        // Sample from InverseGamma via 1/Gamma relationship
        let gamma_sample = aleator_core::sampling::rng::gamma_with_rng(shape, 1.0 / rate, rng);
        TrackedValue::immediate(1.0 / gamma_sample)
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        if value.is_immediate() {
            let x = value.as_f64();
            let shape = self.shape.as_f64();
            let rate = self.rate.as_f64();

            if x <= 0.0 {
                return TrackedValue::immediate(f64::NEG_INFINITY);
            }

            let log_prob = (shape + 1.0)
                .mul_add(-x.ln(), shape.mul_add(rate.ln(), -aleator_core::math::log_gamma(shape)))
                - rate / x;

            TrackedValue::immediate(log_prob)
        } else {
            // Graph-based computation
            let log_x = value.ln();
            let log_rate = self.rate.ln();
            let shape_plus_one = self.shape + TrackedValue::immediate(1.0);

            let first_term = self.shape * log_rate;
            let second_term = self.shape.log_gamma();
            let third_term = shape_plus_one * log_x;
            let fourth_term = self.rate / value;

            first_term - second_term - third_term - fourth_term
        }
    }

    fn dist_info(&self) -> DistInfo {
        DistInfo::new("InverseGamma", vec![self.shape, self.rate])
    }
}

/// Factory function for creating an inverse gamma distribution.
pub fn inverse_gamma(shape: impl Into<TrackedValue>, rate: impl Into<TrackedValue>) -> InverseGamma {
    InverseGamma::new(shape, rate)
}

/// Half-Cauchy distribution with Value parameter.
#[derive(Clone, Debug)]
pub struct HalfCauchy {
    /// Scale parameter (γ > 0)
    pub scale: TrackedValue,
}

impl HalfCauchy {
    /// Create a new half-Cauchy distribution.
    pub fn new(scale: impl Into<TrackedValue>) -> Self {
        Self { scale: scale.into() }
    }
}

impl ValueDistribution for HalfCauchy {
    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let scale = self.scale.as_f64();

        // Use inverse transform method: scale * tan(π*u/2)
        let u = rng.f64();
        let sample = scale * (std::f64::consts::FRAC_PI_2 * u).tan();
        TrackedValue::immediate(sample)
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        const LOG_2_OVER_PI: f64 = -0.451_582_705_289_454_8;

        if value.is_immediate() {
            let x = value.as_f64();
            let scale = self.scale.as_f64();

            if x < 0.0 {
                return TrackedValue::immediate(f64::NEG_INFINITY);
            }

            let log_prob = LOG_2_OVER_PI + scale.ln() - scale.mul_add(scale, x * x).ln();
            TrackedValue::immediate(log_prob)
        } else {
            // Graph-based computation
            let log_scale = self.scale.ln();
            let scale_squared = self.scale * self.scale;
            let x_squared = value * value;
            let sum = scale_squared + x_squared;
            let log_sum = sum.ln();

            TrackedValue::immediate(LOG_2_OVER_PI) + log_scale - log_sum
        }
    }

    fn dist_info(&self) -> DistInfo {
        DistInfo::new("HalfCauchy", vec![self.scale])
    }
}

/// Factory function for creating a half-Cauchy distribution.
pub fn half_cauchy(scale: impl Into<TrackedValue>) -> HalfCauchy {
    HalfCauchy::new(scale)
}

/// Chi-square distribution with Value parameter.
#[derive(Clone, Debug)]
pub struct ChiSquare {
    /// Degrees of freedom (k > 0)
    pub df: TrackedValue,
}

impl ChiSquare {
    /// Create a new chi-square distribution.
    pub fn new(df: impl Into<TrackedValue>) -> Self {
        Self { df: df.into() }
    }
}

impl ValueDistribution for ChiSquare {
    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let df = self.df.as_f64();

        // Chi-square(k) is Gamma(k/2, 1/2)
        let shape = df / 2.0;
        let scale = 2.0;
        let sample = aleator_core::sampling::rng::gamma_with_rng(shape, scale, rng);
        TrackedValue::immediate(sample)
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        // Chi-square(k) is Gamma(k/2, 1/2)
        let half_df = self.df / TrackedValue::immediate(2.0);

        // Use Gamma log_prob formula
        if value.is_immediate() {
            let x = value.as_f64();
            let shape = half_df.as_f64();

            if x <= 0.0 {
                return TrackedValue::immediate(f64::NEG_INFINITY);
            }

            let log_prob = (shape - 1.0).mul_add(
                x.ln(),
                (-shape).mul_add(std::f64::consts::LN_2, -aleator_core::math::log_gamma(shape)),
            ) - x / 2.0;

            TrackedValue::immediate(log_prob)
        } else {
            // Graph-based computation using Gamma relationship
            let shape = half_df;
            let log_x = value.ln();
            let shape_minus_one = shape - TrackedValue::immediate(1.0);

            let first_term = shape * TrackedValue::immediate(-std::f64::consts::LN_2);
            let second_term = shape.log_gamma();
            let third_term = shape_minus_one * log_x;
            let fourth_term = value / TrackedValue::immediate(2.0);

            first_term - second_term + third_term - fourth_term
        }
    }

    fn dist_info(&self) -> DistInfo {
        DistInfo::new("ChiSquare", vec![self.df])
    }
}

/// Factory function for creating a chi-square distribution.
pub fn chi_square(df: impl Into<TrackedValue>) -> ChiSquare {
    ChiSquare::new(df)
}

/// Student's t-distribution with Value parameter.
#[derive(Clone, Debug)]
pub struct StudentT {
    /// Degrees of freedom (ν > 0)
    pub df: TrackedValue,
}

impl StudentT {
    /// Create a new Student's t-distribution.
    pub fn new(df: impl Into<TrackedValue>) -> Self {
        Self { df: df.into() }
    }
}

impl ValueDistribution for StudentT {
    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let df = self.df.as_f64();

        // Sample using the standard method: Z / sqrt(Y/df)
        // where Z ~ N(0,1) and Y ~ ChiSquare(df)
        let z = aleator_core::sampling::rng::ziggurat_normal(rng);
        let y = aleator_core::sampling::rng::gamma_with_rng(df / 2.0, 2.0, rng);
        let sample = z / (y / df).sqrt();

        TrackedValue::immediate(sample)
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        if value.is_immediate() {
            let x = value.as_f64();
            let df = self.df.as_f64();

            let log_prob = f64::midpoint(df, 1.0).mul_add(
                -(x * x / df).ln_1p(),
                0.5f64.mul_add(
                    -(df * PI).ln(),
                    aleator_core::math::log_gamma(f64::midpoint(df, 1.0)) - aleator_core::math::log_gamma(df / 2.0),
                ),
            );

            TrackedValue::immediate(log_prob)
        } else {
            // Graph-based computation
            let df_plus_one = self.df + TrackedValue::immediate(1.0);
            let half_df = self.df / TrackedValue::immediate(2.0);
            let half_df_plus_one = df_plus_one / TrackedValue::immediate(2.0);

            let first_term = half_df_plus_one.log_gamma();
            let second_term = half_df.log_gamma();
            let third_term = TrackedValue::immediate(0.5) * (self.df * TrackedValue::immediate(PI)).ln();

            let x_squared = value * value;
            let inner_term = TrackedValue::immediate(1.0) + x_squared / self.df;
            let fourth_term = half_df_plus_one * inner_term.ln();

            first_term - second_term - third_term - fourth_term
        }
    }

    fn dist_info(&self) -> DistInfo {
        DistInfo::new("StudentT", vec![self.df])
    }
}

/// Factory function for creating a Student's t-distribution.
pub fn student_t(df: impl Into<TrackedValue>) -> StudentT {
    StudentT::new(df)
}

/// Lognormal distribution with Value parameters.
#[derive(Clone, Debug)]
pub struct Lognormal {
    /// Mean of the underlying normal distribution
    pub mu: TrackedValue,
    /// Standard deviation of the underlying normal distribution
    pub sigma: TrackedValue,
}

impl Lognormal {
    /// Create a new lognormal distribution.
    pub fn new(mu: impl Into<TrackedValue>, sigma: impl Into<TrackedValue>) -> Self {
        Self {
            mu: mu.into(),
            sigma: sigma.into(),
        }
    }
}

impl ValueDistribution for Lognormal {
    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let mu = self.mu.as_f64();
        let sigma = self.sigma.as_f64();

        // Sample from normal and exponentiate
        let z = aleator_core::sampling::rng::ziggurat_normal(rng);
        let normal_sample = z.mul_add(sigma, mu);
        TrackedValue::immediate(normal_sample.exp())
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        if value.is_immediate() {
            let x = value.as_f64();
            let mu = self.mu.as_f64();
            let sigma = self.sigma.as_f64();

            if x <= 0.0 {
                return TrackedValue::immediate(f64::NEG_INFINITY);
            }

            let log_x = x.ln();
            let z = (log_x - mu) / sigma;
            let log_prob = (0.5 * z).mul_add(-z, 0.5f64.mul_add(-(2.0 * PI).ln(), -log_x - sigma.ln()));

            TrackedValue::immediate(log_prob)
        } else {
            // Graph-based computation
            let log_x = value.ln();
            let diff = log_x - self.mu;
            let z = diff / self.sigma;
            let z_squared = z * z;

            let first_term = -log_x;
            let second_term = self.sigma.ln();
            let third_term = TrackedValue::immediate(0.5 * (2.0 * PI).ln());
            let fourth_term = TrackedValue::immediate(0.5) * z_squared;

            first_term - second_term - third_term - fourth_term
        }
    }

    fn dist_info(&self) -> DistInfo {
        DistInfo::new("Lognormal", vec![self.mu, self.sigma])
    }
}

/// Factory function for creating a lognormal distribution.
pub fn lognormal(mu: impl Into<TrackedValue>, sigma: impl Into<TrackedValue>) -> Lognormal {
    Lognormal::new(mu, sigma)
}

/// Laplace distribution with Value parameters.
#[derive(Clone, Debug)]
pub struct Laplace {
    /// Location parameter (μ)
    pub location: TrackedValue,
    /// Scale parameter (b > 0)
    pub scale: TrackedValue,
}

impl Laplace {
    /// Create a new Laplace distribution.
    pub fn new(location: impl Into<TrackedValue>, scale: impl Into<TrackedValue>) -> Self {
        Self {
            location: location.into(),
            scale: scale.into(),
        }
    }
}

impl ValueDistribution for Laplace {
    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let location = self.location.as_f64();
        let scale = self.scale.as_f64();

        // Use inverse transform method
        let u = rng.f64() - 0.5;
        let sample = (scale * u.signum()).mul_add(-2.0f64.mul_add(-u.abs(), 1.0).ln(), location);
        TrackedValue::immediate(sample)
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        if value.is_immediate() {
            let x = value.as_f64();
            let location = self.location.as_f64();
            let scale = self.scale.as_f64();

            let log_prob = -(2.0 * scale).ln() - (x - location).abs() / scale;
            TrackedValue::immediate(log_prob)
        } else {
            // Graph-based computation
            let diff = value - self.location;
            // For abs in graph mode, we use sqrt(x^2) as a differentiable approximation
            let abs_diff = (diff * diff).sqrt();
            let log_2scale = (TrackedValue::immediate(2.0) * self.scale).ln();

            -log_2scale - abs_diff / self.scale
        }
    }

    fn dist_info(&self) -> DistInfo {
        DistInfo::new("Laplace", vec![self.location, self.scale])
    }
}

/// Factory function for creating a Laplace distribution.
pub fn laplace(location: impl Into<TrackedValue>, scale: impl Into<TrackedValue>) -> Laplace {
    Laplace::new(location, scale)
}

/// Cauchy distribution with Value parameters.
#[derive(Clone, Debug)]
pub struct Cauchy {
    /// Location parameter (x₀)
    pub location: TrackedValue,
    /// Scale parameter (γ > 0)
    pub scale: TrackedValue,
}

impl Cauchy {
    /// Create a new Cauchy distribution.
    pub fn new(location: impl Into<TrackedValue>, scale: impl Into<TrackedValue>) -> Self {
        Self {
            location: location.into(),
            scale: scale.into(),
        }
    }
}

impl ValueDistribution for Cauchy {
    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let location = self.location.as_f64();
        let scale = self.scale.as_f64();

        // Use inverse transform method
        let u = rng.f64();
        let sample = scale.mul_add((PI * (u - 0.5)).tan(), location);
        TrackedValue::immediate(sample)
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        if value.is_immediate() {
            let x = value.as_f64();
            let location = self.location.as_f64();
            let scale = self.scale.as_f64();

            let z = (x - location) / scale;
            let log_prob = -(PI * scale).ln() - z.mul_add(z, 1.0).ln();
            TrackedValue::immediate(log_prob)
        } else {
            // Graph-based computation
            let diff = value - self.location;
            let z = diff / self.scale;
            let z_squared = z * z;
            let one_plus_z_squared = TrackedValue::immediate(1.0) + z_squared;

            let log_pi_scale = (TrackedValue::immediate(PI) * self.scale).ln();
            -log_pi_scale - one_plus_z_squared.ln()
        }
    }

    fn dist_info(&self) -> DistInfo {
        DistInfo::new("Cauchy", vec![self.location, self.scale])
    }
}

/// Factory function for creating a Cauchy distribution.
pub fn cauchy(location: impl Into<TrackedValue>, scale: impl Into<TrackedValue>) -> Cauchy {
    Cauchy::new(location, scale)
}

/// Logistic distribution with Value parameters.
#[derive(Clone, Debug)]
pub struct Logistic {
    /// Location parameter (μ)
    pub location: TrackedValue,
    /// Scale parameter (s > 0)
    pub scale: TrackedValue,
}

impl Logistic {
    /// Create a new logistic distribution.
    pub fn new(location: impl Into<TrackedValue>, scale: impl Into<TrackedValue>) -> Self {
        Self {
            location: location.into(),
            scale: scale.into(),
        }
    }
}

impl ValueDistribution for Logistic {
    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let location = self.location.as_f64();
        let scale = self.scale.as_f64();

        // Use inverse transform method
        let u = rng.f64();
        let sample = scale.mul_add((u / (1.0 - u)).ln(), location);
        TrackedValue::immediate(sample)
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        if value.is_immediate() {
            let x = value.as_f64();
            let location = self.location.as_f64();
            let scale = self.scale.as_f64();

            let z = (x - location) / scale;
            let exp_neg_z = (-z).exp();
            let log_prob = 2.0f64.mul_add(-exp_neg_z.ln_1p(), -z - scale.ln());
            TrackedValue::immediate(log_prob)
        } else {
            // Graph-based computation
            let diff = value - self.location;
            let z = diff / self.scale;
            let exp_neg_z = (-z).exp();
            let one_plus_exp = TrackedValue::immediate(1.0) + exp_neg_z;

            -z - self.scale.ln() - TrackedValue::immediate(2.0) * one_plus_exp.ln()
        }
    }

    fn dist_info(&self) -> DistInfo {
        DistInfo::new("Logistic", vec![self.location, self.scale])
    }
}

/// Factory function for creating a logistic distribution.
pub fn logistic(location: impl Into<TrackedValue>, scale: impl Into<TrackedValue>) -> Logistic {
    Logistic::new(location, scale)
}

/// Weibull distribution with Value parameters.
#[derive(Clone, Debug)]
pub struct Weibull {
    /// Shape parameter (k > 0)
    pub shape: TrackedValue,
    /// Scale parameter (λ > 0)
    pub scale: TrackedValue,
}

impl Weibull {
    /// Create a new Weibull distribution.
    pub fn new(shape: impl Into<TrackedValue>, scale: impl Into<TrackedValue>) -> Self {
        Self {
            shape: shape.into(),
            scale: scale.into(),
        }
    }
}

impl ValueDistribution for Weibull {
    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let shape = self.shape.as_f64();
        let scale = self.scale.as_f64();

        // Use inverse transform method
        let u = rng.f64();
        let sample = scale * (-u.ln()).powf(1.0 / shape);
        TrackedValue::immediate(sample)
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        if value.is_immediate() {
            let x = value.as_f64();
            let shape = self.shape.as_f64();
            let scale = self.scale.as_f64();

            if x < 0.0 {
                return TrackedValue::immediate(f64::NEG_INFINITY);
            }

            let z = x / scale;
            let log_prob = (shape - 1.0).mul_add(x.ln(), shape.mul_add(-scale.ln(), shape.ln())) - z.powf(shape);
            TrackedValue::immediate(log_prob)
        } else {
            // Graph-based computation
            let log_shape = self.shape.ln();
            let log_scale = self.scale.ln();
            let log_x = value.ln();

            let z = value / self.scale;
            let z_to_shape = z.powf(self.shape);

            let first_term = log_shape;
            let second_term = self.shape * log_scale;
            let third_term = (self.shape - TrackedValue::immediate(1.0)) * log_x;

            first_term - second_term + third_term - z_to_shape
        }
    }

    fn dist_info(&self) -> DistInfo {
        DistInfo::new("Weibull", vec![self.shape, self.scale])
    }
}

/// Factory function for creating a Weibull distribution.
pub fn weibull(shape: impl Into<TrackedValue>, scale: impl Into<TrackedValue>) -> Weibull {
    Weibull::new(shape, scale)
}

/// F-distribution with Value parameters.
#[derive(Clone, Debug)]
pub struct FDistribution {
    /// First degrees of freedom (d1 > 0)
    pub df1: TrackedValue,
    /// Second degrees of freedom (d2 > 0)
    pub df2: TrackedValue,
}

impl FDistribution {
    /// Create a new F-distribution.
    pub fn new(df1: impl Into<TrackedValue>, df2: impl Into<TrackedValue>) -> Self {
        Self {
            df1: df1.into(),
            df2: df2.into(),
        }
    }
}

impl ValueDistribution for FDistribution {
    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let df1 = self.df1.as_f64();
        let df2 = self.df2.as_f64();

        // F(d1, d2) = (X1/d1) / (X2/d2) where X1 ~ ChiSquare(d1), X2 ~ ChiSquare(d2)
        let x1 = aleator_core::sampling::rng::gamma_with_rng(df1 / 2.0, 2.0, rng);
        let x2 = aleator_core::sampling::rng::gamma_with_rng(df2 / 2.0, 2.0, rng);
        let sample = (x1 / df1) / (x2 / df2);

        TrackedValue::immediate(sample)
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        if value.is_immediate() {
            let x = value.as_f64();
            let df1 = self.df1.as_f64();
            let df2 = self.df2.as_f64();

            if x <= 0.0 {
                return TrackedValue::immediate(f64::NEG_INFINITY);
            }

            let log_prob = f64::midpoint(df1, df2).mul_add(
                -df1.mul_add(x, df2).ln(),
                (df1 / 2.0 - 1.0).mul_add(
                    x.ln(),
                    (0.5 * df1).mul_add(df1.ln(), 0.5 * df2 * df2.ln())
                        + aleator_core::math::log_gamma(f64::midpoint(df1, df2))
                        - aleator_core::math::log_gamma(df1 / 2.0)
                        - aleator_core::math::log_gamma(df2 / 2.0),
                ),
            );

            TrackedValue::immediate(log_prob)
        } else {
            // Graph-based computation
            let half_df1 = self.df1 / TrackedValue::immediate(2.0);
            let half_df2 = self.df2 / TrackedValue::immediate(2.0);
            let half_sum = (self.df1 + self.df2) / TrackedValue::immediate(2.0);

            let first_term = TrackedValue::immediate(0.5) * self.df1 * self.df1.ln();
            let second_term = TrackedValue::immediate(0.5) * self.df2 * self.df2.ln();
            let third_term = half_sum.log_gamma();
            let fourth_term = half_df1.log_gamma();
            let fifth_term = half_df2.log_gamma();
            let sixth_term = (half_df1 - TrackedValue::immediate(1.0)) * value.ln();
            let seventh_term = half_sum * (self.df2 + self.df1 * value).ln();

            first_term + second_term + third_term - fourth_term - fifth_term + sixth_term - seventh_term
        }
    }

    fn dist_info(&self) -> DistInfo {
        DistInfo::new("FDistribution", vec![self.df1, self.df2])
    }
}

/// Factory function for creating an F-distribution.
pub fn f_distribution(df1: impl Into<TrackedValue>, df2: impl Into<TrackedValue>) -> FDistribution {
    FDistribution::new(df1, df2)
}

/// Exponential distribution with Value parameter.
///
/// This is a special case of the Gamma distribution with shape = 1.
#[derive(Clone, Debug)]
pub struct Exponential {
    /// Rate parameter (λ > 0)
    pub rate: TrackedValue,
}

impl Exponential {
    /// Create a new exponential distribution.
    pub fn new(rate: impl Into<TrackedValue>) -> Self {
        Self { rate: rate.into() }
    }
}

impl ValueDistribution for Exponential {
    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let rate = self.rate.as_f64();

        // Use inverse transform method
        let u = rng.f64();
        let sample = -u.ln() / rate;
        TrackedValue::immediate(sample)
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        if value.is_immediate() {
            let x = value.as_f64();
            let rate = self.rate.as_f64();

            if x < 0.0 {
                return TrackedValue::immediate(f64::NEG_INFINITY);
            }

            TrackedValue::immediate(rate.mul_add(-x, rate.ln()))
        } else {
            // Graph-based computation
            self.rate.ln() - self.rate * value
        }
    }

    fn dist_info(&self) -> DistInfo {
        DistInfo::new("Exponential", vec![self.rate])
    }
}

/// Factory function for creating an exponential distribution.
pub fn exponential(rate: impl Into<TrackedValue>) -> Exponential {
    Exponential::new(rate)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_normal_with_immediate_values() {
        let dist = normal(0.0, 1.0);

        // Check that parameters are stored correctly
        assert_relative_eq!(dist.mean.as_f64(), 0.0);
        assert_relative_eq!(dist.std.as_f64(), 1.0);

        // Test log probability computation
        let log_prob = dist.log_prob(TrackedValue::immediate(0.0));
        let expected = -0.5 * (2.0 * PI).ln();
        assert!((log_prob.as_f64() - expected).abs() < 1e-10);

        // Test sampling (just ensure it doesn't panic)
        let mut rng = Rng::new();
        let _sample = dist.sample(&mut rng);
    }

    #[test]
    fn test_gamma_with_value_parameters() {
        let shape = TrackedValue::immediate(2.0);
        let rate = TrackedValue::immediate(1.0);
        let dist = gamma(shape, rate);

        // Check parameters
        assert_relative_eq!(dist.shape.as_f64(), 2.0);
        assert_relative_eq!(dist.rate.as_f64(), 1.0);

        // Test log probability for valid value
        let log_prob = dist.log_prob(TrackedValue::immediate(1.0));
        assert!(log_prob.as_f64().is_finite());

        // Test log probability for invalid value (should be -infinity)
        let log_prob_invalid = dist.log_prob(TrackedValue::immediate(-1.0));
        assert_relative_eq!(log_prob_invalid.as_f64(), f64::NEG_INFINITY);
    }

    #[test]
    fn test_beta_distribution() {
        let dist = beta(2.0, 3.0);

        // Test log probability for valid value in [0, 1]
        let log_prob = dist.log_prob(TrackedValue::immediate(0.5));
        assert!(log_prob.as_f64().is_finite());

        // Test log probability for values outside [0, 1]
        assert_eq!(dist.log_prob(TrackedValue::immediate(-0.1)).as_f64(), f64::NEG_INFINITY);
        assert_eq!(dist.log_prob(TrackedValue::immediate(1.1)).as_f64(), f64::NEG_INFINITY);

        // Test sampling produces values in [0, 1]
        let mut rng = Rng::new();
        for _ in 0..10 {
            let sample = dist.sample(&mut rng).as_f64();
            assert!((0.0..=1.0).contains(&sample));
        }
    }

    #[test]
    fn test_uniform_distribution() {
        let dist = uniform(0.0, 10.0);

        // Test log probability for value in range
        let log_prob = dist.log_prob(TrackedValue::immediate(5.0));
        let expected = -(10.0_f64).ln();
        assert!((log_prob.as_f64() - expected).abs() < 1e-10);

        // Test log probability for values outside range
        assert_eq!(dist.log_prob(TrackedValue::immediate(-1.0)).as_f64(), f64::NEG_INFINITY);
        assert_eq!(dist.log_prob(TrackedValue::immediate(11.0)).as_f64(), f64::NEG_INFINITY);

        // Test sampling produces values in range
        let mut rng = Rng::new();
        for _ in 0..10 {
            let sample = dist.sample(&mut rng).as_f64();
            assert!((0.0..10.0).contains(&sample));
        }
    }
}
