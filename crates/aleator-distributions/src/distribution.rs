//! Unified distribution type using algebraic data types.
//!
//! This module provides a single Distribution enum that replaces the previous
//! proliferation of distribution structs, params types, and trait implementations.
//! Following "Simple Made Easy" principles, we've untangled the complected concerns
//! into one simple data type with operations as methods.

use crate::sampling::rng::{beta_with_rng, gamma_marsaglia_tsang_with_rng, ziggurat_normal};
use aleator_math::special::{beta::log_beta, gamma::log_gamma};
use core::f64::consts::PI;
use fastrand::Rng;

/// A probability distribution.
///
/// This enum represents all supported distributions as a simple algebraic data type.
/// Each variant stores only the essential parameters needed for the distribution.
///
/// # Design Philosophy
///
/// We use an enum instead of traits and structs because:
/// - **Simplicity**: One type to understand, not 80+ structures
/// - **Performance**: Enum dispatch is fast, no vtable overhead
/// - **Maintainability**: Add distributions in one place
/// - **Type Safety**: Exhaustive pattern matching ensures completeness
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Distribution {
    // Continuous distributions
    Normal { mean: f64, std: f64 },
    Beta { alpha: f64, beta: f64 },
    Gamma { shape: f64, rate: f64 },
    Uniform { min: f64, max: f64 },
    StudentT { df: f64 },
    LogNormal { mu: f64, sigma: f64 },
    Laplace { location: f64, scale: f64 },
    Cauchy { location: f64, scale: f64 },
    HalfCauchy { scale: f64 },
    ChiSquare { df: f64 },
    FDistribution { df1: f64, df2: f64 },
    InverseGamma { shape: f64, rate: f64 },
    Logistic { location: f64, scale: f64 },
    Weibull { shape: f64, scale: f64 },

    // Discrete distributions
    Bernoulli { p: f64 },
    Binomial { n: u32, p: f64 },
    DiscreteUniform { min: i32, max: i32 },
    Geometric { p: f64 },
    NegativeBinomial { r: f64, p: f64 },
}

impl Distribution {
    /// Sample a value from this distribution.
    #[allow(clippy::arithmetic_side_effects)] // Distribution sampling requires arithmetic
    #[allow(clippy::float_cmp)] // Exact float comparison for discrete distributions
    pub fn sample(&self, rng: &mut Rng) -> f64 {
        match *self {
            // Continuous distributions
            Self::Normal { mean, std } => {
                let z = ziggurat_normal(rng);
                z.mul_add(std, mean)
            }

            Self::Beta { alpha, beta } => beta_with_rng(alpha, beta, rng),

            Self::Gamma { shape, rate } => gamma_marsaglia_tsang_with_rng(shape, rng) / rate,

            Self::Uniform { min, max } => rng.f64().mul_add(max - min, min),

            Self::StudentT { df } => {
                let normal = ziggurat_normal(rng);
                let chi2 = (0..df as usize)
                    .map(|_| {
                        let n = ziggurat_normal(rng);
                        n * n
                    })
                    .sum::<f64>();
                normal / (chi2 / df).sqrt()
            }

            Self::LogNormal { mu, sigma } => {
                let normal = ziggurat_normal(rng);
                sigma.mul_add(normal, mu).exp()
            }

            Self::Laplace { location, scale } => {
                let u = rng.f64() - 0.5;
                (scale * u.signum()).mul_add(-2.0f64.mul_add(-u.abs(), 1.0).ln(), location)
            }

            Self::Cauchy { location, scale } => {
                let u = rng.f64();
                scale.mul_add((PI * (u - 0.5)).tan(), location)
            }

            Self::HalfCauchy { scale } => {
                let u = rng.f64();
                scale * (PI * u / 2.0).tan()
            }

            Self::ChiSquare { df } => {
                // Chi-square(df) = Gamma(df/2, 0.5)
                gamma_marsaglia_tsang_with_rng(df / 2.0, rng) / 0.5
            }

            Self::FDistribution { df1, df2 } => {
                let chi1 = (0..df1 as usize)
                    .map(|_| {
                        let n = ziggurat_normal(rng);
                        n * n
                    })
                    .sum::<f64>();
                let chi2 = (0..df2 as usize)
                    .map(|_| {
                        let n = ziggurat_normal(rng);
                        n * n
                    })
                    .sum::<f64>();
                (chi1 / df1) / (chi2 / df2)
            }

            Self::InverseGamma { shape, rate } => rate / gamma_marsaglia_tsang_with_rng(shape, rng),

            Self::Logistic { location, scale } => {
                let u = rng.f64();
                scale.mul_add((u / (1.0 - u)).ln(), location)
            }

            Self::Weibull { shape, scale } => scale * (-rng.f64().ln()).powf(1.0 / shape),

            // Discrete distributions
            Self::Bernoulli { p } => {
                if rng.f64() < p {
                    1.0
                } else {
                    0.0
                }
            }

            Self::Binomial { n, p } => (0..n).filter(|_| rng.f64() < p).count() as f64,

            Self::DiscreteUniform { min, max } => f64::from(rng.i32(min..=max)),

            Self::Geometric { p } => rng.f64().log(1.0 - p).floor() + 1.0,

            Self::NegativeBinomial { r, p } => {
                // Use gamma-poisson mixture
                let lambda = gamma_marsaglia_tsang_with_rng(r, rng) * (1.0 - p) / p;
                // Simple Knuth algorithm for Poisson sampling
                if lambda < 30.0 {
                    let l = (-lambda).exp();
                    let mut k = 0;
                    let mut prod = 1.0;
                    loop {
                        prod *= rng.f64();
                        if prod <= l {
                            break;
                        }
                        k += 1;
                    }
                    f64::from(k)
                } else {
                    // For large lambda, use normal approximation
                    let z = ziggurat_normal(rng);
                    z.mul_add(lambda.sqrt(), lambda).round().max(0.0)
                }
            }
        }
    }

    /// Compute the log probability density/mass at the given value.
    #[allow(clippy::arithmetic_side_effects)] // Statistical computations require arithmetic
    #[allow(clippy::float_cmp)] // Exact float comparison for discrete distributions
    pub fn log_prob(&self, value: f64) -> f64 {
        match *self {
            // Continuous distributions
            Self::Normal { mean, std } => {
                let z = (value - mean) / std;
                (-0.5 * z).mul_add(z, -(0.5 * (2.0 * PI).ln())) - std.ln()
            }

            Self::Beta { alpha, beta } => {
                if value <= 0.0 || value >= 1.0 {
                    return f64::NEG_INFINITY;
                }
                (alpha - 1.0).mul_add(value.ln(), (beta - 1.0) * (1.0 - value).ln()) - log_beta(alpha, beta)
            }

            Self::Gamma { shape, rate } => {
                if value <= 0.0 {
                    return f64::NEG_INFINITY;
                }
                rate.mul_add(-value, shape.mul_add(rate.ln(), (shape - 1.0) * value.ln())) - log_gamma(shape)
            }

            Self::Uniform { min, max } => {
                if value < min || value > max {
                    f64::NEG_INFINITY
                } else {
                    -(max - min).ln()
                }
            }

            Self::StudentT { df } => {
                (-0.5 * (df + 1.0)).mul_add((value * value / df).ln_1p(), -(0.5 * (df * PI).ln()))
                    - log_beta(0.5, df / 2.0)
            }

            Self::LogNormal { mu, sigma } => {
                if value <= 0.0 {
                    return f64::NEG_INFINITY;
                }
                let ln_value = value.ln();
                let z = (ln_value - mu) / sigma;
                0.5f64.mul_add(-(2.0 * PI).ln(), (-0.5 * z).mul_add(z, -ln_value) - sigma.ln())
            }

            Self::Laplace { location, scale } => -(value - location).abs() / scale - scale.ln() - 2.0_f64.ln(),

            Self::Cauchy { location, scale } => {
                -((PI * scale).ln())
                    - ((value - location) / scale)
                        .mul_add((value - location) / scale, 1.0)
                        .ln()
            }

            Self::HalfCauchy { scale } => {
                if value < 0.0 {
                    f64::NEG_INFINITY
                } else {
                    2.0_f64.ln() - PI.ln() - scale.ln() - (value / scale).mul_add(value / scale, 1.0).ln()
                }
            }

            Self::ChiSquare { df } => {
                if value <= 0.0 {
                    return f64::NEG_INFINITY;
                }
                (df / 2.0).mul_add(-2.0_f64.ln(), (df / 2.0 - 1.0).mul_add(value.ln(), -(value / 2.0)))
                    - log_gamma(df / 2.0)
            }

            Self::FDistribution { df1, df2 } => {
                if value <= 0.0 {
                    return f64::NEG_INFINITY;
                }
                (0.5 * (df1 + df2)).mul_add(
                    -df1.mul_add(value, df2).ln(),
                    (0.5 * df1).mul_add((df1 * value).ln(), 0.5 * df2 * df2.ln()),
                ) - log_beta(df1 / 2.0, df2 / 2.0)
            }

            Self::InverseGamma { shape, rate } => {
                if value <= 0.0 {
                    return f64::NEG_INFINITY;
                }
                shape.mul_add(rate.ln(), -((shape + 1.0) * value.ln())) - rate / value - log_gamma(shape)
            }

            Self::Logistic { location, scale } => {
                let z = (value - location) / scale;
                2.0f64.mul_add(-(-z).exp().ln_1p(), -z) - scale.ln()
            }

            Self::Weibull { shape, scale } => {
                if value <= 0.0 {
                    return f64::NEG_INFINITY;
                }
                (shape - 1.0).mul_add(value.ln(), shape.mul_add(-scale.ln(), shape.ln())) - (value / scale).powf(shape)
            }

            // Discrete distributions
            Self::Bernoulli { p } => {
                if value == 1.0 {
                    p.ln()
                } else if value == 0.0 {
                    (1.0 - p).ln()
                } else {
                    f64::NEG_INFINITY
                }
            }

            Self::Binomial { n, p } => {
                if value < 0.0 || value > f64::from(n) || value.fract() != 0.0 {
                    return f64::NEG_INFINITY;
                }
                let k = value as u32;
                f64::from(n - k).mul_add((1.0 - p).ln(), f64::from(k).mul_add(p.ln(), lnchoose(n, k)))
            }

            Self::DiscreteUniform { min, max } => {
                let v = value.round() as i32;
                if v >= min && v <= max {
                    -f64::from(max - min + 1).ln()
                } else {
                    f64::NEG_INFINITY
                }
            }

            Self::Geometric { p } => {
                if value < 1.0 || value.fract() != 0.0 {
                    return f64::NEG_INFINITY;
                }
                let k = value as u32;
                f64::from(k - 1).mul_add((1.0 - p).ln(), p.ln())
            }

            Self::NegativeBinomial { r, p } => {
                if value < 0.0 || value.fract() != 0.0 {
                    return f64::NEG_INFINITY;
                }
                let k = value as u32;
                f64::from(k).mul_add(
                    (1.0 - p).ln(),
                    r.mul_add(
                        p.ln(),
                        log_gamma(r + f64::from(k)) - log_gamma(r) - log_gamma(f64::from(k) + 1.0),
                    ),
                )
            }
        }
    }

    /// Get a unique type ID for address generation in MCMC.
    ///
    /// Returns a stable unique identifier for each distribution type.
    /// These IDs are explicitly defined to ensure stability across compilations.
    pub fn type_id(&self) -> u8 {
        match self {
            // Continuous distributions
            Self::Normal { .. } => 0,
            Self::Beta { .. } => 1,
            Self::Gamma { .. } => 2,
            Self::Uniform { .. } => 3,
            Self::StudentT { .. } => 4,
            Self::LogNormal { .. } => 5,
            Self::Laplace { .. } => 6,
            Self::Cauchy { .. } => 7,
            Self::HalfCauchy { .. } => 8,
            Self::ChiSquare { .. } => 9,
            Self::FDistribution { .. } => 10,
            Self::InverseGamma { .. } => 11,
            Self::Logistic { .. } => 12,
            Self::Weibull { .. } => 13,

            // Discrete distributions
            Self::Bernoulli { .. } => 14,
            Self::Binomial { .. } => 15,
            Self::DiscreteUniform { .. } => 16,
            Self::Geometric { .. } => 17,
            Self::NegativeBinomial { .. } => 18,
        }
    }

    /// Get the type name for debugging.
    pub fn type_name(&self) -> &'static str {
        match self {
            Self::Normal { .. } => "Normal",
            Self::Beta { .. } => "Beta",
            Self::Gamma { .. } => "Gamma",
            Self::Uniform { .. } => "Uniform",
            Self::StudentT { .. } => "StudentT",
            Self::LogNormal { .. } => "LogNormal",
            Self::Laplace { .. } => "Laplace",
            Self::Cauchy { .. } => "Cauchy",
            Self::HalfCauchy { .. } => "HalfCauchy",
            Self::ChiSquare { .. } => "ChiSquare",
            Self::FDistribution { .. } => "FDistribution",
            Self::InverseGamma { .. } => "InverseGamma",
            Self::Logistic { .. } => "Logistic",
            Self::Weibull { .. } => "Weibull",
            Self::Bernoulli { .. } => "Bernoulli",
            Self::Binomial { .. } => "Binomial",
            Self::DiscreteUniform { .. } => "DiscreteUniform",
            Self::Geometric { .. } => "Geometric",
            Self::NegativeBinomial { .. } => "NegativeBinomial",
        }
    }

    /// Check if this is a discrete distribution.
    pub fn is_discrete(&self) -> bool {
        matches!(
            self,
            Self::Bernoulli { .. }
                | Self::Binomial { .. }
                | Self::DiscreteUniform { .. }
                | Self::Geometric { .. }
                | Self::NegativeBinomial { .. }
        )
    }

    /// Get compact parameter representation (for MCMC storage).
    /// Returns [param1, param2, param3, param4] where unused params are 0.0.
    #[allow(clippy::match_same_arms)] // Semantically different distributions with same parameter structure
    pub fn params_array(&self) -> [f64; 4] {
        match *self {
            Self::Normal { mean, std } => [mean, std, 0.0, 0.0],
            Self::Beta { alpha, beta } => [alpha, beta, 0.0, 0.0],
            Self::Gamma { shape, rate } => [shape, rate, 0.0, 0.0],
            Self::Uniform { min, max } => [min, max, 0.0, 0.0],
            Self::StudentT { df } => [df, 0.0, 0.0, 0.0],
            Self::LogNormal { mu, sigma } => [mu, sigma, 0.0, 0.0],
            Self::Laplace { location, scale } => [location, scale, 0.0, 0.0],
            Self::Cauchy { location, scale } => [location, scale, 0.0, 0.0],
            Self::HalfCauchy { scale } => [scale, 0.0, 0.0, 0.0],
            Self::ChiSquare { df } => [df, 0.0, 0.0, 0.0],
            Self::FDistribution { df1, df2 } => [df1, df2, 0.0, 0.0],
            Self::InverseGamma { shape, rate } => [shape, rate, 0.0, 0.0],
            Self::Logistic { location, scale } => [location, scale, 0.0, 0.0],
            Self::Weibull { shape, scale } => [shape, scale, 0.0, 0.0],
            Self::Bernoulli { p } => [p, 0.0, 0.0, 0.0],
            Self::Binomial { n, p } => [f64::from(n), p, 0.0, 0.0],
            Self::DiscreteUniform { min, max } => [f64::from(min), f64::from(max), 0.0, 0.0],
            Self::Geometric { p } => [p, 0.0, 0.0, 0.0],
            Self::NegativeBinomial { r, p } => [r, p, 0.0, 0.0],
        }
    }
}

// Helper function for binomial coefficient
// We can't use the aleator-math functions directly for this specific case

#[allow(clippy::arithmetic_side_effects)] // All arithmetic is safe due to distribution constraints
fn lnchoose(n: u32, k: u32) -> f64 {
    if k > n {
        return f64::NEG_INFINITY;
    }
    log_gamma(f64::from(n) + 1.0) - log_gamma(f64::from(k) + 1.0) - log_gamma(f64::from(n - k) + 1.0)
}

// Factory functions for ergonomic construction
pub fn normal(mean: f64, std: f64) -> Distribution {
    Distribution::Normal { mean, std }
}

pub fn beta(alpha: f64, beta: f64) -> Distribution {
    Distribution::Beta { alpha, beta }
}

pub fn gamma(shape: f64, rate: f64) -> Distribution {
    Distribution::Gamma { shape, rate }
}

pub fn uniform(min: f64, max: f64) -> Distribution {
    Distribution::Uniform { min, max }
}

pub fn student_t(df: f64) -> Distribution {
    Distribution::StudentT { df }
}

pub fn lognormal(mu: f64, sigma: f64) -> Distribution {
    Distribution::LogNormal { mu, sigma }
}

pub fn laplace(location: f64, scale: f64) -> Distribution {
    Distribution::Laplace { location, scale }
}

pub fn cauchy(location: f64, scale: f64) -> Distribution {
    Distribution::Cauchy { location, scale }
}

pub fn half_cauchy(scale: f64) -> Distribution {
    Distribution::HalfCauchy { scale }
}

pub fn chi_square(df: f64) -> Distribution {
    Distribution::ChiSquare { df }
}

pub fn f_distribution(df1: f64, df2: f64) -> Distribution {
    Distribution::FDistribution { df1, df2 }
}

pub fn inverse_gamma(shape: f64, rate: f64) -> Distribution {
    Distribution::InverseGamma { shape, rate }
}

pub fn logistic(location: f64, scale: f64) -> Distribution {
    Distribution::Logistic { location, scale }
}

pub fn weibull(shape: f64, scale: f64) -> Distribution {
    Distribution::Weibull { shape, scale }
}

pub fn bernoulli(p: f64) -> Distribution {
    Distribution::Bernoulli { p }
}

pub fn binomial(n: u32, p: f64) -> Distribution {
    Distribution::Binomial { n, p }
}

pub fn discrete_uniform(min: i32, max: i32) -> Distribution {
    Distribution::DiscreteUniform { min, max }
}

pub fn geometric(p: f64) -> Distribution {
    Distribution::Geometric { p }
}

pub fn negative_binomial(r: f64, p: f64) -> Distribution {
    Distribution::NegativeBinomial { r, p }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_normal_distribution() {
        let dist = normal(0.0, 1.0);
        assert!(matches!(dist, Distribution::Normal { .. }));
        assert_eq!(dist.type_name(), "Normal");

        // Test log_prob at mean
        let log_p = dist.log_prob(0.0);
        let expected = -0.5 * (2.0 * PI).ln();
        assert!((log_p - expected).abs() < 1e-10);

        // Test compact parameter representation
        let params = dist.params_array();
        #[allow(clippy::float_cmp)] // Exact parameter values in test
        {
            assert_eq!(params, [0.0, 1.0, 0.0, 0.0]);
        }

        // Test type_id is stable
        let type_id = dist.type_id();
        let dist2 = normal(5.0, 2.0);
        assert_eq!(type_id, dist2.type_id());
    }

    #[test]
    fn test_bernoulli_distribution() {
        let dist = bernoulli(0.7);

        // Test log_prob for success and failure
        assert!((dist.log_prob(1.0) - 0.7_f64.ln()).abs() < 1e-10);
        assert!((dist.log_prob(0.0) - 0.3_f64.ln()).abs() < 1e-10);
        #[allow(clippy::float_cmp)] // Exact comparison with infinity is safe
        {
            assert_eq!(dist.log_prob(0.5), f64::NEG_INFINITY);
        }
    }
}
