//! Generic float type support for Aleator.
//!
//! This module provides the `AleatorFloat` trait that encapsulates all float-specific
//! operations, allowing the codebase to work with f32, f64, and potentially other
//! float types in the future.

use num_traits::{Float, FloatConst, FromPrimitive, One, ToPrimitive, Zero};
use rand::Rng;
use rand_distr::{Beta, Distribution, Gamma, Normal, Uniform};
use std::fmt::Debug;
use std::iter::Sum;
use std::ops::AddAssign;

/// Trait for float types supported by Aleator.
///
/// This trait encapsulates all float-specific operations including:
/// - Basic arithmetic and constants
/// - Distribution creation
/// - Special mathematical functions
/// - Type conversions
pub trait AleatorFloat:
    Float
    + FloatConst
    + FromPrimitive
    + ToPrimitive
    + One
    + Zero
    + Send
    + Sync
    + Debug
    + 'static
    + Sum
    + AddAssign
    + PartialOrd
{
    /// Associated distribution types
    type NormalDist: Distribution<Self> + Send + Sync;
    type BetaDist: Distribution<Self> + Send + Sync;
    type GammaDist: Distribution<Self> + Send + Sync;
    type UniformDist: Distribution<Self> + Send + Sync;

    /// Create a normal distribution
    ///
    /// # Errors
    /// Returns error if parameters are invalid (e.g., negative standard deviation)
    fn normal_dist(mean: Self, std: Self) -> Result<Self::NormalDist, String>;

    /// Create a beta distribution
    ///
    /// # Errors
    /// Returns error if alpha or beta are not positive
    fn beta_dist(alpha: Self, beta: Self) -> Result<Self::BetaDist, String>;

    /// Create a gamma distribution
    ///
    /// # Errors
    /// Returns error if shape or scale are not positive
    fn gamma_dist(shape: Self, scale: Self) -> Result<Self::GammaDist, String>;

    /// Create a uniform distribution
    ///
    /// # Errors
    /// Returns error if min >= max
    fn uniform_dist(min: Self, max: Self) -> Result<Self::UniformDist, String>;

    /// Sample from a standard normal distribution
    fn sample_standard_normal<R: Rng>(rng: &mut R) -> Self;

    /// Natural logarithm of the gamma function
    fn ln_gamma(x: Self) -> Self;

    /// Digamma function (derivative of `ln_gamma`)
    fn digamma(x: Self) -> Self;

    /// Beta function: B(a, b) = Γ(a)Γ(b)/Γ(a+b)
    fn beta_fn(a: Self, b: Self) -> Self {
        (Self::ln_gamma(a) + Self::ln_gamma(b) - Self::ln_gamma(a + b)).exp()
    }

    /// Natural logarithm of the beta function
    fn ln_beta(a: Self, b: Self) -> Self {
        Self::ln_gamma(a) + Self::ln_gamma(b) - Self::ln_gamma(a + b)
    }

    /// Get the zero value for this float type
    #[inline]
    fn zero() -> Self {
        <Self as Zero>::zero()
    }

    /// Get the one value for this float type
    #[inline]
    fn one() -> Self {
        <Self as One>::one()
    }

    /// Convert from f64
    #[inline]
    fn from_f64(n: f64) -> Self {
        <Self as FromPrimitive>::from_f64(n).expect("f64 conversion")
    }

    /// Convert to f64
    #[inline]
    fn to_f64(self) -> f64 {
        <Self as ToPrimitive>::to_f64(&self).expect("f64 conversion")
    }

    /// Get positive infinity for this float type
    #[inline]
    fn infinity() -> Self {
        <Self as Float>::infinity()
    }

    /// Get negative infinity for this float type
    #[inline]
    fn neg_infinity() -> Self {
        <Self as Float>::neg_infinity()
    }

    /// Absolute value
    #[inline]
    #[must_use]
    fn abs(self) -> Self {
        <Self as Float>::abs(self)
    }

    /// Check if the value is finite (not NaN or infinity)
    #[inline]
    #[must_use]
    fn is_finite(self) -> bool {
        <Self as Float>::is_finite(self)
    }
}

// Module for special function implementations
mod special {
    use super::AleatorFloat;
    use num_traits::{FloatConst, FromPrimitive, One};

    /// Generic implementation of `ln_gamma` using Lanczos approximation
    pub fn ln_gamma_lanczos<F: AleatorFloat>(x: F) -> F {
        // Lanczos coefficients for g=7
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

        let one = <F as One>::one();
        let two = <F as FromPrimitive>::from_f64(2.0).unwrap();
        let half = <F as FromPrimitive>::from_f64(0.5).unwrap();
        let g = <F as FromPrimitive>::from_f64(G).unwrap();

        if x < half {
            // Reflection formula for small x
            let pi = <F as FloatConst>::PI();
            let pi_x = pi * x;
            (pi / pi_x.sin()).ln() - ln_gamma_lanczos(one - x)
        } else if x > <F as FromPrimitive>::from_f64(170.0).unwrap() {
            // Stirling's approximation for very large x
            let ln_2pi = (two * <F as FloatConst>::PI()).ln();
            half * ln_2pi + (x - half) * x.ln() - x
        } else {
            // Lanczos approximation
            let z = x - one;
            let mut x_sum = <F as FromPrimitive>::from_f64(LANCZOS_COEF[0]).unwrap();

            for (i, &coef) in LANCZOS_COEF.iter().enumerate().skip(1) {
                let i_f = <F as FromPrimitive>::from_usize(i).unwrap();
                x_sum += <F as FromPrimitive>::from_f64(coef).unwrap() / (z + i_f);
            }

            let t = z + g + half;
            let sqrt_2pi = (two * <F as FloatConst>::PI()).sqrt();
            (z + half) * t.ln() - t + (sqrt_2pi * x_sum).ln()
        }
    }

    /// Generic implementation of digamma using series expansion
    pub fn digamma_generic<F: AleatorFloat>(x: F) -> F {
        let one = <F as One>::one();
        let half = <F as FromPrimitive>::from_f64(0.5).unwrap();

        if x < half {
            // Reflection formula
            let pi = <F as FloatConst>::PI();
            digamma_generic(one - x) - pi * (pi * x).cos() / (pi * x).sin()
        } else if x < <F as FromPrimitive>::from_f64(6.0).unwrap() {
            // Shift to larger argument for better convergence
            -one / x + digamma_generic(x + one)
        } else {
            // Asymptotic expansion
            let inv_x = one / x;
            let inv_x_sq = inv_x * inv_x;

            x.ln() - half * inv_x - inv_x_sq / <F as FromPrimitive>::from_f64(12.0).unwrap()
                + inv_x_sq * inv_x_sq / <F as FromPrimitive>::from_f64(120.0).unwrap()
        }
    }
}

// Implementation for f32
impl AleatorFloat for f32 {
    type NormalDist = Normal<Self>;
    type BetaDist = Beta<Self>;
    type GammaDist = Gamma<Self>;
    type UniformDist = Uniform<Self>;

    fn normal_dist(mean: Self, std: Self) -> Result<Self::NormalDist, String> {
        Normal::new(mean, std).map_err(|e| e.to_string())
    }

    fn beta_dist(alpha: Self, beta: Self) -> Result<Self::BetaDist, String> {
        Beta::new(alpha, beta).map_err(|e| e.to_string())
    }

    fn gamma_dist(shape: Self, scale: Self) -> Result<Self::GammaDist, String> {
        Gamma::new(shape, scale).map_err(|e| e.to_string())
    }

    fn uniform_dist(min: Self, max: Self) -> Result<Self::UniformDist, String> {
        Uniform::new(min, max).map_err(|e| e.to_string())
    }

    fn sample_standard_normal<R: Rng>(rng: &mut R) -> Self {
        let dist = Normal::new(0.0f32, 1.0f32).unwrap();
        rng.sample(dist)
    }

    fn ln_gamma(x: Self) -> Self {
        special::ln_gamma_lanczos(x)
    }

    fn digamma(x: Self) -> Self {
        special::digamma_generic(x)
    }
}

// Implementation for f64
impl AleatorFloat for f64 {
    type NormalDist = Normal<Self>;
    type BetaDist = Beta<Self>;
    type GammaDist = Gamma<Self>;
    type UniformDist = Uniform<Self>;

    fn normal_dist(mean: Self, std: Self) -> Result<Self::NormalDist, String> {
        Normal::new(mean, std).map_err(|e| e.to_string())
    }

    fn beta_dist(alpha: Self, beta: Self) -> Result<Self::BetaDist, String> {
        Beta::new(alpha, beta).map_err(|e| e.to_string())
    }

    fn gamma_dist(shape: Self, scale: Self) -> Result<Self::GammaDist, String> {
        Gamma::new(shape, scale).map_err(|e| e.to_string())
    }

    fn uniform_dist(min: Self, max: Self) -> Result<Self::UniformDist, String> {
        Uniform::new(min, max).map_err(|e| e.to_string())
    }

    fn sample_standard_normal<R: Rng>(rng: &mut R) -> Self {
        let dist = Normal::new(0.0f64, 1.0f64).unwrap();
        rng.sample(dist)
    }

    fn ln_gamma(x: Self) -> Self {
        special::ln_gamma_lanczos(x)
    }

    fn digamma(x: Self) -> Self {
        special::digamma_generic(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_ln_gamma_f32_f64_consistency() {
        let test_values = [0.5, 1.0, 2.0, 5.5, 10.0, 100.0];

        for &x in &test_values {
            #[allow(clippy::cast_possible_truncation)]
            let ln_gamma_f32 = <f32 as AleatorFloat>::ln_gamma(x as f32);
            let ln_gamma_f64 = <f64 as AleatorFloat>::ln_gamma(x);

            // f32 should be accurate to about 6 decimal places
            // but make it greater for passing through `ln_gamma`.
            assert_relative_eq!(f64::from(ln_gamma_f32), ln_gamma_f64, epsilon = 1e-2);
        }
    }

    #[test]
    fn test_special_values() {
        // ln(Γ(1)) = 0
        assert_relative_eq!(<f64 as AleatorFloat>::ln_gamma(1.0), 0.0, epsilon = 1e-10);
        assert_relative_eq!(<f32 as AleatorFloat>::ln_gamma(1.0), 0.0, epsilon = 1e-6);

        // ln(Γ(2)) = 0 (since Γ(2) = 1)
        assert_relative_eq!(<f64 as AleatorFloat>::ln_gamma(2.0), 0.0, epsilon = 1e-10);

        // ln(Γ(0.5)) = ln(√π)
        let expected = std::f64::consts::PI.sqrt().ln();
        assert_relative_eq!(<f64 as AleatorFloat>::ln_gamma(0.5), expected, epsilon = 1e-10);
    }

    #[test]
    fn test_distribution_creation() {
        // Test f32
        let _normal_f32 = f32::normal_dist(0.0, 1.0).unwrap();
        let _beta_f32 = f32::beta_dist(1.0, 1.0).unwrap();
        let _gamma_f32 = f32::gamma_dist(2.0, 1.0).unwrap();
        let _uniform_f32 = f32::uniform_dist(0.0, 1.0).unwrap();

        // Test f64
        let _normal_f64 = f64::normal_dist(0.0, 1.0).unwrap();
        let _beta_f64 = f64::beta_dist(1.0, 1.0).unwrap();
        let _gamma_f64 = f64::gamma_dist(2.0, 1.0).unwrap();
        let _uniform_f64 = f64::uniform_dist(0.0, 1.0).unwrap();
    }
}
