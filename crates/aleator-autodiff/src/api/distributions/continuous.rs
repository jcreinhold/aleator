//! Continuous distributions that work with Value types.

use super::{DistInfo, ValueDistribution};
use crate::api::values::Value;
use fastrand::Rng;
use std::f64::consts::PI;

/// Normal (Gaussian) distribution with Value parameters.
///
/// This mirrors `aleator_core::distributions::Normal` but works with Value types.
/// Uses the same high-performance algorithms including ziggurat sampling.
#[derive(Clone, Debug)]
pub struct Normal {
    /// Mean of the distribution
    pub mean: Value,
    /// Standard deviation (must be positive)
    pub std: Value,
}

impl Normal {
    /// Create a new normal distribution.
    pub fn new(mean: impl Into<Value>, std: impl Into<Value>) -> Self {
        Self {
            mean: mean.into(),
            std: std.into(),
        }
    }
}

impl ValueDistribution for Normal {
    fn sample(&self, rng: &mut Rng) -> Value {
        // For sampling, we need concrete f64 values
        // This is typically only called in execution mode
        let mean = self.mean.as_f64();
        let std = self.std.as_f64();

        // Use the same high-performance ziggurat algorithm as aleator-core
        // This is 3-4x faster than Box-Muller
        let z = aleator_core::sampling::rng::ziggurat_normal(rng);
        Value::immediate(z.mul_add(std, mean))
    }

    fn log_prob(&self, value: Value) -> Value {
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

            Value::immediate(log_prob)
        } else {
            // Graph-based log_prob computation for autodiff
            // log p(x | μ, σ) = -0.5 * log(2π) - log(σ) - 0.5 * ((x - μ) / σ)²

            use std::f64::consts::PI;

            let diff = value - self.mean.clone();
            let z = diff / self.std.clone();
            let z_squared = z.clone() * z;

            let log_2pi = Value::immediate((2.0 * PI).ln());
            let log_std = self.std.clone().ln(None);
            let half_z_squared = Value::immediate(0.5) * z_squared;

            Value::immediate(-0.5) * log_2pi - log_std - half_z_squared
        }
    }

    fn dist_info(&self) -> DistInfo {
        DistInfo::new("Normal", vec![self.mean.clone(), self.std.clone()])
    }
}

/// Factory function for creating a normal distribution.
///
/// This mirrors `aleator_core::distributions::normal` but accepts Value types.
pub fn normal(mean: impl Into<Value>, std: impl Into<Value>) -> Normal {
    Normal::new(mean, std)
}

/// Gamma distribution with Value parameters.
#[derive(Clone, Debug)]
pub struct Gamma {
    /// Shape parameter (α > 0)
    pub shape: Value,
    /// Rate parameter (β > 0)
    pub rate: Value,
}

impl Gamma {
    /// Create a new gamma distribution.
    pub fn new(shape: impl Into<Value>, rate: impl Into<Value>) -> Self {
        Self {
            shape: shape.into(),
            rate: rate.into(),
        }
    }
}

impl ValueDistribution for Gamma {
    fn sample(&self, rng: &mut Rng) -> Value {
        // Extract f64 values for sampling
        let shape = self.shape.as_f64();
        let rate = self.rate.as_f64();
        let scale = 1.0 / rate; // aleator-core uses scale parameterization

        // Use the same high-performance algorithm as aleator-core
        let sample = aleator_core::sampling::rng::gamma_with_rng(shape, scale, rng);
        Value::immediate(sample)
    }

    fn log_prob(&self, value: Value) -> Value {
        if value.is_immediate() {
            let x = value.as_f64();
            let shape = self.shape.as_f64();
            let rate = self.rate.as_f64();

            if x <= 0.0 {
                return Value::immediate(f64::NEG_INFINITY);
            }

            let log_prob = rate.mul_add(-x, shape.mul_add(rate.ln(), (shape - 1.0) * x.ln()))
                - aleator_core::math::log_gamma(shape);

            Value::immediate(log_prob)
        } else {
            // Graph-based log_prob computation for autodiff
            // log p(x | shape, rate) = shape * log(rate) + (shape - 1) * log(x) - rate * x - log Γ(shape)

            let log_x = value.clone().ln(None);
            let log_rate = self.rate.clone().ln(None);
            let shape_minus_one = self.shape.clone() - Value::immediate(1.0);

            let first_term = self.shape.clone() * log_rate;
            let second_term = shape_minus_one * log_x;
            let third_term = self.rate.clone() * value;

            // For log_gamma, we can now compute it exactly for both immediate and graph nodes
            let log_gamma_val = self.shape.clone().log_gamma(None);

            first_term + second_term - third_term - log_gamma_val
        }
    }

    fn dist_info(&self) -> DistInfo {
        DistInfo::new("Gamma", vec![self.shape.clone(), self.rate.clone()])
    }
}

/// Factory function for creating a gamma distribution.
pub fn gamma(shape: impl Into<Value>, rate: impl Into<Value>) -> Gamma {
    Gamma::new(shape, rate)
}

/// Beta distribution with Value parameters.
#[derive(Clone, Debug)]
pub struct Beta {
    /// First shape parameter (α > 0)
    pub alpha: Value,
    /// Second shape parameter (β > 0)
    pub beta: Value,
}

impl Beta {
    /// Create a new beta distribution.
    pub fn new(alpha: impl Into<Value>, beta: impl Into<Value>) -> Self {
        Self {
            alpha: alpha.into(),
            beta: beta.into(),
        }
    }
}

impl ValueDistribution for Beta {
    fn sample(&self, rng: &mut Rng) -> Value {
        let alpha = self.alpha.as_f64();
        let beta_param = self.beta.as_f64();

        // Use the same high-performance algorithm as aleator-core
        // This includes optimizations for special cases and Cheng's BB algorithm
        let sample = aleator_core::sampling::rng::beta_with_rng(alpha, beta_param, rng);
        Value::immediate(sample)
    }

    fn log_prob(&self, value: Value) -> Value {
        if value.is_immediate() {
            let x = value.as_f64();
            let alpha = self.alpha.as_f64();
            let beta_param = self.beta.as_f64();

            if x <= 0.0 || x >= 1.0 {
                return Value::immediate(f64::NEG_INFINITY);
            }

            use aleator_core::math::log_beta;
            let log_beta_val = log_beta(alpha, beta_param);
            let log_prob = (alpha - 1.0).mul_add(x.ln(), (beta_param - 1.0) * (1.0 - x).ln()) - log_beta_val;

            Value::immediate(log_prob)
        } else {
            // Graph-based log_prob computation for autodiff
            // log p(x | α, β) = (α - 1) * log(x) + (β - 1) * log(1 - x) - log B(α, β)

            // For graph nodes, we can't check bounds at compile time,
            // so we trust that transforms keep values in valid range

            let log_x = value.clone().ln(None);
            let one_minus_x = Value::immediate(1.0) - value;
            let log_one_minus_x = one_minus_x.ln(None);

            let alpha_minus_one = self.alpha.clone() - Value::immediate(1.0);
            let beta_minus_one = self.beta.clone() - Value::immediate(1.0);

            let first_term = alpha_minus_one * log_x;
            let second_term = beta_minus_one * log_one_minus_x;

            // For log_beta function, use the identity:
            // log B(α, β) = log Γ(α) + log Γ(β) - log Γ(α + β)
            // Now we can compute this exactly for both immediate and graph nodes
            let log_gamma_alpha = self.alpha.clone().log_gamma(None);
            let log_gamma_beta = self.beta.clone().log_gamma(None);
            let alpha_plus_beta = self.alpha.clone() + self.beta.clone();
            let log_gamma_alpha_plus_beta = alpha_plus_beta.log_gamma(None);
            let log_beta_val = log_gamma_alpha + log_gamma_beta - log_gamma_alpha_plus_beta;

            first_term + second_term - log_beta_val
        }
    }

    fn dist_info(&self) -> DistInfo {
        DistInfo::new("Beta", vec![self.alpha.clone(), self.beta.clone()])
    }
}

/// Factory function for creating a beta distribution.
pub fn beta(alpha: impl Into<Value>, beta: impl Into<Value>) -> Beta {
    Beta::new(alpha, beta)
}

/// Uniform distribution with Value parameters.
#[derive(Clone, Debug)]
pub struct Uniform {
    /// Minimum value (inclusive)
    pub min: Value,
    /// Maximum value (exclusive)
    pub max: Value,
}

impl Uniform {
    /// Create a new uniform distribution.
    pub fn new(min: impl Into<Value>, max: impl Into<Value>) -> Self {
        Self {
            min: min.into(),
            max: max.into(),
        }
    }
}

impl ValueDistribution for Uniform {
    fn sample(&self, rng: &mut Rng) -> Value {
        let min = self.min.as_f64();
        let max = self.max.as_f64();

        Value::immediate((max - min).mul_add(rng.f64(), min))
    }

    fn log_prob(&self, value: Value) -> Value {
        if value.is_immediate() {
            let x = value.as_f64();
            let min = self.min.as_f64();
            let max = self.max.as_f64();

            if x >= min && x < max {
                Value::immediate(-(max - min).ln())
            } else {
                Value::immediate(f64::NEG_INFINITY)
            }
        } else {
            // Graph-based log_prob computation for autodiff
            // log p(x | min, max) = -log(max - min) if min ≤ x < max, else -∞

            // For graph mode, we can't check bounds at compile time, so we assume
            // the transform keeps values in valid range and compute -log(max - min)
            let range = self.max.clone() - self.min.clone();
            let log_range = range.ln(None);
            -log_range
        }
    }

    fn dist_info(&self) -> DistInfo {
        DistInfo::new("Uniform", vec![self.min.clone(), self.max.clone()])
    }
}

/// Factory function for creating a uniform distribution.
pub fn uniform(min: impl Into<Value>, max: impl Into<Value>) -> Uniform {
    Uniform::new(min, max)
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
        let log_prob = dist.log_prob(Value::immediate(0.0));
        let expected = -0.5 * (2.0 * PI).ln();
        assert!((log_prob.as_f64() - expected).abs() < 1e-10);

        // Test sampling (just ensure it doesn't panic)
        let mut rng = Rng::new();
        let _sample = dist.sample(&mut rng);
    }

    #[test]
    fn test_gamma_with_value_parameters() {
        let shape = Value::immediate(2.0);
        let rate = Value::immediate(1.0);
        let dist = gamma(shape, rate);

        // Check parameters
        assert_relative_eq!(dist.shape.as_f64(), 2.0);
        assert_relative_eq!(dist.rate.as_f64(), 1.0);

        // Test log probability for valid value
        let log_prob = dist.log_prob(Value::immediate(1.0));
        assert!(log_prob.as_f64().is_finite());

        // Test log probability for invalid value (should be -infinity)
        let log_prob_invalid = dist.log_prob(Value::immediate(-1.0));
        assert_relative_eq!(log_prob_invalid.as_f64(), f64::NEG_INFINITY);
    }

    #[test]
    fn test_beta_distribution() {
        let dist = beta(2.0, 3.0);

        // Test log probability for valid value in [0, 1]
        let log_prob = dist.log_prob(Value::immediate(0.5));
        assert!(log_prob.as_f64().is_finite());

        // Test log probability for values outside [0, 1]
        assert_eq!(dist.log_prob(Value::immediate(-0.1)).as_f64(), f64::NEG_INFINITY);
        assert_eq!(dist.log_prob(Value::immediate(1.1)).as_f64(), f64::NEG_INFINITY);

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
        let log_prob = dist.log_prob(Value::immediate(5.0));
        let expected = -(10.0_f64).ln();
        assert!((log_prob.as_f64() - expected).abs() < 1e-10);

        // Test log probability for values outside range
        assert_eq!(dist.log_prob(Value::immediate(-1.0)).as_f64(), f64::NEG_INFINITY);
        assert_eq!(dist.log_prob(Value::immediate(11.0)).as_f64(), f64::NEG_INFINITY);

        // Test sampling produces values in range
        let mut rng = Rng::new();
        for _ in 0..10 {
            let sample = dist.sample(&mut rng).as_f64();
            assert!((0.0..10.0).contains(&sample));
        }
    }
}
