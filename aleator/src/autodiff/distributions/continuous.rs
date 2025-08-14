//! Continuous distributions that work with Value types.

use super::{DistInfo, ValueDistribution};
use crate::autodiff::value::Value;
use fastrand::Rng;
use std::f64::consts::PI;

/// Normal (Gaussian) distribution with Value parameters.
///
/// This mirrors aleator_core::distributions::Normal but works with Value types.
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

        // Box-Muller transform
        let u1 = rng.f64();
        let u2 = rng.f64();
        let z = (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos();

        Value::immediate(mean + std * z)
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
            let log_prob = -0.5 * z * z - std.ln() - 0.5 * (2.0 * PI).ln();

            Value::immediate(log_prob)
        } else {
            // In recording mode, we'd build graph operations
            // For now, placeholder
            todo!("Graph-based log_prob computation")
        }
    }

    fn dist_info(&self) -> DistInfo {
        DistInfo::new("Normal", vec![self.mean.clone(), self.std.clone()])
    }
}

/// Factory function for creating a normal distribution.
///
/// This mirrors aleator_core::distributions::normal but accepts Value types.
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

        // Marsaglia and Tsang's method for shape >= 1
        if shape >= 1.0 {
            let d = shape - 1.0 / 3.0;
            let c = 1.0 / (9.0 * d).sqrt();

            loop {
                let z = loop {
                    let v = 1.0 + c * rng.f64() * 2.0 - 1.0;
                    if v > 0.0 {
                        break v.powi(3);
                    }
                };

                let u = rng.f64();
                if u < 1.0 - 0.0331 * z.powi(2) {
                    return Value::immediate(d * z / rate);
                }

                if u.ln() < 0.5 * z + d * (1.0 - z + z.ln()) {
                    return Value::immediate(d * z / rate);
                }
            }
        } else {
            // For shape < 1, use Ahrens-Dieter acceptance-rejection
            let sample = Self::new(shape + 1.0, rate).sample(rng);
            Value::immediate(sample.as_f64() * rng.f64().powf(1.0 / shape))
        }
    }

    fn log_prob(&self, value: Value) -> Value {
        if value.is_immediate() {
            let x = value.as_f64();
            let shape = self.shape.as_f64();
            let rate = self.rate.as_f64();

            if x <= 0.0 {
                return Value::immediate(f64::NEG_INFINITY);
            }

            let log_prob = shape * rate.ln() + (shape - 1.0) * x.ln() - rate * x - aleator_core::math::log_gamma(shape);

            Value::immediate(log_prob)
        } else {
            todo!("Graph-based log_prob computation")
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

        // Sample from two gamma distributions
        let x = Gamma::new(alpha, 1.0).sample(rng).as_f64();
        let y = Gamma::new(beta_param, 1.0).sample(rng).as_f64();

        Value::immediate(x / (x + y))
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
            let log_prob = (alpha - 1.0) * x.ln() + (beta_param - 1.0) * (1.0 - x).ln() - log_beta_val;

            Value::immediate(log_prob)
        } else {
            todo!("Graph-based log_prob computation")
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

        Value::immediate(min + (max - min) * rng.f64())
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
            todo!("Graph-based log_prob computation")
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

    #[test]
    fn test_normal_with_immediate_values() {
        let dist = normal(0.0, 1.0);

        // Check that parameters are stored correctly
        assert_eq!(dist.mean.as_f64(), 0.0);
        assert_eq!(dist.std.as_f64(), 1.0);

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
        assert_eq!(dist.shape.as_f64(), 2.0);
        assert_eq!(dist.rate.as_f64(), 1.0);

        // Test log probability for valid value
        let log_prob = dist.log_prob(Value::immediate(1.0));
        assert!(log_prob.as_f64().is_finite());

        // Test log probability for invalid value (should be -infinity)
        let log_prob_invalid = dist.log_prob(Value::immediate(-1.0));
        assert_eq!(log_prob_invalid.as_f64(), f64::NEG_INFINITY);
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
            assert!(sample >= 0.0 && sample <= 1.0);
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
            assert!(sample >= 0.0 && sample < 10.0);
        }
    }
}
