//! Discrete distributions that work with Value types.

use super::{DistInfo, ValueDistribution};
use crate::api::values::Value;
use fastrand::Rng;

/// Bernoulli distribution with Value parameter.
///
/// This mirrors `aleator_core::distributions::Bernoulli` but works with Value types.
#[derive(Clone, Debug)]
pub struct Bernoulli {
    /// Probability of success (0 ≤ p ≤ 1)
    pub p: Value,
}

impl Bernoulli {
    /// Create a new Bernoulli distribution.
    pub fn new(p: impl Into<Value>) -> Self {
        Self { p: p.into() }
    }
}

impl ValueDistribution for Bernoulli {
    fn sample(&self, rng: &mut Rng) -> Value {
        let p = self.p.as_f64();
        let sample = if rng.f64() < p { 1.0 } else { 0.0 };
        Value::immediate(sample)
    }

    fn log_prob(&self, value: Value) -> Value {
        if value.is_immediate() {
            let x = value.as_f64();
            let p = self.p.as_f64();

            let log_prob = if x == 1.0 {
                p.ln()
            } else if x == 0.0 {
                (1.0 - p).ln()
            } else {
                f64::NEG_INFINITY
            };

            Value::immediate(log_prob)
        } else {
            // Graph-based log_prob computation for autodiff
            // For Bernoulli, observed value should be immediate (0 or 1), but p can be a graph node
            // This branch should rarely be hit in practice, but we handle it for completeness

            // Since we can't know the exact value at compile time, we need to implement
            // the general case: log_prob = x * log(p) + (1-x) * log(1-p)
            // where x is the observed value (0 or 1)

            let log_p = self.p.clone().ln(None);
            let one_minus_p = Value::immediate(1.0) - self.p.clone();
            let log_one_minus_p = one_minus_p.ln(None);

            // log_prob = value * log(p) + (1 - value) * log(1 - p)
            let first_term = value.clone() * log_p;
            let second_term = (Value::immediate(1.0) - value) * log_one_minus_p;

            first_term + second_term
        }
    }

    fn dist_info(&self) -> DistInfo {
        DistInfo::new("Bernoulli", vec![self.p.clone()])
    }
}

/// Factory function for creating a Bernoulli distribution.
pub fn bernoulli(p: impl Into<Value>) -> Bernoulli {
    Bernoulli::new(p)
}

/// Categorical distribution with Value probabilities.
///
/// This mirrors `aleator_core::distributions::Categorical` but works with Value types.
#[derive(Clone, Debug)]
pub struct Categorical {
    /// Probabilities for each category
    /// In practice, these are usually immediate values, but we support Value
    /// for consistency and potential future extensions
    pub probs: Vec<Value>,
    /// Cumulative probabilities for sampling (computed from probs)
    cumulative: Vec<f64>,
}

impl Categorical {
    /// Create a new categorical distribution.
    ///
    /// The probabilities will be normalized to sum to 1.
    pub fn new(probs: Vec<impl Into<Value>>) -> Self {
        let value_probs: Vec<Value> = probs.into_iter().map(std::convert::Into::into).collect();

        // Compute cumulative probabilities for sampling
        // This requires concrete f64 values
        let mut cumulative = Vec::with_capacity(value_probs.len());
        let mut sum = 0.0;

        for prob in &value_probs {
            sum += prob.as_f64();
            cumulative.push(sum);
        }

        // Normalize
        if sum > 0.0 {
            for c in &mut cumulative {
                *c /= sum;
            }
        }

        Self {
            probs: value_probs,
            cumulative,
        }
    }
}

impl ValueDistribution for Categorical {
    fn sample(&self, rng: &mut Rng) -> Value {
        let u = rng.f64();

        // Binary search for the category
        let idx = self
            .cumulative
            .binary_search_by(|&c| {
                if c < u {
                    std::cmp::Ordering::Less
                } else {
                    std::cmp::Ordering::Greater
                }
            })
            .unwrap_or_else(|i| i);

        Value::immediate(idx as f64)
    }

    fn log_prob(&self, value: Value) -> Value {
        // The observed value must be an immediate value (the category index)
        // even when probabilities are graph nodes
        if !value.is_immediate() {
            // Categorical observations must be immediate values
            return Value::immediate(f64::NEG_INFINITY);
        }

        let idx = value.as_f64() as usize;

        if idx >= self.probs.len() {
            return Value::immediate(f64::NEG_INFINITY);
        }

        // Check if all probabilities are immediate values
        let all_immediate = self.probs.iter().all(super::super::values::Value::is_immediate);

        if all_immediate {
            // Fast path: all probabilities are immediate values
            let prob = self.probs[idx].as_f64();
            // Normalize by sum
            let sum: f64 = self.probs.iter().map(super::super::values::Value::as_f64).sum();
            Value::immediate((prob / sum).ln())
        } else {
            // Graph-based computation: at least one probability is a graph node
            // Get the probability value at the observed index
            let prob = self.probs[idx].clone();

            // Compute normalization constant (sum of all probabilities)
            let sum = self
                .probs
                .iter()
                .cloned()
                .reduce(|a, b| a + b)
                .unwrap_or_else(|| Value::immediate(0.0));

            // Return log(prob / sum) = log(prob) - log(sum)
            let normalized_prob = prob / sum;
            normalized_prob.ln(None)
        }
    }

    fn dist_info(&self) -> DistInfo {
        DistInfo::new("Categorical", self.probs.clone())
    }
}

/// Factory function for creating a categorical distribution.
pub fn categorical(probs: Vec<impl Into<Value>>) -> Categorical {
    Categorical::new(probs)
}

/// Factory function for creating a uniform categorical distribution.
///
/// All categories have equal probability.
pub fn uniform_categorical(n: usize) -> Categorical {
    let prob = 1.0 / n as f64;
    let probs = vec![prob; n];
    Categorical::new(probs)
}

/// Factory function for creating a fair coin (Bernoulli with p=0.5).
pub fn fair_coin() -> Bernoulli {
    Bernoulli::new(0.5)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_bernoulli_distribution() {
        let dist = bernoulli(0.7);

        // Check parameter
        assert_relative_eq!(dist.p.as_f64(), 0.7);

        // Test log probability for success (1.0)
        let log_prob_success = dist.log_prob(Value::immediate(1.0));
        assert!((log_prob_success.as_f64() - 0.7_f64.ln()).abs() < 1e-10);

        // Test log probability for failure (0.0)
        let log_prob_failure = dist.log_prob(Value::immediate(0.0));
        assert!((log_prob_failure.as_f64() - 0.3_f64.ln()).abs() < 1e-10);

        // Test log probability for invalid value
        let log_prob_invalid = dist.log_prob(Value::immediate(0.5));
        assert_relative_eq!(log_prob_invalid.as_f64(), f64::NEG_INFINITY);

        // Test sampling produces 0 or 1
        let mut rng = Rng::new();
        for _ in 0..10 {
            let sample = dist.sample(&mut rng).as_f64();
            assert!(sample == 0.0 || sample == 1.0);
        }
    }

    #[test]
    fn test_fair_coin() {
        let dist = fair_coin();

        // Check that p = 0.5
        assert_relative_eq!(dist.p.as_f64(), 0.5);

        // Log probabilities should be equal for 0 and 1
        let log_prob_0 = dist.log_prob(Value::immediate(0.0));
        let log_prob_1 = dist.log_prob(Value::immediate(1.0));
        assert!((log_prob_0.as_f64() - log_prob_1.as_f64()).abs() < 1e-10);
    }

    #[test]
    fn test_categorical_distribution() {
        let probs = vec![0.2, 0.3, 0.5];
        let dist = categorical(probs);

        // Check that probabilities are stored
        assert_eq!(dist.probs.len(), 3);

        // Test log probability for valid categories
        let log_prob_0 = dist.log_prob(Value::immediate(0.0));
        assert!((log_prob_0.as_f64() - 0.2_f64.ln()).abs() < 1e-10);

        let log_prob_1 = dist.log_prob(Value::immediate(1.0));
        assert!((log_prob_1.as_f64() - 0.3_f64.ln()).abs() < 1e-10);

        let log_prob_2 = dist.log_prob(Value::immediate(2.0));
        assert!((log_prob_2.as_f64() - 0.5_f64.ln()).abs() < 1e-10);

        // Test log probability for invalid category
        let log_prob_invalid = dist.log_prob(Value::immediate(3.0));
        assert_eq!(log_prob_invalid.as_f64(), f64::NEG_INFINITY);

        // Test sampling produces valid categories
        let mut rng = Rng::new();
        for _ in 0..10 {
            let sample = dist.sample(&mut rng).as_f64() as usize;
            assert!(sample < 3);
        }
    }

    #[test]
    fn test_uniform_categorical() {
        let dist = uniform_categorical(4);

        // All categories should have equal probability
        let log_prob_expected = (0.25_f64).ln();

        for i in 0..4 {
            let log_prob = dist.log_prob(Value::immediate(f64::from(i)));
            assert!((log_prob.as_f64() - log_prob_expected).abs() < 1e-10);
        }

        // Test sampling
        let mut rng = Rng::new();
        for _ in 0..10 {
            let sample = dist.sample(&mut rng).as_f64() as usize;
            assert!(sample < 4);
        }
    }

    #[test]
    fn test_categorical_normalization() {
        // Test that unnormalized probabilities are handled correctly
        let probs = vec![2.0, 3.0, 5.0]; // Sum = 10
        let dist = categorical(probs);

        // Check normalized log probabilities
        let log_prob_0 = dist.log_prob(Value::immediate(0.0));
        assert!((log_prob_0.as_f64() - (0.2_f64).ln()).abs() < 1e-10);

        let log_prob_1 = dist.log_prob(Value::immediate(1.0));
        assert!((log_prob_1.as_f64() - (0.3_f64).ln()).abs() < 1e-10);

        let log_prob_2 = dist.log_prob(Value::immediate(2.0));
        assert!((log_prob_2.as_f64() - (0.5_f64).ln()).abs() < 1e-10);
    }
}
