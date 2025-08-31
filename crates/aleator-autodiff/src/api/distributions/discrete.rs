//! Discrete distributions that work with Value types.

use super::{DistInfo, ValueDistribution};
use crate::api::values::TrackedValue;
use crate::infrastructure::distributions::{
    BernoulliFamily, BinomialFamily, CategoricalFamily, DiscreteUniformFamily, GeometricFamily, NegativeBinomialFamily,
    PoissonFamily,
};
use aleator_distributions::Distribution;
use aleator_math::log_gamma;
use fastrand::Rng;

/// Bernoulli distribution with Value parameter.
///
/// This mirrors `aleator_core::distributions::Bernoulli` but works with Value types.
#[derive(Clone, Debug)]
pub struct Bernoulli {
    /// Probability of success (0 ≤ p ≤ 1)
    pub p: TrackedValue,
}

impl Bernoulli {
    /// Create a new Bernoulli distribution.
    pub fn new(p: impl Into<TrackedValue>) -> Self {
        Self { p: p.into() }
    }
}

impl ValueDistribution for Bernoulli {
    type Family = BernoulliFamily;

    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let p = self.p.as_f64();
        let sample = if rng.f64() < p { 1.0 } else { 0.0 };
        TrackedValue::immediate(sample)
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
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

            TrackedValue::immediate(log_prob)
        } else {
            // Graph-based log_prob computation for autodiff
            // For Bernoulli, observed value should be immediate (0 or 1), but p can be a graph node
            // This branch should rarely be hit in practice, but we handle it for completeness

            // Since we can't know the exact value at compile time, we need to implement
            // the general case: log_prob = x * log(p) + (1-x) * log(1-p)
            // where x is the observed value (0 or 1)

            let log_p = self.p.ln();
            let one_minus_p = TrackedValue::immediate(1.0) - self.p;
            let log_one_minus_p = one_minus_p.ln();

            // log_prob = value * log(p) + (1 - value) * log(1 - p)
            let first_term = value * log_p;
            let second_term = (TrackedValue::immediate(1.0) - value) * log_one_minus_p;

            first_term + second_term
        }
    }

    fn dist_info(&self) -> DistInfo {
        DistInfo::new("Bernoulli", vec![self.p])
    }
}

/// Factory function for creating a Bernoulli distribution.
pub fn bernoulli(p: impl Into<TrackedValue>) -> Bernoulli {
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
    pub probs: Vec<TrackedValue>,
    /// Cumulative probabilities for sampling (computed from probs)
    cumulative: Vec<f64>,
}

impl Categorical {
    /// Create a new categorical distribution.
    ///
    /// The probabilities will be normalized to sum to 1.
    pub fn new(probs: Vec<impl Into<TrackedValue>>) -> Self {
        let value_probs: Vec<TrackedValue> = probs.into_iter().map(std::convert::Into::into).collect();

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
    type Family = CategoricalFamily;

    fn sample(&self, rng: &mut Rng) -> TrackedValue {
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

        TrackedValue::immediate(idx as f64)
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        // The observed value must be an immediate value (the category index)
        // even when probabilities are graph nodes
        if !value.is_immediate() {
            // Categorical observations must be immediate values
            return TrackedValue::immediate(f64::NEG_INFINITY);
        }

        let idx = value.as_f64() as usize;

        if idx >= self.probs.len() {
            return TrackedValue::immediate(f64::NEG_INFINITY);
        }

        // Check if all probabilities are immediate values
        let all_immediate = self.probs.iter().all(super::super::values::TrackedValue::is_immediate);

        if all_immediate {
            // Fast path: all probabilities are immediate values
            let prob = self.probs[idx].as_f64();
            // Normalize by sum
            let sum: f64 = self.probs.iter().map(super::super::values::TrackedValue::as_f64).sum();
            TrackedValue::immediate((prob / sum).ln())
        } else {
            // Graph-based computation: at least one probability is a graph node
            // Get the probability value at the observed index
            let prob = self.probs[idx];

            // Compute normalization constant (sum of all probabilities)
            let sum = self
                .probs
                .iter()
                .copied()
                .reduce(|a, b| a + b)
                .unwrap_or_else(|| TrackedValue::immediate(0.0));

            // Return log(prob / sum) = log(prob) - log(sum)
            let normalized_prob = prob / sum;
            normalized_prob.ln()
        }
    }

    fn dist_info(&self) -> DistInfo {
        DistInfo::new("Categorical", self.probs.clone())
    }
}

/// Factory function for creating a categorical distribution.
pub fn categorical(probs: Vec<impl Into<TrackedValue>>) -> Categorical {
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

/// Binomial distribution with Value parameters.
///
/// This mirrors `aleator_core::distributions::Binomial` but works with Value types.
#[derive(Clone, Debug)]
pub struct Binomial {
    /// Number of trials (n ≥ 0)
    pub n: TrackedValue,
    /// Probability of success in each trial (0 ≤ p ≤ 1)
    pub p: TrackedValue,
}

impl Binomial {
    /// Create a new binomial distribution.
    pub fn new(n: impl Into<TrackedValue>, p: impl Into<TrackedValue>) -> Self {
        Self {
            n: n.into(),
            p: p.into(),
        }
    }
}

impl ValueDistribution for Binomial {
    type Family = BinomialFamily;

    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let n = self.n.as_f64() as u32;
        let p = self.p.as_f64();

        // Use aleator-core's binomial sampling
        let dist = aleator_distributions::binomial(n, p);
        let sample = dist.sample(rng);
        TrackedValue::immediate(sample)
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        if value.is_immediate() {
            let k = value.as_f64();
            let n = self.n.as_f64();
            let p = self.p.as_f64();

            // Check for invalid values
            if k < 0.0 || k > n || k.floor() != k {
                return TrackedValue::immediate(f64::NEG_INFINITY);
            }

            // Compute log binomial coefficient using log_gamma
            // log(n choose k) = log_gamma(n+1) - log_gamma(k+1) - log_gamma(n-k+1)
            let log_coeff = log_gamma(n + 1.0) - log_gamma(k + 1.0) - log_gamma(n - k + 1.0);
            let log_prob = (n - k).mul_add((1.0 - p).ln(), k.mul_add(p.ln(), log_coeff));

            TrackedValue::immediate(log_prob)
        } else {
            // Graph-based computation - this is rare for discrete distributions
            // as observed values are typically immediate
            let n = self.n;
            let k = value;

            // For graph mode, we approximate the binomial coefficient
            // using Stirling's approximation via log_gamma
            let log_n_factorial = (n + TrackedValue::immediate(1.0)).log_gamma();
            let log_k_factorial = (k + TrackedValue::immediate(1.0)).log_gamma();
            let n_minus_k = n - k;
            let log_n_minus_k_factorial = (n_minus_k + TrackedValue::immediate(1.0)).log_gamma();

            let log_coeff = log_n_factorial - log_k_factorial - log_n_minus_k_factorial;
            let log_p = self.p.ln();
            let one_minus_p = TrackedValue::immediate(1.0) - self.p;
            let log_one_minus_p = one_minus_p.ln();

            log_coeff + k * log_p + n_minus_k * log_one_minus_p
        }
    }

    fn dist_info(&self) -> DistInfo {
        DistInfo::new("Binomial", vec![self.n, self.p])
    }
}

/// Factory function for creating a binomial distribution.
pub fn binomial(n: impl Into<TrackedValue>, p: impl Into<TrackedValue>) -> Binomial {
    Binomial::new(n, p)
}

/// Geometric distribution with Value parameter.
///
/// This mirrors `aleator_core::distributions::Geometric` but works with Value types.
/// Models the number of failures before the first success.
#[derive(Clone, Debug)]
pub struct Geometric {
    /// Probability of success (0 < p ≤ 1)
    pub p: TrackedValue,
}

impl Geometric {
    /// Create a new geometric distribution.
    pub fn new(p: impl Into<TrackedValue>) -> Self {
        Self { p: p.into() }
    }
}

impl ValueDistribution for Geometric {
    type Family = GeometricFamily;

    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let p = self.p.as_f64();

        // Use inverse transform method
        let u = rng.f64();
        let sample = u.log(1.0 - p);
        TrackedValue::immediate(sample.floor())
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        if value.is_immediate() {
            let k = value.as_f64();
            let p = self.p.as_f64();

            // Check for invalid values
            if k < 0.0 || k.floor() != k {
                return TrackedValue::immediate(f64::NEG_INFINITY);
            }

            // log P(X = k) = k * log(1 - p) + log(p)
            let log_prob = k.mul_add((1.0 - p).ln(), p.ln());
            TrackedValue::immediate(log_prob)
        } else {
            // Graph-based computation
            let one_minus_p = TrackedValue::immediate(1.0) - self.p;
            value * one_minus_p.ln() + self.p.ln()
        }
    }

    fn dist_info(&self) -> DistInfo {
        DistInfo::new("Geometric", vec![self.p])
    }
}

/// Factory function for creating a geometric distribution.
pub fn geometric(p: impl Into<TrackedValue>) -> Geometric {
    Geometric::new(p)
}

/// Discrete uniform distribution with Value parameters.
///
/// This mirrors `aleator_core::distributions::DiscreteUniform` but works with Value types.
#[derive(Clone, Debug)]
pub struct DiscreteUniform {
    /// Minimum value (inclusive)
    pub min: TrackedValue,
    /// Maximum value (inclusive)
    pub max: TrackedValue,
}

impl DiscreteUniform {
    /// Create a new discrete uniform distribution.
    pub fn new(min: impl Into<TrackedValue>, max: impl Into<TrackedValue>) -> Self {
        Self {
            min: min.into(),
            max: max.into(),
        }
    }
}

impl ValueDistribution for DiscreteUniform {
    type Family = DiscreteUniformFamily;

    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let min = self.min.as_f64() as i32;
        let max = self.max.as_f64() as i32;

        let range = (max - min + 1) as u32;
        let sample = min + (rng.u32(0..range) as i32);
        TrackedValue::immediate(f64::from(sample))
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        if value.is_immediate() {
            let x = value.as_f64();
            let min = self.min.as_f64();
            let max = self.max.as_f64();

            // Check if value is an integer in range
            if x.floor() != x || x < min || x > max {
                return TrackedValue::immediate(f64::NEG_INFINITY);
            }

            // All values in range have equal probability
            let range = max - min + 1.0;
            TrackedValue::immediate(-range.ln())
        } else {
            // Graph-based computation
            let range = self.max - self.min + TrackedValue::immediate(1.0);
            -range.ln()
        }
    }

    fn dist_info(&self) -> DistInfo {
        DistInfo::new("DiscreteUniform", vec![self.min, self.max])
    }
}

/// Factory function for creating a discrete uniform distribution.
pub fn discrete_uniform(min: impl Into<TrackedValue>, max: impl Into<TrackedValue>) -> DiscreteUniform {
    DiscreteUniform::new(min, max)
}

/// Negative binomial distribution with Value parameters.
///
/// This mirrors `aleator_core::distributions::NegativeBinomial` but works with Value types.
/// Models the number of failures before r successes.
#[derive(Clone, Debug)]
pub struct NegativeBinomial {
    /// Number of successes required (r > 0)
    pub r: TrackedValue,
    /// Probability of success in each trial (0 < p ≤ 1)
    pub p: TrackedValue,
}

impl NegativeBinomial {
    /// Create a new negative binomial distribution.
    pub fn new(r: impl Into<TrackedValue>, p: impl Into<TrackedValue>) -> Self {
        Self {
            r: r.into(),
            p: p.into(),
        }
    }
}

impl ValueDistribution for NegativeBinomial {
    type Family = NegativeBinomialFamily;

    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let r = self.r.as_f64();
        let p = self.p.as_f64();

        // Use Gamma-Poisson mixture
        let shape = r;
        let scale = (1.0 - p) / p;
        let lambda = aleator_distributions::sampling::gamma_with_rng(shape, scale, rng);

        // Sample from Poisson(lambda)
        let mut k = 0.0;
        let mut prod = 1.0;
        let e_neg_lambda = (-lambda).exp();

        loop {
            prod *= rng.f64();
            if prod < e_neg_lambda {
                break;
            }
            k += 1.0;
        }

        TrackedValue::immediate(k)
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        if value.is_immediate() {
            let k = value.as_f64();
            let r = self.r.as_f64();
            let p = self.p.as_f64();

            // Check for invalid values
            if k < 0.0 || k.floor() != k {
                return TrackedValue::immediate(f64::NEG_INFINITY);
            }

            // log P(X = k) = log Γ(r + k) - log Γ(r) - log k! + r * log(p) + k * log(1 - p)
            let log_gamma_r_plus_k = log_gamma(r + k);
            let log_gamma_r = log_gamma(r);
            let log_factorial_k = log_gamma(k + 1.0);

            let log_prob = k.mul_add(
                (1.0 - p).ln(),
                r.mul_add(p.ln(), log_gamma_r_plus_k - log_gamma_r - log_factorial_k),
            );

            TrackedValue::immediate(log_prob)
        } else {
            // Graph-based computation
            let r_plus_k = self.r + value;
            let log_gamma_r_plus_k = r_plus_k.log_gamma();
            let log_gamma_r = self.r.log_gamma();
            let k_plus_one = value + TrackedValue::immediate(1.0);
            let log_factorial_k = k_plus_one.log_gamma();

            let log_p = self.p.ln();
            let one_minus_p = TrackedValue::immediate(1.0) - self.p;
            let log_one_minus_p = one_minus_p.ln();

            log_gamma_r_plus_k - log_gamma_r - log_factorial_k + self.r * log_p + value * log_one_minus_p
        }
    }

    fn dist_info(&self) -> DistInfo {
        DistInfo::new("NegativeBinomial", vec![self.r, self.p])
    }
}

/// Factory function for creating a negative binomial distribution.
pub fn negative_binomial(r: impl Into<TrackedValue>, p: impl Into<TrackedValue>) -> NegativeBinomial {
    NegativeBinomial::new(r, p)
}

/// Poisson distribution with rate parameter λ.
///
/// The Poisson distribution models the number of events occurring in a fixed interval.
#[derive(Clone, Debug)]
pub struct Poisson {
    /// Rate parameter (λ > 0)
    pub lambda: TrackedValue,
}

impl Poisson {
    /// Create a new Poisson distribution.
    pub fn new(lambda: impl Into<TrackedValue>) -> Self {
        Self { lambda: lambda.into() }
    }
}

impl ValueDistribution for Poisson {
    type Family = PoissonFamily;

    fn sample(&self, rng: &mut Rng) -> TrackedValue {
        let lambda = self.lambda.as_f64();

        // Simple Poisson sampling using inverse transform method
        let mut k = 0.0;
        let mut p = 1.0;
        let l = (-lambda).exp();

        loop {
            p *= rng.f64();
            if p <= l {
                break;
            }
            k += 1.0;
        }

        TrackedValue::immediate(k)
    }

    fn log_prob(&self, value: TrackedValue) -> TrackedValue {
        if value.is_immediate() && self.lambda.is_immediate() {
            // Immediate computation
            let k = value.as_f64();
            let lambda = self.lambda.as_f64();

            // Check for invalid values
            if k < 0.0 || k.floor() != k || lambda <= 0.0 {
                return TrackedValue::immediate(f64::NEG_INFINITY);
            }

            // log P(X = k) = k * log(λ) - λ - log(k!)
            let log_factorial_k = log_gamma(k + 1.0);
            let log_prob = k.mul_add(lambda.ln(), -lambda) - log_factorial_k;

            TrackedValue::immediate(log_prob)
        } else {
            // Graph-based computation
            // log P(X = k) = k * log(λ) - λ - log(k!)
            let log_lambda = self.lambda.ln();
            let k_log_lambda = value * log_lambda;

            // For factorial, we use log_gamma(k + 1)
            let k_plus_one = value + TrackedValue::immediate(1.0);
            let log_factorial_k = k_plus_one.log_gamma();

            // Combine terms: k * log(λ) - λ - log(k!)
            k_log_lambda - self.lambda - log_factorial_k
        }
    }

    fn dist_info(&self) -> DistInfo {
        DistInfo::new("Poisson", vec![self.lambda])
    }
}

/// Factory function for creating a Poisson distribution.
pub fn poisson(lambda: impl Into<TrackedValue>) -> Poisson {
    Poisson::new(lambda)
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
        let log_prob_success = dist.log_prob(TrackedValue::immediate(1.0));
        assert!((log_prob_success.as_f64() - 0.7_f64.ln()).abs() < 1e-10);

        // Test log probability for failure (0.0)
        let log_prob_failure = dist.log_prob(TrackedValue::immediate(0.0));
        assert!((log_prob_failure.as_f64() - 0.3_f64.ln()).abs() < 1e-10);

        // Test log probability for invalid value
        let log_prob_invalid = dist.log_prob(TrackedValue::immediate(0.5));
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
        let log_prob_0 = dist.log_prob(TrackedValue::immediate(0.0));
        let log_prob_1 = dist.log_prob(TrackedValue::immediate(1.0));
        assert!((log_prob_0.as_f64() - log_prob_1.as_f64()).abs() < 1e-10);
    }

    #[test]
    fn test_categorical_distribution() {
        let probs = vec![0.2, 0.3, 0.5];
        let dist = categorical(probs);

        // Check that probabilities are stored
        assert_eq!(dist.probs.len(), 3);

        // Test log probability for valid categories
        let log_prob_0 = dist.log_prob(TrackedValue::immediate(0.0));
        assert!((log_prob_0.as_f64() - 0.2_f64.ln()).abs() < 1e-10);

        let log_prob_1 = dist.log_prob(TrackedValue::immediate(1.0));
        assert!((log_prob_1.as_f64() - 0.3_f64.ln()).abs() < 1e-10);

        let log_prob_2 = dist.log_prob(TrackedValue::immediate(2.0));
        assert!((log_prob_2.as_f64() - 0.5_f64.ln()).abs() < 1e-10);

        // Test log probability for invalid category
        let log_prob_invalid = dist.log_prob(TrackedValue::immediate(3.0));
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
            let log_prob = dist.log_prob(TrackedValue::immediate(f64::from(i)));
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
        let log_prob_0 = dist.log_prob(TrackedValue::immediate(0.0));
        assert!((log_prob_0.as_f64() - (0.2_f64).ln()).abs() < 1e-10);

        let log_prob_1 = dist.log_prob(TrackedValue::immediate(1.0));
        assert!((log_prob_1.as_f64() - (0.3_f64).ln()).abs() < 1e-10);

        let log_prob_2 = dist.log_prob(TrackedValue::immediate(2.0));
        assert!((log_prob_2.as_f64() - (0.5_f64).ln()).abs() < 1e-10);
    }
}
