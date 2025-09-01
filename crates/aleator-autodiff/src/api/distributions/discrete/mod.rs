pub mod bernoulli;
pub mod binomial;
pub mod categorical;
pub mod discrete_uniform;
pub mod geometric;
pub mod negative_binomial;
pub mod poisson;

pub use bernoulli::{Bernoulli, BernoulliParams, bernoulli, flip};
pub use binomial::{Binomial, BinomialParams, binomial};
pub use categorical::{Categorical, CategoricalParams, categorical};
pub use discrete_uniform::{DiscreteUniform, DiscreteUniformParams, discrete_uniform};
pub use geometric::{Geometric, GeometricParams, geometric};
pub use negative_binomial::{NegativeBinomial, NegativeBinomialParams, negative_binomial};
pub use poisson::{Poisson, PoissonParams, poisson};

/// Factory function for creating a uniform categorical distribution.
///
/// All categories have equal probability.
pub fn uniform_categorical(n: usize) -> Categorical {
    let prob = 1.0 / n as f64;
    let probs = vec![prob; n];
    Categorical::new(probs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::values::TrackedValue;
    use aleator_distributions::Distribution;
    use approx::assert_relative_eq;
    use fastrand::Rng;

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
        let dist = flip();

        // Check that p = 0.5
        assert_relative_eq!(dist.p.as_f64(), 0.5);

        // Log probabilities should be equal for 0 and 1
        let log_prob_0 = dist.log_prob(TrackedValue::immediate(0.0));
        let log_prob_1 = dist.log_prob(TrackedValue::immediate(1.0));
        assert!((log_prob_0.as_f64() - log_prob_1.as_f64()).abs() < 1e-10);
    }

    #[test]
    fn test_poisson_distribution() {
        let dist = poisson(2.0);

        // Check parameter
        assert_relative_eq!(dist.rate.as_f64(), 2.0);

        // Test log probability for valid integer value
        let log_prob = dist.log_prob(TrackedValue::immediate(1.0));
        let expected = 2.0_f64.ln() - 2.0; // k*ln(λ) - λ - ln(k!) with k=1
        assert_relative_eq!(log_prob.as_f64(), expected);

        // Test log probability for invalid negative value
        let log_prob_neg = dist.log_prob(TrackedValue::immediate(-1.0));
        assert_eq!(log_prob_neg.as_f64(), f64::NEG_INFINITY);

        // Test sampling produces non-negative integers
        let mut rng = Rng::new();
        for _ in 0..10 {
            let sample = dist.sample(&mut rng).as_f64();
            assert!(sample >= 0.0);
            assert!(sample.fract().abs() < f64::EPSILON); // Should be integer
        }
    }

    #[test]
    fn test_discrete_uniform_distribution() {
        let dist = discrete_uniform(1, 6);

        // Check parameters
        assert_relative_eq!(dist.min.as_f64(), 1.0);
        assert_relative_eq!(dist.max.as_f64(), 6.0);

        // Test log probability for valid value in range
        let log_prob = dist.log_prob(TrackedValue::immediate(3.0));
        let expected = -(6.0_f64.ln()); // -log(6) since there are 6 values
        assert_relative_eq!(log_prob.as_f64(), expected);

        // Test log probability for value outside range
        let log_prob_out = dist.log_prob(TrackedValue::immediate(0.0));
        assert_eq!(log_prob_out.as_f64(), f64::NEG_INFINITY);

        // Test sampling produces integers in [1, 6]
        let mut rng = Rng::new();
        for _ in 0..20 {
            let sample = dist.sample(&mut rng).as_f64();
            assert!(sample.fract().abs() < f64::EPSILON); // Should be integer
            assert!((1.0..=6.0).contains(&sample));
        }
    }
}
