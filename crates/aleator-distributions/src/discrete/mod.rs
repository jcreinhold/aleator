pub mod bernoulli;
pub mod binomial;
pub mod categorical;
pub mod discrete_uniform;
pub mod geometric;
pub mod negative_binomial;

pub use bernoulli::{Bernoulli, BernoulliParams};
pub use binomial::{Binomial, BinomialParams};
pub use categorical::{Categorical, CategoricalParams};
pub use discrete_uniform::{DiscreteUniform, DiscreteUniformParams};
pub use geometric::{Geometric, GeometricParams};
pub use negative_binomial::{NegativeBinomial, NegativeBinomialParams};

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]
    use super::*;
    use crate::Distribution;
    use crate::sampling::new_rng;

    #[test]
    fn test_bernoulli_fair() {
        let dist = Bernoulli::fair();
        assert!((dist.p() - 0.5).abs() < f64::EPSILON);

        let mut rng = new_rng();
        let mut successes = 0;
        let n = 10000;

        for _ in 0..n {
            if (dist.sample(&mut rng) - 1.0).abs() < f64::EPSILON {
                successes += 1;
            }
        }

        // Should be approximately 50%
        let rate = f64::from(successes) / f64::from(n);
        assert!((rate - 0.5).abs() < 0.02);
    }

    #[test]
    fn test_bernoulli_extreme() {
        let always = Bernoulli::always();
        let never = Bernoulli::never();
        let mut rng = new_rng();

        // Always should always return 1
        for _ in 0..100 {
            assert!((always.sample(&mut rng) - 1.0).abs() < f64::EPSILON);
        }

        // Never should always return 0
        for _ in 0..100 {
            assert!((never.sample(&mut rng) - 0.0).abs() < f64::EPSILON);
        }
    }

    #[test]
    fn test_bernoulli_log_prob() {
        let dist = Bernoulli::new(0.7);

        // Log prob of success
        let log_p_1 = dist.log_prob(1.0);
        assert!((log_p_1 - 0.7_f64.ln()).abs() < 1e-10);

        // Log prob of failure
        let log_p_0 = dist.log_prob(0.0);
        assert!((log_p_0 - 0.3_f64.ln()).abs() < 1e-10);

        // Invalid values
        assert!((dist.log_prob(0.5)).is_infinite() && (dist.log_prob(0.5)).is_sign_negative());
        assert!((dist.log_prob(2.0)).is_infinite() && (dist.log_prob(2.0)).is_sign_negative());
    }

    #[test]
    fn test_categorical_uniform() {
        let dist = Categorical::uniform(6);
        assert!(dist.num_categories() == 6);

        // All probabilities should be 1/6
        for i in 0..6 {
            assert!((dist.prob(i).expect("prob should exist for valid index") - 1.0 / 6.0).abs() < 1e-10);
        }

        let mut rng = new_rng();
        let mut counts = vec![0; 6];
        let n = 60000;

        for _ in 0..n {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let k = dist.sample(&mut rng) as usize;
            counts[k] += 1;
        }

        // Each category should get approximately 1/6 of samples
        for count in counts {
            let rate = f64::from(count) / f64::from(n);
            assert!((rate - 1.0 / 6.0).abs() < 0.01);
        }
    }

    #[test]
    fn test_categorical_weighted() {
        // Weights don't need to sum to 1
        let dist = Categorical::new(&[1.0, 2.0, 3.0, 4.0]);
        assert!(dist.num_categories() == 4);

        // Check normalized probabilities
        assert!((dist.prob(0).expect("prob should exist for index 0") - 0.1).abs() < 1e-10);
        assert!((dist.prob(1).expect("prob should exist for index 1") - 0.2).abs() < 1e-10);
        assert!((dist.prob(2).expect("prob should exist for index 2") - 0.3).abs() < 1e-10);
        assert!((dist.prob(3).expect("prob should exist for index 3") - 0.4).abs() < 1e-10);
    }

    #[test]
    fn test_categorical_log_prob() {
        let dist = Categorical::new(&[0.1, 0.3, 0.6]);

        // Valid categories
        assert!((dist.log_prob(0.0) - 0.1_f64.ln()).abs() < 1e-10);
        assert!((dist.log_prob(1.0) - 0.3_f64.ln()).abs() < 1e-10);
        assert!((dist.log_prob(2.0) - 0.6_f64.ln()).abs() < 1e-10);

        // Invalid categories
        assert!((dist.log_prob(3.0)).is_infinite() && (dist.log_prob(3.0)).is_sign_negative());
        assert!((dist.log_prob(-1.0)).is_infinite() && (dist.log_prob(-1.0)).is_sign_negative());
        assert!((dist.log_prob(0.5)).is_infinite() && (dist.log_prob(0.5)).is_sign_negative());
    }

    #[test]
    #[should_panic(expected = "Probability must be in [0, 1]")]
    fn test_bernoulli_invalid_p() {
        let _ = Bernoulli::new(1.5);
    }

    #[test]
    #[should_panic(expected = "Weights cannot be empty")]
    fn test_categorical_empty() {
        drop(Categorical::new(&[]));
    }

    #[test]
    #[should_panic(expected = "Weights must sum to positive value")]
    fn test_categorical_all_zero() {
        drop(Categorical::new(&[0.0, 0.0, 0.0]));
    }

    #[test]
    #[should_panic(expected = "Number of categories must be positive")]
    fn test_categorical_uniform_zero() {
        drop(Categorical::uniform(0));
    }
}
