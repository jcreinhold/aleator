pub mod beta;
pub mod cauchy;
pub mod chi_square;
pub mod exponential;
pub mod f_distribution;
pub mod gamma;
pub mod half_cauchy;
pub mod inverse_gamma;
pub mod laplace;
pub mod log_normal;
pub mod logistic;
pub mod normal;
pub mod student_t;
pub mod uniform;
pub mod weibull;

pub use beta::{Beta, beta};
pub use cauchy::{Cauchy, cauchy};
pub use chi_square::{ChiSquare, chi_square};
pub use exponential::{Exponential, exponential};
pub use f_distribution::{FDistribution, f_distribution};
pub use gamma::{Gamma, gamma};
pub use half_cauchy::{HalfCauchy, half_cauchy};
pub use inverse_gamma::{InverseGamma, inverse_gamma};
pub use laplace::{Laplace, laplace};
pub use log_normal::{LogNormal, lognormal};
pub use logistic::{Logistic, logistic};
pub use normal::{Normal, normal};
pub use student_t::{StudentT, student_t};
pub use uniform::{Uniform, uniform};
pub use weibull::{Weibull, weibull};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::values::TrackedValue;
    use aleator_distributions::Distribution;
    use approx::assert_relative_eq;
    use fastrand::Rng;
    use std::f64::consts::PI;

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
    fn test_gamma_with_tracked_value_parameters() {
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

    #[test]
    fn test_exponential_distribution() {
        let dist = exponential(2.0);

        // Check parameter
        assert_relative_eq!(dist.rate.as_f64(), 2.0);

        // Test log probability for valid positive value
        let log_prob = dist.log_prob(TrackedValue::immediate(1.0));
        let expected = 2.0_f64.ln() - 2.0; // log(rate) - rate * x
        assert_relative_eq!(log_prob.as_f64(), expected);

        // Test log probability for invalid negative value
        let log_prob_neg = dist.log_prob(TrackedValue::immediate(-1.0));
        assert_eq!(log_prob_neg.as_f64(), f64::NEG_INFINITY);

        // Test sampling produces non-negative values
        let mut rng = Rng::new();
        for _ in 0..10 {
            let sample = dist.sample(&mut rng).as_f64();
            assert!(sample >= 0.0);
        }
    }
}
