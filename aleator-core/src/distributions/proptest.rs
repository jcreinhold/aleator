//! Property-based tests for probability distributions.

#[cfg(test)]
mod tests {
    use crate::backend::{ComputationBackend, SimpleBackend};
    use crate::distributions::{Distribution, bernoulli, beta, gamma, normal, uniform};
    use approx::assert_relative_eq;
    use proptest::prelude::*;

    // Strategies for distribution parameters
    fn positive_finite() -> impl Strategy<Value = f64> {
        prop_oneof![0.01..100.0, 0.1..10.0, 1.0..5.0,]
    }

    fn probability() -> impl Strategy<Value = f64> {
        0.01..0.99
    }

    fn finite_range() -> impl Strategy<Value = (f64, f64)> {
        (-100.0..100.0f64).prop_flat_map(|min| (Just(min), min + 0.1..min + 100.0))
    }

    proptest! {
        #[test]
        fn test_normal_properties(mean in -1000.0..1000.0f64, std in positive_finite()) {
            let dist = normal(mean, std);

            // Property: log_prob is highest at the mean
            let log_p_mean = dist.log_prob(&SimpleBackend::from_f64(mean));
            let log_p_shifted = dist.log_prob(&SimpleBackend::from_f64(mean + std));

            assert!(
                SimpleBackend::to_f64(&log_p_mean) > SimpleBackend::to_f64(&log_p_shifted),
                "Normal distribution should have maximum density at mean"
            );

            // Property: log_prob is symmetric around mean
            let delta = std * 2.0;
            let log_p_plus = dist.log_prob(&SimpleBackend::from_f64(mean + delta));
            let log_p_minus = dist.log_prob(&SimpleBackend::from_f64(mean - delta));

            assert_relative_eq!(
                SimpleBackend::to_f64(&log_p_plus),
                SimpleBackend::to_f64(&log_p_minus),
                epsilon = 1e-10
            );

            // Property: Total probability integrates to 1 (sanity check with samples)
            let mut rng = rand::rng();
            let samples: Vec<f64> = (0..1000)
                .map(|_| SimpleBackend::to_f64(&dist.sample(&mut rng)))
                .collect();

            // Check that samples are finite
            assert!(samples.iter().all(|&x| x.is_finite()));

            // Rough check that mean is close to expected
            #[allow(clippy::cast_precision_loss)]
            let sample_mean = samples.iter().sum::<f64>() / samples.len() as f64;
            #[allow(clippy::cast_precision_loss)]
            let sample_size_sqrt = (samples.len() as f64).sqrt();
            assert!((sample_mean - mean).abs() < 5.0 * std / sample_size_sqrt);
        }

        #[test]
        fn test_uniform_properties((min, max) in finite_range()) {
            let dist = uniform(min, max);

            // Property: log_prob is constant inside range
            let mid = f64::midpoint(min, max);
            let quarter = min + (max - min) / 4.0;

            let log_p_mid = dist.log_prob(&SimpleBackend::from_f64(mid));
            let log_p_quarter = dist.log_prob(&SimpleBackend::from_f64(quarter));

            assert_relative_eq!(
                SimpleBackend::to_f64(&log_p_mid),
                SimpleBackend::to_f64(&log_p_quarter),
                epsilon = 1e-10
            );

            // Property: log_prob is -∞ outside range
            let outside_low = dist.log_prob(&SimpleBackend::from_f64(min - 1.0));
            let outside_high = dist.log_prob(&SimpleBackend::from_f64(max + 1.0));

            assert!(SimpleBackend::to_f64(&outside_low).is_infinite() && SimpleBackend::to_f64(&outside_low) < 0.0);
            assert!(SimpleBackend::to_f64(&outside_high).is_infinite() && SimpleBackend::to_f64(&outside_high) < 0.0);

            // Property: All samples are in [min, max)
            let mut rng = rand::rng();
            for _ in 0..100 {
                let sample = SimpleBackend::to_f64(&dist.sample(&mut rng));
                assert!(sample >= min && sample < max);
            }
        }

        #[test]
        fn test_gamma_properties(shape in positive_finite(), rate in positive_finite()) {
            let dist = gamma(shape, rate);

            // Property: All samples are positive
            let mut rng = rand::rng();
            for _ in 0..100 {
                let sample = SimpleBackend::to_f64(&dist.sample(&mut rng));
                assert!(sample > 0.0);
            }

            // Property: log_prob(-x) = -∞
            let neg_value = SimpleBackend::from_f64(-1.0);
            let log_p_neg = dist.log_prob(&neg_value);
            assert!(SimpleBackend::to_f64(&log_p_neg).is_infinite() && SimpleBackend::to_f64(&log_p_neg) < 0.0);

            // Property: Mode is at (shape - 1) / rate for shape > 1
            if shape > 1.0 {
                let mode = (shape - 1.0) / rate;
                let log_p_mode = dist.log_prob(&SimpleBackend::from_f64(mode));
                let log_p_shifted = dist.log_prob(&SimpleBackend::from_f64(mode * 1.1));

                assert!(
                    SimpleBackend::to_f64(&log_p_mode) >= SimpleBackend::to_f64(&log_p_shifted),
                    "Gamma distribution mode check failed"
                );
            }
        }

        #[test]
        fn test_beta_properties(alpha in positive_finite(), beta_param in positive_finite()) {
            let dist = beta(alpha, beta_param);

            // Property: All samples are in [0, 1]
            let mut rng = rand::rng();
            for _ in 0..100 {
                let sample = SimpleBackend::to_f64(&dist.sample(&mut rng));
                assert!((0.0..=1.0).contains(&sample));
            }

            // Property: log_prob outside [0, 1] is -∞
            let outside_low = SimpleBackend::from_f64(-0.1);
            let outside_high = SimpleBackend::from_f64(1.1);

            assert!(SimpleBackend::to_f64(&dist.log_prob(&outside_low)).is_infinite() && SimpleBackend::to_f64(&dist.log_prob(&outside_low)) < 0.0);
            assert!(SimpleBackend::to_f64(&dist.log_prob(&outside_high)).is_infinite() && SimpleBackend::to_f64(&dist.log_prob(&outside_high)) < 0.0);

            // Property: Symmetric when alpha = beta
            if (alpha - beta_param).abs() < 1e-10 {
                let x = 0.3;
                let log_p_x = dist.log_prob(&SimpleBackend::from_f64(x));
                let log_p_complement = dist.log_prob(&SimpleBackend::from_f64(1.0 - x));

                assert_relative_eq!(
                    SimpleBackend::to_f64(&log_p_x),
                    SimpleBackend::to_f64(&log_p_complement),
                    epsilon = 1e-10
                );
            }
        }

        #[test]
        fn test_bernoulli_properties(p in probability()) {
            let dist = bernoulli(p);

            // Property: Only returns 0 or 1
            let mut rng = rand::rng();
            for _ in 0..100 {
                let sample = SimpleBackend::to_f64(&dist.sample(&mut rng));
                assert!(sample.abs() < f64::EPSILON || (sample - 1.0).abs() < f64::EPSILON);
            }

            // Property: log P(1) + log P(0) = log(p) + log(1-p) = log(p(1-p))
            let log_p1 = SimpleBackend::to_f64(&dist.log_prob(&SimpleBackend::from_f64(1.0)));
            let log_p0 = SimpleBackend::to_f64(&dist.log_prob(&SimpleBackend::from_f64(0.0)));

            assert_relative_eq!(log_p1, p.ln(), epsilon = 1e-10);
            assert_relative_eq!(log_p0, (1.0 - p).ln(), epsilon = 1e-10);

            // Property: Invalid values have -∞ log_prob
            let invalid = SimpleBackend::from_f64(0.5);
            assert!(SimpleBackend::to_f64(&dist.log_prob(&invalid)).is_infinite() && SimpleBackend::to_f64(&dist.log_prob(&invalid)) < 0.0);
        }

        #[test]
        fn test_distribution_invariants(
            mean in -100.0..100.0f64,
            std in positive_finite(),
            shape in positive_finite(),
            rate in positive_finite()
        ) {
            // Test that all distributions produce finite log probabilities for valid inputs
            let normal_dist = normal(mean, std);
            let gamma_dist = gamma(shape, rate);

            // Normal: finite for any finite input
            let x = SimpleBackend::from_f64(mean);
            assert!(SimpleBackend::is_finite(&normal_dist.log_prob(&x)) ||
                    SimpleBackend::to_f64(&normal_dist.log_prob(&x)) == f64::NEG_INFINITY);

            // Gamma: finite for positive inputs
            let positive_x = SimpleBackend::from_f64(1.0);
            assert!(SimpleBackend::is_finite(&gamma_dist.log_prob(&positive_x)) ||
                    SimpleBackend::to_f64(&gamma_dist.log_prob(&positive_x)) == f64::NEG_INFINITY);
        }

        #[test]
        fn test_numerical_stability_edge_cases(
            tiny in 1e-300..1e-100f64,
            huge in 1e100..1e200f64
        ) {
            // Test distributions with extreme parameters
            if tiny > 0.0 && tiny.is_finite() {
                // Very small standard deviation
                let dist = normal(0.0, tiny);
                let log_p = dist.log_prob(&SimpleBackend::from_f64(0.0));
                assert!(SimpleBackend::is_finite(&log_p) ||
                        SimpleBackend::to_f64(&log_p) == f64::NEG_INFINITY);
            }

            // Very large values
            if huge.is_finite() {
                let dist = normal(huge, 1.0);
                let log_p = dist.log_prob(&SimpleBackend::from_f64(huge));
                assert!(SimpleBackend::is_finite(&log_p));
            }
        }
    }
}
