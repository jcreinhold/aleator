//! Property-based tests for computation backends.

#[cfg(test)]
mod tests {
    use aleator_core::backend::{ComputationBackend, NativeBackend};
    use approx::assert_relative_eq;
    use proptest::prelude::*;

    // Strategy for generating finite f64 values
    fn finite_f64() -> impl Strategy<Value = f64> {
        prop_oneof![
            // Normal range values
            -1e10..1e10,
            // Small values near zero
            -1e-10..1e-10,
            // Common special values
            Just(0.0),
            Just(1.0),
            Just(-1.0),
            Just(core::f64::consts::PI),
            Just(core::f64::consts::E),
        ]
    }

    // Strategy for positive finite f64 values
    fn positive_f64() -> impl Strategy<Value = f64> {
        prop_oneof![
            1e-10..1e10,
            Just(1.0),
            Just(core::f64::consts::PI),
            Just(core::f64::consts::E),
        ]
    }

    proptest! {
        #[test]
        fn test_arithmetic_properties(a in finite_f64(), b in finite_f64(), c in finite_f64()) {
            type B = NativeBackend;

            let a_s = B::from_f64(a);
            let b_s = B::from_f64(b);
            let c_s = B::from_f64(c);

            // Commutativity of addition
            assert_relative_eq!(
                B::to_f64(&B::add(&a_s, &b_s)),
                B::to_f64(&B::add(&b_s, &a_s)),
                epsilon = f64::EPSILON * 10.0
            );

            // Commutativity of multiplication
            assert_relative_eq!(
                B::to_f64(&B::mul(&a_s, &b_s)),
                B::to_f64(&B::mul(&b_s, &a_s)),
                epsilon = f64::EPSILON * 10.0
            );

            // Associativity of addition (with tolerance for floating point)
            let left = B::to_f64(&B::add(&B::add(&a_s, &b_s), &c_s));
            let right = B::to_f64(&B::add(&a_s, &B::add(&b_s, &c_s)));
            if left.is_finite() && right.is_finite() {
                assert!((left - right).abs() < 1e-10 * (left.abs() + right.abs() + 1.0));
            }

            // Identity properties
            assert_relative_eq!(
                B::to_f64(&B::add(&a_s, &B::from_f64(0.0))),
                a,
                epsilon = f64::EPSILON * 10.0
            );
            assert_relative_eq!(
                B::to_f64(&B::mul(&a_s, &B::from_f64(1.0))),
                a,
                epsilon = f64::EPSILON * 10.0
            );

            // Double negation
            assert_relative_eq!(
                B::to_f64(&B::neg(&B::neg(&a_s))),
                a,
                epsilon = f64::EPSILON * 10.0
            );
        }

        #[test]
        fn test_transcendental_properties(x in positive_f64()) {
            type B = NativeBackend;

            let x_s = B::from_f64(x);

            // log(exp(x)) = x (within reasonable range)
            if x < 100.0 {  // Avoid overflow
                let result = B::to_f64(&B::log(&B::exp(&x_s)));
                assert!((result - x).abs() < 1e-10 * x.abs());
            }

            // exp(log(x)) = x for positive x
            let result = B::to_f64(&B::exp(&B::log(&x_s)));
            assert!((result - x).abs() < 1e-10 * x.abs());

            // sqrt(x)^2 = x
            let sqrt_x = B::sqrt(&x_s);
            let result = B::to_f64(&B::mul(&sqrt_x, &sqrt_x));
            assert!((result - x).abs() < 1e-10 * x.abs());

            // Special functions consistency
            if x < 1e-5 {
                // For small x, log1p(x) should be more accurate than log(1 + x)
                let log1p_result = B::to_f64(&B::log1p(&x_s));
                let expected = x.ln_1p();
                assert!((log1p_result - expected).abs() < 1e-10);
            }
        }

        #[test]
        fn test_comparison_properties(a in finite_f64(), b in finite_f64()) {
            type B = NativeBackend;

            let a_s = B::from_f64(a);
            let b_s = B::from_f64(b);

            // max/min properties
            let max_val = B::to_f64(&B::max(&a_s, &b_s));
            let min_val = B::to_f64(&B::min(&a_s, &b_s));

            assert!(max_val >= a && max_val >= b);
            assert!(min_val <= a && min_val <= b);
            assert!((max_val - a).abs() < f64::EPSILON || (max_val - b).abs() < f64::EPSILON);
            assert!((min_val - a).abs() < f64::EPSILON || (min_val - b).abs() < f64::EPSILON);

            // Idempotence
            assert_relative_eq!(B::to_f64(&B::max(&a_s, &a_s)), a, epsilon = f64::EPSILON);
            assert_relative_eq!(B::to_f64(&B::min(&a_s, &a_s)), a, epsilon = f64::EPSILON);
        }

        #[test]
        fn test_special_value_propagation(x in finite_f64()) {
            type B = NativeBackend;

            let x_s = B::from_f64(x);
            let nan = B::from_f64(f64::NAN);
            let inf = B::from_f64(f64::INFINITY);
            let neg_inf = B::from_f64(f64::NEG_INFINITY);

            // NaN propagation
            assert!(B::is_nan(&B::add(&x_s, &nan)));
            assert!(B::is_nan(&B::mul(&x_s, &nan)));
            assert!(B::is_nan(&B::max(&x_s, &nan)));
            assert!(B::is_nan(&B::min(&x_s, &nan)));

            // Infinity arithmetic
            if x > 0.0 {
                assert!(B::to_f64(&B::mul(&x_s, &inf)).is_infinite() && B::to_f64(&B::mul(&x_s, &inf)) > 0.0);
                assert!(B::to_f64(&B::mul(&x_s, &neg_inf)).is_infinite() && B::to_f64(&B::mul(&x_s, &neg_inf)) < 0.0);
            }
            if x < 0.0 {
                assert!(B::to_f64(&B::mul(&x_s, &inf)).is_infinite() && B::to_f64(&B::mul(&x_s, &inf)) < 0.0);
                assert!(B::to_f64(&B::mul(&x_s, &neg_inf)).is_infinite() && B::to_f64(&B::mul(&x_s, &neg_inf)) > 0.0);
            }
        }

        #[test]
        fn test_numerical_stability(x in 0.0..1e-100f64) {
            type B = NativeBackend;

            let x_s = B::from_f64(x);

            // log1p should handle small values better than log(1 + x)
            if x > 0.0 {
                let log1p_val = B::log1p(&x_s);
                assert!(B::is_finite(&log1p_val));
            }

            // expm1 should handle small values
            let expm1_val = B::expm1(&x_s);
            assert!(B::is_finite(&expm1_val));
        }

        #[test]
        fn test_fma_accuracy(a in finite_f64(), b in finite_f64(), c in finite_f64()) {
            type B = NativeBackend;

            let a_s = B::from_f64(a);
            let b_s = B::from_f64(b);
            let c_s = B::from_f64(c);

            let fma_result = B::to_f64(&B::fma(&a_s, &b_s, &c_s));
            let naive_result = B::to_f64(&B::add(&B::mul(&a_s, &b_s), &c_s));

            // FMA should give same or better accuracy
            if fma_result.is_finite() && naive_result.is_finite() {
                let diff = (fma_result - naive_result).abs();
                // The difference should be small relative to the magnitude
                let scale = fma_result.abs().max(naive_result.abs()).max(1.0);
                assert!(diff <= 1e-10 * scale);
            }
        }

        #[test]
        fn test_trigonometric_identities(x in finite_f64()) {
            type B = NativeBackend;

            let x_s = B::from_f64(x);
            let sin_x = B::sin(&x_s);
            let cos_x = B::cos(&x_s);

            // sin²(x) + cos²(x) = 1
            let sin_squared = B::mul(&sin_x, &sin_x);
            let cos_squared = B::mul(&cos_x, &cos_x);
            let sum = B::to_f64(&B::add(&sin_squared, &cos_squared));

            if sum.is_finite() {
                assert!((sum - 1.0).abs() < 1e-10);
            }
        }
    }
}
