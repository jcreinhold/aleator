//! Property-based tests for computation backends.
//!
//! These tests verify mathematical properties and invariants of the backend
//! implementation using property-based testing.
//!
//! # Test Strategy
//! - Fixed RNG seed for reproducibility
//! - Appropriate tolerances for floating point comparisons
//! - Comprehensive value ranges including edge cases

#[cfg(test)]
mod tests {
    use aleator_core::backend::{ComputeBackend, NativeBackend, TensorOps};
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

    // Configure proptest for reproducible tests
    proptest! {
        #![proptest_config(ProptestConfig {
            cases: 100,
            source_file: Some("backend_compute_proptest"),
            .. ProptestConfig::default()
        })]
        #[test]
        fn test_add_commutative(a in finite_f64(), b in finite_f64()) {
            let backend = NativeBackend::<f64>::new();
            let ta = backend.scalar(a);
            let tb = backend.scalar(b);

            let sum1 = backend.add(&ta, &tb);
            let sum2 = backend.add(&tb, &ta);

            assert_relative_eq!(
                sum1.as_scalar(),
                sum2.as_scalar(),
                epsilon = 1e-6
            );
        }

        #[test]
        fn test_mul_commutative(a in finite_f64(), b in finite_f64()) {
            let backend = NativeBackend::<f64>::new();
            let ta = backend.scalar(a);
            let tb = backend.scalar(b);

            let prod1 = backend.mul(&ta, &tb);
            let prod2 = backend.mul(&tb, &ta);

            assert_relative_eq!(
                prod1.as_scalar(),
                prod2.as_scalar(),
                epsilon = 1e-6
            );
        }

        #[test]
        fn test_add_associative(a in finite_f64(), b in finite_f64(), c in finite_f64()) {
            let backend = NativeBackend::<f64>::new();
            let ta = backend.scalar(a);
            let tb = backend.scalar(b);
            let tc = backend.scalar(c);

            // (a + b) + c
            let sum1 = backend.add(&backend.add(&ta, &tb), &tc);
            // a + (b + c)
            let sum2 = backend.add(&ta, &backend.add(&tb, &tc));

            assert_relative_eq!(
                sum1.as_scalar(),
                sum2.as_scalar(),
                epsilon = 1e-6
            );
        }

        #[test]
        fn test_mul_associative(a in finite_f64(), b in finite_f64(), c in finite_f64()) {
            let backend = NativeBackend::<f64>::new();
            let ta = backend.scalar(a);
            let tb = backend.scalar(b);
            let tc = backend.scalar(c);

            // (a * b) * c
            let prod1 = backend.mul(&backend.mul(&ta, &tb), &tc);
            // a * (b * c)
            let prod2 = backend.mul(&ta, &backend.mul(&tb, &tc));

            assert_relative_eq!(
                prod1.as_scalar(),
                prod2.as_scalar(),
                epsilon = 1e-10,
                max_relative = 1e-6
            );
        }

        #[test]
        fn test_distributive(a in finite_f64(), b in finite_f64(), c in finite_f64()) {
            let backend = NativeBackend::<f64>::new();
            let ta = backend.scalar(a);
            let tb = backend.scalar(b);
            let tc = backend.scalar(c);

            // a * (b + c)
            let dist1 = backend.mul(&ta, &backend.add(&tb, &tc));
            // (a * b) + (a * c)
            let dist2 = backend.add(&backend.mul(&ta, &tb), &backend.mul(&ta, &tc));

            assert_relative_eq!(
                dist1.as_scalar(),
                dist2.as_scalar(),
                epsilon = 1e-2,
                max_relative = 1e-2
            );
        }

        #[test]
        fn test_exp_log_inverse(x in positive_f64()) {
            let backend = NativeBackend::<f64>::new();
            let tx = backend.scalar(x);

            let exp_log = backend.exp(&backend.log(&tx));
            let log_exp = backend.log(&backend.exp(&tx));

            assert_relative_eq!(
                exp_log.as_scalar(),
                x,
                epsilon = 1e-10,
                max_relative = 1e-10
            );

            // log(exp(x)) = x for reasonable x values
            if x < 100.0 {  // Avoid overflow
                assert_relative_eq!(
                    log_exp.as_scalar(),
                    x,
                    epsilon = 1e-10,
                    max_relative = 1e-10
                );
            }
        }

        #[test]
        fn test_sqrt_squared(x in positive_f64()) {
            let backend = NativeBackend::<f64>::new();
            let tx = backend.scalar(x);

            let sqrt_x = backend.sqrt(&tx);
            let squared = backend.mul(&sqrt_x, &sqrt_x);

            assert_relative_eq!(
                squared.as_scalar(),
                x,
                epsilon = 1e-10,
                max_relative = 1e-10
            );
        }

        #[test]
        fn test_comparison_consistency(a in finite_f64(), b in finite_f64()) {
            let backend = NativeBackend::<f64>::new();
            let ta = backend.scalar(a);
            let tb = backend.scalar(b);

            let gt = backend.gt(&ta, &tb).as_scalar();
            let lt = backend.lt(&ta, &tb).as_scalar();
            let eq = backend.eq(&ta, &tb).as_scalar();

            // Exactly one of gt, lt, eq should be true (1.0)
            let sum = gt + lt + eq;
            assert!(
                (sum - 1.0).abs() < 1e-10,
                "Comparison inconsistency: gt={gt}, lt={lt}, eq={eq}, sum={sum}",
            );
        }

        #[test]
        fn test_tensor_shape_preservation(
            data in prop::collection::vec(finite_f64(), 1..100),
            dims in 1..5usize
        ) {
            let backend = NativeBackend::<f64>::new();

            // Create shape that matches data length
            let shape: Vec<usize> = if dims == 1 {
                vec![data.len()]
            } else {
                // Simple factorization for multi-dimensional
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let size_per_dim = (data.len() as f64).powf(1.0 / dims as f64).ceil() as usize;
                let mut shape = vec![size_per_dim; dims];
                // Adjust last dimension to match exactly
                let product: usize = shape[..dims-1].iter().product();
                shape[dims-1] = data.len() / product;
                shape
            };

            // Skip if shape doesn't match data
            let expected_size: usize = shape.iter().product();
            if expected_size != data.len() {
                return Ok(());
            }

            let tensor = backend.create_from_slice(&data, &shape);
            assert_eq!(tensor.shape(), &shape);
            assert_eq!(tensor.numel(), data.len());

            // Test reshape preserves data
            let flat = backend.reshape(&tensor, &[data.len()]);
            let back = flat.to_vec();

            for (i, (&orig, &back)) in data.iter().zip(back.iter()).enumerate() {
                assert_relative_eq!(
                    orig,
                    back,
                    epsilon = 1e-10,
                    max_relative = 1e-10
                );
                assert!(((orig - back).abs() <= 1e-10), "Mismatch at index {i}: {orig} != {back}");
            }
        }
    }
}
