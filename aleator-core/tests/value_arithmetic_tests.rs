//! Comprehensive tests for Value arithmetic operations

#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::suboptimal_flops)]

use aleator_core::backend::{ComputationBackend, SimpleBackend};
use aleator_core::value::{Shape, Value};
use approx::assert_relative_eq;
use proptest::prelude::*;

type TestValue = Value<SimpleBackend>;

#[test]
fn test_scalar_scalar_addition() {
    let a = TestValue::from_f64(2.0);
    let b = TestValue::from_f64(3.0);
    let result = &a + &b;
    assert_eq!(result.to_f64(), Some(5.0));
    assert!(result.is_scalar());
}

#[test]
fn test_scalar_scalar_subtraction() {
    let a = TestValue::from_f64(5.0);
    let b = TestValue::from_f64(3.0);
    let result = &a - &b;
    assert_eq!(result.to_f64(), Some(2.0));
}

#[test]
fn test_scalar_scalar_multiplication() {
    let a = TestValue::from_f64(2.0);
    let b = TestValue::from_f64(3.0);
    let result = &a * &b;
    assert_eq!(result.to_f64(), Some(6.0));
}

#[test]
fn test_scalar_scalar_division() {
    let a = TestValue::from_f64(6.0);
    let b = TestValue::from_f64(2.0);
    let result = &a / &b;
    assert_eq!(result.to_f64(), Some(3.0));
}

#[test]
fn test_tensor_tensor_elementwise() {
    let data_a = SimpleBackend::scalars_to_tensor(&[1.0, 2.0, 3.0, 4.0]);
    let a = TestValue::tensor(data_a, Shape::new(vec![2, 2]));

    let data_b = SimpleBackend::scalars_to_tensor(&[5.0, 6.0, 7.0, 8.0]);
    let b = TestValue::tensor(data_b, Shape::new(vec![2, 2]));

    let sum = &a + &b;
    assert_eq!(sum.shape(), Shape::new(vec![2, 2]));

    // Check values
    if let Value::Tensor { data, .. } = sum {
        let values = SimpleBackend::tensor_to_scalars(&data);
        assert_eq!(values, vec![6.0, 8.0, 10.0, 12.0]);
    } else {
        panic!("Expected tensor result");
    }
}

#[test]
fn test_scalar_tensor_broadcast() {
    let scalar = TestValue::from_f64(2.0);
    let data = SimpleBackend::scalars_to_tensor(&[1.0, 2.0, 3.0]);
    let tensor = TestValue::tensor(data, Shape::new(vec![3]));

    let result = &scalar * &tensor;
    assert_eq!(result.shape(), Shape::new(vec![3]));

    if let Value::Tensor { data, .. } = result {
        let values = SimpleBackend::tensor_to_scalars(&data);
        assert_eq!(values, vec![2.0, 4.0, 6.0]);
    } else {
        panic!("Expected tensor result");
    }
}

#[test]
fn test_tensor_scalar_broadcast() {
    let data = SimpleBackend::scalars_to_tensor(&[1.0, 2.0, 3.0, 4.0]);
    let tensor = TestValue::tensor(data, Shape::new(vec![2, 2]));
    let scalar = TestValue::from_f64(10.0);

    let result = &tensor + &scalar;
    assert_eq!(result.shape(), Shape::new(vec![2, 2]));

    if let Value::Tensor { data, .. } = result {
        let values = SimpleBackend::tensor_to_scalars(&data);
        assert_eq!(values, vec![11.0, 12.0, 13.0, 14.0]);
    } else {
        panic!("Expected tensor result");
    }
}

#[test]
#[ignore = "Broadcasting between different tensor shapes not yet implemented"]
fn test_broadcast_different_ranks() {
    // Shape [3] with shape [2, 3]
    let data1 = SimpleBackend::scalars_to_tensor(&[1.0, 2.0, 3.0]);
    let tensor1 = TestValue::tensor(data1, Shape::new(vec![3]));

    let data2 = SimpleBackend::scalars_to_tensor(&[4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
    let tensor2 = TestValue::tensor(data2, Shape::new(vec![2, 3]));

    let result = &tensor1 + &tensor2;
    assert_eq!(result.shape(), Shape::new(vec![2, 3]));

    if let Value::Tensor { data, .. } = result {
        let values = SimpleBackend::tensor_to_scalars(&data);
        // [1, 2, 3] + [[4, 5, 6], [7, 8, 9]] = [[5, 7, 9], [8, 10, 12]]
        assert_eq!(values, vec![5.0, 7.0, 9.0, 8.0, 10.0, 12.0]);
    } else {
        panic!("Expected tensor result");
    }
}

#[test]
#[ignore = "Broadcasting between different tensor shapes not yet implemented"]
fn test_broadcast_with_ones() {
    // Shape [2, 1] with shape [2, 3]
    let data1 = SimpleBackend::scalars_to_tensor(&[1.0, 2.0]);
    let tensor1 = TestValue::tensor(data1, Shape::new(vec![2, 1]));

    let data2 = SimpleBackend::scalars_to_tensor(&[3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    let tensor2 = TestValue::tensor(data2, Shape::new(vec![2, 3]));

    let result = &tensor1 * &tensor2;
    assert_eq!(result.shape(), Shape::new(vec![2, 3]));

    if let Value::Tensor { data, .. } = result {
        let values = SimpleBackend::tensor_to_scalars(&data);
        // [[1], [2]] * [[3, 4, 5], [6, 7, 8]] = [[3, 4, 5], [12, 14, 16]]
        assert_eq!(values, vec![3.0, 4.0, 5.0, 12.0, 14.0, 16.0]);
    } else {
        panic!("Expected tensor result");
    }
}

#[test]
#[should_panic(expected = "Cannot broadcast")]
fn test_incompatible_broadcast() {
    let data1 = SimpleBackend::scalars_to_tensor(&[1.0, 2.0, 3.0, 4.0]);
    let tensor1 = TestValue::tensor(data1, Shape::new(vec![2, 2]));

    let data2 = SimpleBackend::scalars_to_tensor(&[5.0, 6.0, 7.0, 8.0, 9.0, 10.0]);
    let tensor2 = TestValue::tensor(data2, Shape::new(vec![3, 2]));

    let _ = &tensor1 + &tensor2; // Should panic
}

#[test]
fn test_mathematical_functions() {
    // Scalar functions
    let x = TestValue::from_f64(2.0);
    let exp_x = x.exp();
    assert_relative_eq!(exp_x.to_f64().unwrap(), 2.0f64.exp(), epsilon = 1e-10);

    let log_x = x.log();
    assert_relative_eq!(log_x.to_f64().unwrap(), 2.0f64.ln(), epsilon = 1e-10);

    let sqrt_x = x.sqrt();
    assert_relative_eq!(sqrt_x.to_f64().unwrap(), 2.0f64.sqrt(), epsilon = 1e-10);

    let sin_x = x.sin();
    assert_relative_eq!(sin_x.to_f64().unwrap(), 2.0f64.sin(), epsilon = 1e-10);

    let cos_x = x.cos();
    assert_relative_eq!(cos_x.to_f64().unwrap(), 2.0f64.cos(), epsilon = 1e-10);
}

#[test]
fn test_tensor_mathematical_functions() {
    let data = SimpleBackend::scalars_to_tensor(&[0.0, 1.0, 2.0, 3.0]);
    let tensor = TestValue::tensor(data, Shape::new(vec![2, 2]));

    let exp_tensor = tensor.exp();
    if let Value::Tensor { data, .. } = exp_tensor {
        let values = SimpleBackend::tensor_to_scalars(&data);
        assert_relative_eq!(values[0], 1.0, epsilon = 1e-10);
        assert_relative_eq!(values[1], 1.0f64.exp(), epsilon = 1e-10);
        assert_relative_eq!(values[2], 2.0f64.exp(), epsilon = 1e-10);
        assert_relative_eq!(values[3], 3.0f64.exp(), epsilon = 1e-10);
    } else {
        panic!("Expected tensor result");
    }
}

#[test]
fn test_power_operation() {
    let base = TestValue::from_f64(2.0);
    let exponent = TestValue::from_f64(3.0);
    let result = base.pow(&exponent);
    assert_eq!(result.to_f64(), Some(8.0));
}

#[test]
fn test_negation() {
    let x = TestValue::from_f64(5.0);
    let neg_x = -&x;
    assert_eq!(neg_x.to_f64(), Some(-5.0));

    let data = SimpleBackend::scalars_to_tensor(&[1.0, -2.0, 3.0]);
    let tensor = TestValue::tensor(data, Shape::new(vec![3]));
    let neg_tensor = -&tensor;

    if let Value::Tensor { data, .. } = neg_tensor {
        let values = SimpleBackend::tensor_to_scalars(&data);
        assert_eq!(values, vec![-1.0, 2.0, -3.0]);
    } else {
        panic!("Expected tensor result");
    }
}

#[test]
fn test_absolute_value() {
    let x = TestValue::from_f64(-5.0);
    let abs_x = x.abs();
    assert_eq!(abs_x.to_f64(), Some(5.0));
}

#[test]
fn test_comparison_operations() {
    let a = TestValue::from_f64(2.0);
    let b = TestValue::from_f64(3.0);

    let max_val = a.max(&b);
    assert_eq!(max_val.to_f64(), Some(3.0));

    let min_val = a.min(&b);
    assert_eq!(min_val.to_f64(), Some(2.0));
}

#[test]
fn test_nan_propagation() {
    let nan = TestValue::from_f64(f64::NAN);
    let x = TestValue::from_f64(2.0);

    let sum = &nan + &x;
    assert!(sum.to_f64().unwrap().is_nan());

    let product = &nan * &x;
    assert!(product.to_f64().unwrap().is_nan());
}

#[test]
fn test_infinity_handling() {
    let inf = TestValue::from_f64(f64::INFINITY);
    let x = TestValue::from_f64(2.0);

    let sum = &inf + &x;
    assert_eq!(sum.to_f64(), Some(f64::INFINITY));

    let product = &inf * &x;
    assert_eq!(product.to_f64(), Some(f64::INFINITY));

    let neg_inf = TestValue::from_f64(f64::NEG_INFINITY);
    let neg_product = &neg_inf * &x;
    assert_eq!(neg_product.to_f64(), Some(f64::NEG_INFINITY));
}

#[test]
fn test_chained_operations() {
    let a = TestValue::from_f64(2.0);
    let b = TestValue::from_f64(3.0);
    let c = TestValue::from_f64(4.0);

    // (a + b) * c
    let result = (&a + &b) * c.clone();
    assert_eq!(result.to_f64(), Some(20.0));

    // a * b + c
    let result2 = &a * &b + c;
    assert_eq!(result2.to_f64(), Some(10.0));
}

#[test]
fn test_move_semantics() {
    let a = TestValue::from_f64(2.0);
    let b = TestValue::from_f64(3.0);

    // Test that we can use values after operations with references
    let sum = &a + &b;
    let product = &a * &b;

    assert_eq!(sum.to_f64(), Some(5.0));
    assert_eq!(product.to_f64(), Some(6.0));

    // Values a and b are still usable
    let diff = &a - &b;
    assert_eq!(diff.to_f64(), Some(-1.0));
}

// Property-based tests
proptest! {
    #[test]
    fn prop_scalar_addition_commutative(a: f64, b: f64) {
        prop_assume!(a.is_finite() && b.is_finite());
        let va = TestValue::from_f64(a);
        let vb = TestValue::from_f64(b);

        let sum1 = &va + &vb;
        let sum2 = &vb + &va;

        assert_relative_eq!(
            sum1.to_f64().unwrap(),
            sum2.to_f64().unwrap(),
            epsilon = 1e-6,
            max_relative = 1e-6
        );
    }

    #[test]
    fn prop_scalar_addition_associative(a: f64, b: f64, c: f64) {
        prop_assume!(a.is_finite() && b.is_finite() && c.is_finite());
        prop_assume!((a + b).is_finite() && (b + c).is_finite());
        prop_assume!((a + b + c).is_finite());

        let va = TestValue::from_f64(a);
        let vb = TestValue::from_f64(b);
        let vc = TestValue::from_f64(c);

        let sum1 = &(&va + &vb) + &vc;
        let sum2 = &va + &(&vb + &vc);

        assert_relative_eq!(
            sum1.to_f64().unwrap(),
            sum2.to_f64().unwrap(),
            epsilon = 1e-6,
            max_relative = 1e-6
        );
    }

    #[test]
    fn prop_scalar_multiplication_commutative(a: f64, b: f64) {
        prop_assume!(a.is_finite() && b.is_finite());
        prop_assume!((a * b).is_finite());

        let va = TestValue::from_f64(a);
        let vb = TestValue::from_f64(b);

        let prod1 = &va * &vb;
        let prod2 = &vb * &va;

        assert_relative_eq!(
            prod1.to_f64().unwrap(),
            prod2.to_f64().unwrap(),
            epsilon = 1e-6,
            max_relative = 1e-6
        );
    }

    #[test]
    fn prop_scalar_multiplication_distributive(a: f64, b: f64, c: f64) {
        prop_assume!(a.is_finite() && b.is_finite() && c.is_finite());
        prop_assume!((a * b).is_finite() && (a * c).is_finite());
        prop_assume!((b + c).is_finite() && (a * (b + c)).is_finite());
        prop_assume!((a * b + a * c).is_finite());

        let va = TestValue::from_f64(a);
        let vb = TestValue::from_f64(b);
        let vc = TestValue::from_f64(c);

        let left = &va * &(&vb + &vc);
        let right = &(&va * &vb) + &(&va * &vc);

        assert_relative_eq!(
            left.to_f64().unwrap(),
            right.to_f64().unwrap(),
            epsilon = 1e-6,
            max_relative = 1e-6
        );
    }

    #[test]
    fn prop_scalar_identity_elements(x: f64) {
        prop_assume!(x.is_finite());

        let vx = TestValue::from_f64(x);
        let zero = TestValue::from_f64(0.0);
        let one = TestValue::from_f64(1.0);

        // Additive identity
        let sum = &vx + &zero;
        assert_relative_eq!(sum.to_f64().unwrap(), x, epsilon = 1e-6, max_relative = 1e-6);

        // Multiplicative identity
        let product = &vx * &one;
        assert_relative_eq!(product.to_f64().unwrap(), x,
            epsilon = 1e-6,
            max_relative = 1e-6);
    }

    #[test]
    fn prop_scalar_inverse_elements(x: f64) {
        prop_assume!(x.is_finite() && x.abs() > 1e-100 && x.abs() < 1e100);

        let vx = TestValue::from_f64(x);
        let neg_x = -&vx;
        let inv_x = TestValue::from_f64(1.0) / vx.clone();

        // Additive inverse
        let sum = vx.clone() + neg_x;
        assert_relative_eq!(sum.to_f64().unwrap(), 0.0, epsilon = x.abs() * 1e-6, max_relative = 1e-6);

        // Multiplicative inverse
        let product = vx * inv_x;
        assert_relative_eq!(product.to_f64().unwrap(), 1.0, epsilon = 1e-3, max_relative = 1e-6);
    }
}

// Mathematical function property tests
proptest! {
    #[test]
    fn prop_exp_log_inverse(x: f64) {
        prop_assume!(x > 0.0 && x.is_finite());
        prop_assume!(x.ln().is_finite() && x.ln().exp().is_finite());

        let vx = TestValue::from_f64(x);
        let log_x = vx.log();
        let exp_log_x = log_x.exp();

        assert_relative_eq!(
            exp_log_x.to_f64().unwrap(),
            x,
            epsilon = x * 1e-6,
            max_relative = 1e-3
        );
    }

    #[test]
    fn prop_sqrt_squared(x: f64) {
        prop_assume!(x >= 0.0 && x.is_finite());
        prop_assume!(x.sqrt().is_finite());

        let vx = TestValue::from_f64(x);
        let sqrt_x = vx.sqrt();
        let squared = &sqrt_x * &sqrt_x;

        assert_relative_eq!(
            squared.to_f64().unwrap(),
            x,
            epsilon = x * 1e-6,
            max_relative = 1e-3
        );
    }

    #[test]
    fn prop_sin_cos_pythagorean(x: f64) {
        prop_assume!(x.is_finite());

        let vx = TestValue::from_f64(x);
        let sin_x = vx.sin();
        let cos_x = vx.cos();

        let sin_squared = &sin_x * &sin_x;
        let cos_squared = &cos_x * &cos_x;
        let sum = &sin_squared + &cos_squared;

        assert_relative_eq!(
            sum.to_f64().unwrap(),
            1.0,
            epsilon = 1e-3,
            max_relative = 1e-3
        );
    }
}
