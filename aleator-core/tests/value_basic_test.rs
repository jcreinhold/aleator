use aleator_core::backend::{ComputationBackend, NativeBackend};
use aleator_core::value::{Shape, Value};

type TestValue = Value<NativeBackend>;

#[test]
fn test_scalar_creation() {
    let scalar = TestValue::from_f64(42.0);
    assert!(scalar.is_scalar());
    assert_eq!(scalar.to_f64(), Some(42.0));
}

#[test]
fn test_scalar_arithmetic() {
    let a = TestValue::from_f64(2.0);
    let b = TestValue::from_f64(3.0);

    let sum = &a + &b;
    assert_eq!(sum.to_f64(), Some(5.0));

    let diff = &a - &b;
    assert_eq!(diff.to_f64(), Some(-1.0));

    let product = &a * &b;
    assert_eq!(product.to_f64(), Some(6.0));

    let quotient = &a / &b;
    assert_eq!(quotient.to_f64(), Some(2.0 / 3.0));
}

#[test]
fn test_tensor_creation() {
    let data = NativeBackend::scalars_to_tensor(&[1.0, 2.0, 3.0, 4.0]);
    let tensor = TestValue::tensor(data, Shape::new(vec![2, 2]));
    assert!(tensor.is_tensor());
    assert_eq!(tensor.shape(), Shape::new(vec![2, 2]));
}

#[test]
fn test_scalar_functions() {
    let x = TestValue::from_f64(2.0);

    let exp_x = x.exp();
    assert!((exp_x.to_f64().unwrap() - 2.0f64.exp()).abs() < 1e-10);

    let log_x = x.log();
    assert!((log_x.to_f64().unwrap() - 2.0f64.ln()).abs() < 1e-10);

    let sqrt_x = x.sqrt();
    assert!((sqrt_x.to_f64().unwrap() - 2.0f64.sqrt()).abs() < 1e-10);
}
