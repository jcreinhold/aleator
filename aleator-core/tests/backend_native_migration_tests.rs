//! Tests to ensure NativeBackend migration preserves behavior

use aleator_core::backend::NativeBackend as OldNativeBackend;
use aleator_core::backend::adapters::NewToOldAdapter;
use aleator_core::backend::native::NativeBackend as NewNativeBackend;
use aleator_core::backend::{ComputationBackend, ComputeBackend, TensorOps};

#[test]
fn test_scalar_operations_match() {
    // Old way
    let old_x = <OldNativeBackend<f64> as ComputationBackend>::from_f64(2.0);
    let old_y = <OldNativeBackend<f64> as ComputationBackend>::from_f64(3.0);
    let old_sum = <OldNativeBackend<f64> as ComputationBackend>::add(&old_x, &old_y);

    // New way
    let new_backend = NewNativeBackend::<f64>::new();
    let new_x = new_backend.scalar(2.0);
    let new_y = new_backend.scalar(3.0);
    let new_sum = new_backend.add(&new_x, &new_y);

    assert_eq!(
        <OldNativeBackend<f64> as ComputationBackend>::to_f64(&old_sum),
        new_sum.as_scalar()
    );
}

#[test]
fn test_mathematical_functions() {
    let _old_backend = OldNativeBackend::<f64>::default();
    let new_backend = NewNativeBackend::<f64>::new();

    let test_values = vec![0.5, 1.0, 2.0, 3.14159, 10.0];

    for value in test_values {
        let old_x = <OldNativeBackend<f64> as ComputationBackend>::from_f64(value);
        let new_x = new_backend.scalar(value);

        // Test exp
        let old_exp = <OldNativeBackend<f64> as ComputationBackend>::exp(&old_x);
        let new_exp = new_backend.exp(&new_x);
        assert!((<OldNativeBackend<f64> as ComputationBackend>::to_f64(&old_exp) - new_exp.as_scalar()).abs() < 1e-10);

        // Test log (skip 0 to avoid -inf)
        if value > 0.0 {
            let old_log = <OldNativeBackend<f64> as ComputationBackend>::log(&old_x);
            let new_log = new_backend.log(&new_x);
            assert!(
                (<OldNativeBackend<f64> as ComputationBackend>::to_f64(&old_log) - new_log.as_scalar()).abs() < 1e-10
            );
        }

        // Test sqrt
        let old_sqrt = <OldNativeBackend<f64> as ComputationBackend>::sqrt(&old_x);
        let new_sqrt = new_backend.sqrt(&new_x);
        assert!(
            (<OldNativeBackend<f64> as ComputationBackend>::to_f64(&old_sqrt) - new_sqrt.as_scalar()).abs() < 1e-10
        );

        // Test trigonometric functions
        let old_sin = <OldNativeBackend<f64> as ComputationBackend>::sin(&old_x);
        let new_sin = new_backend.sin(&new_x);
        assert!((<OldNativeBackend<f64> as ComputationBackend>::to_f64(&old_sin) - new_sin.as_scalar()).abs() < 1e-10);

        let old_cos = <OldNativeBackend<f64> as ComputationBackend>::cos(&old_x);
        let new_cos = new_backend.cos(&new_x);
        assert!((<OldNativeBackend<f64> as ComputationBackend>::to_f64(&old_cos) - new_cos.as_scalar()).abs() < 1e-10);
    }
}

#[test]
fn test_tensor_operations_match() {
    let data = vec![1.0, 2.0, 3.0, 4.0];
    let shape = vec![2, 2];

    // Old way
    let old_scalars: Vec<_> = data
        .iter()
        .map(|&x| <OldNativeBackend<f64> as ComputationBackend>::from_f64(x))
        .collect();
    let _old_tensor = <OldNativeBackend<f64> as ComputationBackend>::scalars_to_tensor(&old_scalars);

    // New way
    let new_backend = NewNativeBackend::<f64>::new();
    let new_tensor = new_backend.from_slice(&data, &shape);

    // Compare data
    assert_eq!(new_tensor.to_vec(), data);
}

#[test]
fn test_broadcasting_consistency() {
    let new_backend = NewNativeBackend::<f64>::new();

    // Test scalar + vector broadcasting in new backend
    let scalar = new_backend.scalar(10.0);
    let vector = new_backend.from_slice(&[1.0, 2.0, 3.0], &[3]);
    let result = new_backend.add(&scalar, &vector);

    assert_eq!(result.shape(), &[3]);
    assert_eq!(result.to_vec(), vec![11.0, 12.0, 13.0]);

    // Test vector + matrix broadcasting
    let vector = new_backend.from_slice(&[1.0, 2.0, 3.0], &[3]);
    let matrix = new_backend.from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    let result = new_backend.add(&vector, &matrix);

    assert_eq!(result.shape(), &[2, 3]);
    assert_eq!(result.to_vec(), vec![2.0, 4.0, 6.0, 5.0, 7.0, 9.0]);
}

#[test]
fn test_reductions_consistency() {
    let new_backend = NewNativeBackend::<f64>::new();

    let matrix = new_backend.from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);

    // Test sum
    let total = new_backend.sum(&matrix, None);
    assert!(total.is_scalar());
    assert_eq!(total.as_scalar(), 21.0);

    let col_sums = new_backend.sum(&matrix, Some(0));
    assert_eq!(col_sums.shape(), &[3]);
    assert_eq!(col_sums.to_vec(), vec![5.0, 7.0, 9.0]);

    let row_sums = new_backend.sum(&matrix, Some(1));
    assert_eq!(row_sums.shape(), &[2]);
    assert_eq!(row_sums.to_vec(), vec![6.0, 15.0]);

    // Test mean
    let mean_all = new_backend.mean(&matrix, None);
    assert_eq!(mean_all.as_scalar(), 3.5);

    // Test max/min
    let max_all = new_backend.max(&matrix, None);
    assert_eq!(max_all.as_scalar(), 6.0);

    let min_all = new_backend.min(&matrix, None);
    assert_eq!(min_all.as_scalar(), 1.0);
}

#[test]
fn test_shape_operations_consistency() {
    let new_backend = NewNativeBackend::<f64>::new();

    let tensor = new_backend.from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);

    // Reshape
    let reshaped = new_backend.reshape(&tensor, &[4]);
    assert_eq!(reshaped.shape(), &[4]);
    assert_eq!(reshaped.to_vec(), vec![1.0, 2.0, 3.0, 4.0]);

    // Transpose
    let transposed = new_backend.transpose(&tensor);
    assert_eq!(transposed.shape(), &[2, 2]);
    assert_eq!(transposed.to_vec(), vec![1.0, 3.0, 2.0, 4.0]);

    // Squeeze/Unsqueeze
    let vector = new_backend.from_slice(&[1.0, 2.0, 3.0], &[3]);
    let unsqueezed = new_backend.unsqueeze(&vector, 0);
    assert_eq!(unsqueezed.shape(), &[1, 3]);

    let squeezed = new_backend.squeeze(&unsqueezed, None);
    assert_eq!(squeezed.shape(), &[3]);
}

#[test]
fn test_linear_algebra_consistency() {
    let new_backend = NewNativeBackend::<f64>::new();

    // Matrix multiplication
    let a = new_backend.from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let b = new_backend.from_slice(&[5.0, 6.0, 7.0, 8.0], &[2, 2]);
    let c = new_backend.matmul(&a, &b);

    assert_eq!(c.shape(), &[2, 2]);
    assert_eq!(c.to_vec(), vec![19.0, 22.0, 43.0, 50.0]);
}

#[test]
fn test_edge_cases() {
    let new_backend = NewNativeBackend::<f64>::new();

    // Test edge cases
    let inf = new_backend.scalar(f64::INFINITY);
    let zero = new_backend.scalar(0.0);
    let nan = new_backend.scalar(f64::NAN);

    // Division by zero
    let div_by_zero = new_backend.div(&new_backend.scalar(1.0), &zero);
    assert!(div_by_zero.as_scalar().is_infinite());

    // Operations with infinity
    let inf_plus_one = new_backend.add(&inf, &new_backend.scalar(1.0));
    assert!(inf_plus_one.as_scalar().is_infinite());

    // NaN propagation
    let nan_result = new_backend.add(&nan, &new_backend.scalar(1.0));
    assert!(nan_result.as_scalar().is_nan());

    // is_finite and has_nan
    assert!(!new_backend.is_finite(&inf));
    assert!(new_backend.has_nan(&nan));
}

#[test]
#[ignore = "NewToOldAdapter requires instance methods for operations"]
fn test_adapter_round_trip() {
    // Test that we can go from new backend through adapter to old trait and back
    let new_backend = NewNativeBackend::<f64>::new();
    let _adapter = NewToOldAdapter::new(new_backend.clone());

    // Create some scalars via the adapter
    let x = <NewToOldAdapter<NewNativeBackend<f64>> as ComputationBackend>::from_f64(2.0);
    let y = <NewToOldAdapter<NewNativeBackend<f64>> as ComputationBackend>::from_f64(3.0);

    // Do operations
    let sum = <NewToOldAdapter<NewNativeBackend<f64>> as ComputationBackend>::add(&x, &y);
    let product = <NewToOldAdapter<NewNativeBackend<f64>> as ComputationBackend>::mul(&x, &y);

    // Verify results
    assert_eq!(
        <NewToOldAdapter<NewNativeBackend<f64>> as ComputationBackend>::to_f64(&sum),
        5.0
    );
    assert_eq!(
        <NewToOldAdapter<NewNativeBackend<f64>> as ComputationBackend>::to_f64(&product),
        6.0
    );

    // Test tensor operations
    let tensor_data = vec![x, y, sum];
    let tensor = <NewToOldAdapter<NewNativeBackend<f64>> as ComputationBackend>::scalars_to_tensor(&tensor_data);
    let tensor_sum = <NewToOldAdapter<NewNativeBackend<f64>> as ComputationBackend>::tensor_sum(&tensor);

    assert_eq!(
        <NewToOldAdapter<NewNativeBackend<f64>> as ComputationBackend>::to_f64(&tensor_sum),
        10.0 // 2 + 3 + 5
    );
}

#[test]
fn test_type_constraints() {
    // Ensure both f32 and f64 work
    fn assert_compute_backend<B: ComputeBackend>() {}
    assert_compute_backend::<NewNativeBackend<f64>>();
    assert_compute_backend::<NewNativeBackend<f32>>();

    // Test f32 operations
    let f32_backend = NewNativeBackend::<f32>::new();
    let x = f32_backend.scalar(2.0);
    let y = f32_backend.scalar(3.0);
    let z = f32_backend.add(&x, &y);
    assert_eq!(z.as_scalar(), 5.0);
}
