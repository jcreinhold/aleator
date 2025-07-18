//! Tests for `BurnBackend` `TensorBackend` implementation

#![cfg(feature = "burn-backend")]

use aleator_core::backend::burn::BurnBackend;
use aleator_core::backend::{ComputationBackend, TensorBackend};
use approx::assert_relative_eq;
use burn_ndarray::NdArray;

type TestBackend = BurnBackend<NdArray>;

#[test]
fn test_burn_tensor_creation() {
    // Test zeros
    let zeros = TestBackend::zeros(&[2, 3]);
    assert_eq!(TestBackend::tensor_shape(&zeros), vec![2, 3]);
    let data = TestBackend::tensor_to_scalars(&zeros);
    assert!(data.iter().all(|s| TestBackend::to_f64(s) == 0.0));

    // Test ones
    let ones = TestBackend::ones(&[2, 3]);
    let data = TestBackend::tensor_to_scalars(&ones);
    assert!(data.iter().all(|s| (TestBackend::to_f64(s) - 1.0).abs() < f64::EPSILON));

    // Test from slice
    let scalars: Vec<_> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        .into_iter()
        .map(TestBackend::from_f64)
        .collect();
    let tensor = TestBackend::tensor_from_slice(&scalars, &[2, 3]);
    assert_eq!(TestBackend::tensor_shape(&tensor), vec![2, 3]);
}

#[test]
fn test_burn_tensor_reshape() {
    let scalars: Vec<_> = (0..6).map(|i| TestBackend::from_f64(f64::from(i))).collect();
    let tensor = TestBackend::tensor_from_slice(&scalars, &[2, 3]);

    // Reshape to [3, 2]
    let reshaped = TestBackend::tensor_reshape(&tensor, &[3, 2]);
    assert_eq!(TestBackend::tensor_shape(&reshaped), vec![3, 2]);

    // Data should be preserved
    let reshaped_data = TestBackend::tensor_to_scalars(&reshaped);
    for (i, scalar) in reshaped_data.iter().enumerate() {
        assert_relative_eq!(TestBackend::to_f64(scalar), i as f64);
    }
}

#[test]
fn test_burn_tensor_broadcast() {
    // Test broadcasting [3] to [2, 3]
    let scalars: Vec<_> = vec![1.0, 2.0, 3.0].into_iter().map(TestBackend::from_f64).collect();
    let tensor = TestBackend::tensor_from_slice(&scalars, &[3]);
    let broadcast = TestBackend::tensor_broadcast(&tensor, &[2, 3]);

    assert_eq!(TestBackend::tensor_shape(&broadcast), vec![2, 3]);
    let data = TestBackend::tensor_to_scalars(&broadcast);
    let expected = [1.0, 2.0, 3.0, 1.0, 2.0, 3.0];
    for (scalar, expected) in data.iter().zip(expected.iter()) {
        assert_relative_eq!(TestBackend::to_f64(scalar), *expected);
    }
}

#[test]
fn test_burn_tensor_squeeze_unsqueeze() {
    // Test squeeze
    let tensor = TestBackend::ones(&[1, 3, 1, 4]);
    let squeezed = TestBackend::tensor_squeeze(&tensor);
    assert_eq!(TestBackend::tensor_shape(&squeezed), vec![3, 4]);

    // Test unsqueeze
    let tensor = TestBackend::ones(&[3, 4]);
    let unsqueezed = TestBackend::tensor_unsqueeze(&tensor, 0);
    assert_eq!(TestBackend::tensor_shape(&unsqueezed), vec![1, 3, 4]);
}

#[test]
fn test_burn_tensor_transpose() {
    let data: Vec<_> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        .into_iter()
        .map(TestBackend::from_f64)
        .collect();
    let tensor = TestBackend::tensor_from_slice(&data, &[2, 3]);

    let transposed = TestBackend::tensor_transpose(&tensor);
    assert_eq!(TestBackend::tensor_shape(&transposed), vec![3, 2]);

    // Check that transpose is correct
    // Original: [[1, 2, 3], [4, 5, 6]]
    // Transposed: [[1, 4], [2, 5], [3, 6]]
    let transposed_data = TestBackend::tensor_to_scalars(&transposed);
    let expected = [1.0, 4.0, 2.0, 5.0, 3.0, 6.0];
    for (scalar, expected) in transposed_data.iter().zip(expected.iter()) {
        assert_relative_eq!(TestBackend::to_f64(scalar), *expected);
    }
}

#[test]
fn test_burn_tensor_matmul() {
    // Matrix multiplication [2, 3] × [3, 2] = [2, 2]
    let a_data: Vec<_> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        .into_iter()
        .map(TestBackend::from_f64)
        .collect();
    let a = TestBackend::tensor_from_slice(&a_data, &[2, 3]);

    let b_data: Vec<_> = vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
        .into_iter()
        .map(TestBackend::from_f64)
        .collect();
    let b = TestBackend::tensor_from_slice(&b_data, &[3, 2]);

    let c = TestBackend::tensor_matmul(&a, &b);
    assert_eq!(TestBackend::tensor_shape(&c), vec![2, 2]);

    // Check result
    let c_data = TestBackend::tensor_to_scalars(&c);
    // [1*7 + 2*9 + 3*11, 1*8 + 2*10 + 3*12] = [58, 64]
    // [4*7 + 5*9 + 6*11, 4*8 + 5*10 + 6*12] = [139, 154]
    let expected = [58.0, 64.0, 139.0, 154.0];
    for (scalar, expected) in c_data.iter().zip(expected.iter()) {
        assert_relative_eq!(TestBackend::to_f64(scalar), *expected);
    }
}

#[test]
fn test_burn_tensor_reductions() {
    let data: Vec<_> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        .into_iter()
        .map(TestBackend::from_f64)
        .collect();
    let tensor = TestBackend::tensor_from_slice(&data, &[2, 3]);

    // Sum along axis 0
    let sum_axis0 = TestBackend::tensor_sum_axis(&tensor, 0);
    assert_eq!(TestBackend::tensor_shape(&sum_axis0), vec![3]);
    let sum_data = TestBackend::tensor_to_scalars(&sum_axis0);
    // [1+4, 2+5, 3+6] = [5, 7, 9]
    let expected = [5.0, 7.0, 9.0];
    for (scalar, expected) in sum_data.iter().zip(expected.iter()) {
        assert_relative_eq!(TestBackend::to_f64(scalar), *expected);
    }

    // Mean along axis 1
    let mean_axis1 = TestBackend::tensor_mean_axis(&tensor, 1);
    assert_eq!(TestBackend::tensor_shape(&mean_axis1), vec![2]);
    let mean_data = TestBackend::tensor_to_scalars(&mean_axis1);
    // [(1+2+3)/3, (4+5+6)/3] = [2, 5]
    let expected = [2.0, 5.0];
    for (scalar, expected) in mean_data.iter().zip(expected.iter()) {
        assert_relative_eq!(TestBackend::to_f64(scalar), *expected);
    }
}

#[test]
fn test_burn_tensor_indexing() {
    let data: Vec<_> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        .into_iter()
        .map(TestBackend::from_f64)
        .collect();
    let tensor = TestBackend::tensor_from_slice(&data, &[2, 3]);

    // Get single element
    let elem = TestBackend::tensor_get(&tensor, &[0, 1]);
    assert_relative_eq!(TestBackend::to_f64(&elem), 2.0);

    let elem = TestBackend::tensor_get(&tensor, &[1, 2]);
    assert_relative_eq!(TestBackend::to_f64(&elem), 6.0);

    // Get slice along axis
    let row0 = TestBackend::tensor_slice(&tensor, 0, 0);
    assert_eq!(TestBackend::tensor_shape(&row0), vec![3]);
    let row0_data = TestBackend::tensor_to_scalars(&row0);
    let expected = [1.0, 2.0, 3.0];
    for (scalar, expected) in row0_data.iter().zip(expected.iter()) {
        assert_relative_eq!(TestBackend::to_f64(scalar), *expected);
    }
}

#[test]
fn test_burn_tensor_concatenate() {
    let a_data: Vec<_> = vec![1.0, 2.0, 3.0, 4.0]
        .into_iter()
        .map(TestBackend::from_f64)
        .collect();
    let a = TestBackend::tensor_from_slice(&a_data, &[2, 2]);

    let b_data: Vec<_> = vec![5.0, 6.0, 7.0, 8.0]
        .into_iter()
        .map(TestBackend::from_f64)
        .collect();
    let b = TestBackend::tensor_from_slice(&b_data, &[2, 2]);

    // Concatenate along axis 0
    let concat0 = TestBackend::tensor_concat(&[&a, &b], 0);
    assert_eq!(TestBackend::tensor_shape(&concat0), vec![4, 2]);
    let data = TestBackend::tensor_to_scalars(&concat0);
    let expected = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    for (scalar, expected) in data.iter().zip(expected.iter()) {
        assert_relative_eq!(TestBackend::to_f64(scalar), *expected);
    }
}

#[test]
fn test_burn_tensor_comparison_ops() {
    let a_data: Vec<_> = vec![1.0, 2.0, 3.0].into_iter().map(TestBackend::from_f64).collect();
    let a = TestBackend::tensor_from_slice(&a_data, &[3]);

    let b_data: Vec<_> = vec![2.0, 2.0, 2.0].into_iter().map(TestBackend::from_f64).collect();
    let b = TestBackend::tensor_from_slice(&b_data, &[3]);

    // Element-wise comparisons
    let eq = TestBackend::tensor_eq(&a, &b);
    let eq_data = TestBackend::tensor_to_bool(&eq);
    assert_eq!(eq_data, vec![false, true, false]);

    let lt = TestBackend::tensor_lt(&a, &b);
    let lt_data = TestBackend::tensor_to_bool(&lt);
    assert_eq!(lt_data, vec![true, false, false]);

    let gt = TestBackend::tensor_gt(&a, &b);
    let gt_data = TestBackend::tensor_to_bool(&gt);
    assert_eq!(gt_data, vec![false, false, true]);
}

#[test]
fn test_burn_tensor_nan_inf_checks() {
    let data: Vec<_> = vec![1.0, f64::NAN, f64::INFINITY, -f64::INFINITY, 0.0]
        .into_iter()
        .map(TestBackend::from_f64)
        .collect();
    let tensor = TestBackend::tensor_from_slice(&data, &[5]);

    // Check for NaN
    let is_nan = TestBackend::tensor_isnan(&tensor);
    let nan_data = TestBackend::tensor_to_bool(&is_nan);
    assert_eq!(nan_data, vec![false, true, false, false, false]);

    // Check for infinity
    let is_inf = TestBackend::tensor_isinf(&tensor);
    let inf_data = TestBackend::tensor_to_bool(&is_inf);
    assert_eq!(inf_data, vec![false, false, true, true, false]);

    // Check for finite
    let is_finite = TestBackend::tensor_isfinite(&tensor);
    let finite_data = TestBackend::tensor_to_bool(&is_finite);
    assert_eq!(finite_data, vec![true, false, false, false, true]);
}

#[test]
fn test_burn_tensor_where() {
    // Note: We need to import the types to create boolean tensors
    use aleator_core::backend::burn::BurnBoolTensor;

    let condition_data = vec![true, false, true, false, true, false];
    let condition = BurnBoolTensor::<NdArray>::new(condition_data, vec![2, 3]);

    let true_vals = TestBackend::ones(&[2, 3]);
    let false_vals = TestBackend::zeros(&[2, 3]);

    let result = TestBackend::tensor_where(&condition, &true_vals, &false_vals);
    let result_data = TestBackend::tensor_to_scalars(&result);

    let expected = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
    for (scalar, expected) in result_data.iter().zip(expected.iter()) {
        assert_relative_eq!(TestBackend::to_f64(scalar), *expected);
    }
}
