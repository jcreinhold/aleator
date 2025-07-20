//! Tests for extended tensor backend operations

#![allow(clippy::cast_sign_loss)]
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::indexing_slicing)]

use aleator_core::backend::{ComputationBackend, NativeBackend, TensorBackend};

#[test]
fn test_tensor_creation() {
    // From shape with fill value
    let zeros = NativeBackend::zeros(&[2, 3]);
    assert_eq!(NativeBackend::tensor_shape(&zeros), vec![2, 3]);
    let data = NativeBackend::tensor_to_scalars(&zeros);
    assert!(data.iter().all(|&x| x == 0.0));

    let ones = NativeBackend::ones(&[2, 3]);
    let data = NativeBackend::tensor_to_scalars(&ones);
    assert!(data.iter().all(|&x| (x - 1.0f64).abs() < f64::EPSILON));

    // From data with shape
    let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let tensor = NativeBackend::tensor_from_slice(&data, &[2, 3]);
    assert_eq!(NativeBackend::tensor_shape(&tensor), vec![2, 3]);
}

#[test]
fn test_tensor_reshape() {
    let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let tensor = NativeBackend::tensor_from_slice(&data, &[2, 3]);

    // Reshape to [3, 2]
    let reshaped = NativeBackend::tensor_reshape(&tensor, &[3, 2]);
    assert_eq!(NativeBackend::tensor_shape(&reshaped), vec![3, 2]);

    // Data should be preserved
    let reshaped_data = NativeBackend::tensor_to_scalars(&reshaped);
    assert_eq!(reshaped_data, data);

    // Reshape to [6]
    let flattened = NativeBackend::tensor_reshape(&tensor, &[6]);
    assert_eq!(NativeBackend::tensor_shape(&flattened), vec![6]);
}

#[test]
#[should_panic(expected = "reshape")]
fn test_invalid_reshape() {
    let tensor = NativeBackend::ones(&[2, 3]);
    // This should panic - wrong number of elements
    let _ = NativeBackend::tensor_reshape(&tensor, &[2, 2]);
}

#[test]
fn test_tensor_broadcast() {
    // Broadcasting [3] to [2, 3]
    let data = vec![1.0, 2.0, 3.0];
    let tensor = NativeBackend::tensor_from_slice(&data, &[3]);
    let broadcast = NativeBackend::tensor_broadcast(&tensor, &[2, 3]);

    assert_eq!(NativeBackend::tensor_shape(&broadcast), vec![2, 3]);
    let broadcast_data = NativeBackend::tensor_to_scalars(&broadcast);
    assert_eq!(broadcast_data, vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);

    // Broadcasting [1, 3] to [2, 3]
    let tensor = NativeBackend::tensor_from_slice(&data, &[1, 3]);
    let broadcast = NativeBackend::tensor_broadcast(&tensor, &[2, 3]);
    assert_eq!(NativeBackend::tensor_shape(&broadcast), vec![2, 3]);

    // Broadcasting scalar-like [1] to [3]
    let scalar_tensor = NativeBackend::tensor_from_slice(&[5.0], &[1]);
    let broadcast = NativeBackend::tensor_broadcast(&scalar_tensor, &[3]);
    let broadcast_data = NativeBackend::tensor_to_scalars(&broadcast);
    assert_eq!(broadcast_data, vec![5.0, 5.0, 5.0]);
}

#[test]
fn test_tensor_squeeze_unsqueeze() {
    // Test squeeze - remove dimensions of size 1
    let tensor = NativeBackend::ones(&[1, 3, 1, 4]);
    let squeezed = NativeBackend::tensor_squeeze(&tensor);
    assert_eq!(NativeBackend::tensor_shape(&squeezed), vec![3, 4]);

    // Test unsqueeze - add dimension at axis
    let tensor = NativeBackend::ones(&[3, 4]);
    let unsqueezed = NativeBackend::tensor_unsqueeze(&tensor, 0);
    assert_eq!(NativeBackend::tensor_shape(&unsqueezed), vec![1, 3, 4]);

    let unsqueezed = NativeBackend::tensor_unsqueeze(&tensor, 1);
    assert_eq!(NativeBackend::tensor_shape(&unsqueezed), vec![3, 1, 4]);

    let unsqueezed = NativeBackend::tensor_unsqueeze(&tensor, 2);
    assert_eq!(NativeBackend::tensor_shape(&unsqueezed), vec![3, 4, 1]);
}

#[test]
fn test_tensor_transpose() {
    let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let tensor = NativeBackend::tensor_from_slice(&data, &[2, 3]);

    // Transpose swaps last two dimensions
    let transposed = NativeBackend::tensor_transpose(&tensor);
    assert_eq!(NativeBackend::tensor_shape(&transposed), vec![3, 2]);

    let transposed_data = NativeBackend::tensor_to_scalars(&transposed);
    // Original: [[1, 2, 3], [4, 5, 6]]
    // Transposed: [[1, 4], [2, 5], [3, 6]]
    assert_eq!(transposed_data, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
}

#[test]
fn test_tensor_matmul() {
    // Matrix multiplication [2, 3] × [3, 2] = [2, 2]
    let a_data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let a = NativeBackend::tensor_from_slice(&a_data, &[2, 3]);

    let b_data = vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
    let b = NativeBackend::tensor_from_slice(&b_data, &[3, 2]);

    let c = NativeBackend::tensor_matmul(&a, &b);
    assert_eq!(NativeBackend::tensor_shape(&c), vec![2, 2]);

    let c_data = NativeBackend::tensor_to_scalars(&c);
    // [1*7 + 2*9 + 3*11, 1*8 + 2*10 + 3*12] = [58, 64]
    // [4*7 + 5*9 + 6*11, 4*8 + 5*10 + 6*12] = [139, 154]
    assert_eq!(c_data, vec![58.0, 64.0, 139.0, 154.0]);

    // Vector-matrix multiplication [3] × [3, 2] = [2]
    let v = NativeBackend::tensor_from_slice(&[1.0, 2.0, 3.0], &[3]);
    let result = NativeBackend::tensor_matmul(&v, &b);
    assert_eq!(NativeBackend::tensor_shape(&result), vec![2]);
}

#[test]
fn test_tensor_reduction_ops() {
    let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let tensor = NativeBackend::tensor_from_slice(&data, &[2, 3]);

    // Sum along axis
    let sum_axis0 = NativeBackend::tensor_sum_axis(&tensor, 0);
    assert_eq!(NativeBackend::tensor_shape(&sum_axis0), vec![3]);
    let sum_data = NativeBackend::tensor_to_scalars(&sum_axis0);
    assert_eq!(sum_data, vec![5.0, 7.0, 9.0]); // [1+4, 2+5, 3+6]

    let sum_axis1 = NativeBackend::tensor_sum_axis(&tensor, 1);
    assert_eq!(NativeBackend::tensor_shape(&sum_axis1), vec![2]);
    let sum_data = NativeBackend::tensor_to_scalars(&sum_axis1);
    assert_eq!(sum_data, vec![6.0, 15.0]); // [1+2+3, 4+5+6]

    // Mean along axis
    let mean_axis0 = NativeBackend::tensor_mean_axis(&tensor, 0);
    let mean_data = NativeBackend::tensor_to_scalars(&mean_axis0);
    assert_eq!(mean_data, vec![2.5, 3.5, 4.5]); // [5/2, 7/2, 9/2]

    // Max/min along axis
    let max_axis1 = NativeBackend::tensor_max_axis(&tensor, 1);
    let max_data = NativeBackend::tensor_to_scalars(&max_axis1);
    assert_eq!(max_data, vec![3.0, 6.0]);

    let min_axis1 = NativeBackend::tensor_min_axis(&tensor, 1);
    let min_data = NativeBackend::tensor_to_scalars(&min_axis1);
    assert_eq!(min_data, vec![1.0, 4.0]);
}

#[test]
fn test_tensor_indexing() {
    let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let tensor = NativeBackend::tensor_from_slice(&data, &[2, 3]);

    // Get single element
    let elem = NativeBackend::tensor_get(&tensor, &[0, 1]);
    approx::assert_relative_eq!(elem, 2.0);

    let elem = NativeBackend::tensor_get(&tensor, &[1, 2]);
    approx::assert_relative_eq!(elem, 6.0);

    // Get slice along axis
    let row0 = NativeBackend::tensor_slice(&tensor, 0, 0);
    assert_eq!(NativeBackend::tensor_shape(&row0), vec![3]);
    let row0_data = NativeBackend::tensor_to_scalars(&row0);
    assert_eq!(row0_data, vec![1.0, 2.0, 3.0]);

    let col1 = NativeBackend::tensor_slice(&tensor, 1, 1);
    assert_eq!(NativeBackend::tensor_shape(&col1), vec![2]);
    let col1_data = NativeBackend::tensor_to_scalars(&col1);
    assert_eq!(col1_data, vec![2.0, 5.0]);
}

#[test]
fn test_tensor_concatenate() {
    let a = NativeBackend::tensor_from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let b = NativeBackend::tensor_from_slice(&[5.0, 6.0, 7.0, 8.0], &[2, 2]);

    // Concatenate along axis 0
    let concat0 = NativeBackend::tensor_concat(&[&a, &b], 0);
    assert_eq!(NativeBackend::tensor_shape(&concat0), vec![4, 2]);
    let data = NativeBackend::tensor_to_scalars(&concat0);
    assert_eq!(data, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);

    // Concatenate along axis 1
    let concat1 = NativeBackend::tensor_concat(&[&a, &b], 1);
    assert_eq!(NativeBackend::tensor_shape(&concat1), vec![2, 4]);
    let data = NativeBackend::tensor_to_scalars(&concat1);
    assert_eq!(data, vec![1.0, 2.0, 5.0, 6.0, 3.0, 4.0, 7.0, 8.0]);
}

#[test]
fn test_tensor_split() {
    let tensor = NativeBackend::tensor_from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);

    // Split along axis 0
    let splits = NativeBackend::tensor_split(&tensor, 2, 0);
    assert_eq!(splits.len(), 2);
    assert_eq!(NativeBackend::tensor_shape(&splits[0]), vec![1, 3]);
    assert_eq!(NativeBackend::tensor_shape(&splits[1]), vec![1, 3]);

    // Split along axis 1
    let splits = NativeBackend::tensor_split(&tensor, 3, 1);
    assert_eq!(splits.len(), 3);
    for split in &splits {
        assert_eq!(NativeBackend::tensor_shape(split), vec![2, 1]);
    }
}

#[test]
fn test_tensor_advanced_indexing() {
    let tensor = NativeBackend::tensor_from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);

    // Gather - select elements by indices
    let indices = vec![0, 2, 1];
    let gathered = NativeBackend::tensor_gather(&tensor, &indices, 1);
    assert_eq!(NativeBackend::tensor_shape(&gathered), vec![2, 3]);
    let data = NativeBackend::tensor_to_scalars(&gathered);
    // Select columns 0, 2, 1 from each row
    assert_eq!(data, vec![1.0, 3.0, 2.0, 4.0, 6.0, 5.0]);

    // Where - conditional selection
    use aleator_core::backend::simple_tensor::SimpleBoolTensor;
    let condition = SimpleBoolTensor::from_slice(&[true, false, true, false, true, false], vec![2, 3]);
    let true_vals = NativeBackend::ones(&[2, 3]);
    let false_vals = NativeBackend::zeros(&[2, 3]);
    let result = NativeBackend::tensor_where(&condition, &true_vals, &false_vals);
    let data = NativeBackend::tensor_to_scalars(&result);
    assert_eq!(data, vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0]);
}

#[test]
fn test_tensor_comparison_ops() {
    let a = NativeBackend::tensor_from_slice(&[1.0, 2.0, 3.0], &[3]);
    let b = NativeBackend::tensor_from_slice(&[2.0, 2.0, 2.0], &[3]);

    // Element-wise comparisons
    let eq = NativeBackend::tensor_eq(&a, &b);
    let eq_data: Vec<bool> = NativeBackend::tensor_to_bool(&eq);
    assert_eq!(eq_data, vec![false, true, false]);

    let lt = NativeBackend::tensor_lt(&a, &b);
    let lt_data: Vec<bool> = NativeBackend::tensor_to_bool(&lt);
    assert_eq!(lt_data, vec![true, false, false]);

    let gt = NativeBackend::tensor_gt(&a, &b);
    let gt_data: Vec<bool> = NativeBackend::tensor_to_bool(&gt);
    assert_eq!(gt_data, vec![false, false, true]);
}

#[test]
fn test_tensor_nan_inf_handling() {
    let data = vec![1.0, f64::NAN, f64::INFINITY, -f64::INFINITY, 0.0];
    let tensor = NativeBackend::tensor_from_slice(&data, &[5]);

    // Check for NaN
    let is_nan = NativeBackend::tensor_isnan(&tensor);
    let nan_data: Vec<bool> = NativeBackend::tensor_to_bool(&is_nan);
    assert_eq!(nan_data, vec![false, true, false, false, false]);

    // Check for infinity
    let is_inf = NativeBackend::tensor_isinf(&tensor);
    let inf_data: Vec<bool> = NativeBackend::tensor_to_bool(&is_inf);
    assert_eq!(inf_data, vec![false, false, true, true, false]);

    // Check for finite
    let is_finite = NativeBackend::tensor_isfinite(&tensor);
    let finite_data: Vec<bool> = NativeBackend::tensor_to_bool(&is_finite);
    assert_eq!(finite_data, vec![true, false, false, false, true]);
}

// Property-based tests
use proptest::prelude::*;

proptest! {
    #[test]
    fn prop_tensor_reshape_preserves_elements(
        dims in prop::collection::vec(1usize..10, 1..4),
        reshape_strategy in 0..3usize
    ) {
        let total_elements: usize = dims.iter().product();
        prop_assume!(total_elements > 0 && total_elements <= 1000);

        // Generate valid reshape dimensions based on strategy
        let new_dims = match reshape_strategy {
            1 => vec![1, total_elements], // Add leading dimension
            2 => {
                // Try to factorize into 2 dimensions
                let mut result = vec![total_elements];
                for i in 2..=(total_elements as f64).sqrt() as usize + 1 {
                    if total_elements % i == 0 {
                        result = vec![i, total_elements / i];
                        break;
                    }
                }
                result
            }
            _ => vec![total_elements],
        };

        let data: Vec<f64> = (0..total_elements).map(|i| i as f64).collect();
        let tensor = NativeBackend::tensor_from_slice(&data, &dims);
        let reshaped = NativeBackend::tensor_reshape(&tensor, &new_dims);

        let reshaped_data = NativeBackend::tensor_to_scalars(&reshaped);
        prop_assert_eq!(data, reshaped_data);
    }

    #[test]
    fn prop_tensor_transpose_involution(rows in 1usize..20, cols in 1usize..20) {
        let total = rows * cols;
        let data: Vec<f64> = (0..total).map(|i| i as f64).collect();
        let tensor = NativeBackend::tensor_from_slice(&data, &[rows, cols]);

        let transposed = NativeBackend::tensor_transpose(&tensor);
        let double_transposed = NativeBackend::tensor_transpose(&transposed);

        prop_assert_eq!(
            NativeBackend::tensor_shape(&double_transposed),
            vec![rows, cols]
        );

        let final_data = NativeBackend::tensor_to_scalars(&double_transposed);
        prop_assert_eq!(data, final_data);
    }

    #[test]
    fn prop_tensor_broadcast_consistency(
        base_dims in prop::collection::vec(1usize..5, 1..3),
        broadcast_dims in prop::collection::vec(1usize..5, 1..3)
    ) {
        // Ensure valid broadcasting
        prop_assume!(base_dims.len() <= broadcast_dims.len());
        let valid_broadcast = base_dims.iter().rev().zip(broadcast_dims.iter().rev())
            .all(|(b, t)| *b == 1 || b == t);
        prop_assume!(valid_broadcast);

        let base_size: usize = base_dims.iter().product();
        prop_assume!(base_size > 0 && base_size <= 100);

        let data: Vec<f64> = (0..base_size).map(|i| i as f64).collect();
        let tensor = NativeBackend::tensor_from_slice(&data, &base_dims);

        let broadcast = NativeBackend::tensor_broadcast(&tensor, &broadcast_dims);
        prop_assert_eq!(NativeBackend::tensor_shape(&broadcast), broadcast_dims);
    }
}
