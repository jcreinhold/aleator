//! Tests for TensorBackend operations with 0D tensors
//!
//! This module tests that TensorBackend operations properly handle 0D tensors.

#[cfg(test)]
mod tests {
    use super::super::SimpleTensor;
    use crate::backend::{NativeBackend, TensorBackend, TensorOps};
    use approx::assert_relative_eq;

    type Backend = NativeBackend<f64>;

    #[test]
    fn test_zeros_scalar() {
        let scalar = Backend::zeros(&[]);
        assert_eq!(scalar.shape(), &[]);
        assert_eq!(scalar.numel(), 1);
        assert_eq!(scalar.as_scalar(), 0.0);
    }

    #[test]
    fn test_ones_scalar() {
        let scalar = Backend::ones(&[]);
        assert_eq!(scalar.shape(), &[]);
        assert_eq!(scalar.numel(), 1);
        assert_eq!(scalar.as_scalar(), 1.0);
    }

    #[test]
    fn test_tensor_from_slice_scalar() {
        let scalar = Backend::tensor_from_slice(&[3.14], &[]);
        assert_eq!(scalar.shape(), &[]);
        assert_relative_eq!(scalar.as_scalar(), 3.14);
    }

    #[test]
    fn test_tensor_shape_scalar() {
        let scalar = SimpleTensor::<f64>::scalar(5.0);
        let shape = Backend::tensor_shape(&scalar);
        assert_eq!(shape, vec![]);
    }

    #[test]
    fn test_tensor_to_vec_scalar() {
        let scalar = SimpleTensor::<f64>::scalar(7.0);
        let vec = Backend::tensor_to_vec(&scalar);
        assert_eq!(vec, vec![7.0]);
    }

    #[test]
    fn test_tensor_get_scalar() {
        let scalar = SimpleTensor::<f64>::scalar(9.0);
        let value = Backend::tensor_get(&scalar, &[]);
        assert_eq!(value, 9.0);
    }

    #[test]
    #[should_panic(expected = "Cannot index 0D tensor with indices [0]")]
    fn test_tensor_get_scalar_invalid_index() {
        let scalar = SimpleTensor::<f64>::scalar(9.0);
        Backend::tensor_get(&scalar, &[0]);
    }

    #[test]
    fn test_tensor_reshape_scalar() {
        let scalar = SimpleTensor::<f64>::scalar(4.0);

        // Reshape to vector
        let vector = Backend::tensor_reshape(&scalar, &[1]);
        assert_eq!(vector.shape(), &[1]);
        assert_eq!(vector.to_vec(), vec![4.0]);

        // Reshape back to scalar
        let scalar2 = Backend::tensor_reshape(&vector, &[]);
        assert_eq!(scalar2.shape(), &[]);
        assert_eq!(scalar2.as_scalar(), 4.0);
    }

    #[test]
    fn test_tensor_broadcast_scalar() {
        let scalar = SimpleTensor::<f64>::scalar(2.0);

        // Broadcast to vector
        let vector = Backend::tensor_broadcast(&scalar, &[3]);
        assert_eq!(vector.shape(), &[3]);
        assert_eq!(vector.to_vec(), vec![2.0, 2.0, 2.0]);

        // Broadcast to matrix
        let matrix = Backend::tensor_broadcast(&scalar, &[2, 2]);
        assert_eq!(matrix.shape(), &[2, 2]);
        assert_eq!(matrix.to_vec(), vec![2.0, 2.0, 2.0, 2.0]);

        // Broadcast to scalar (no-op)
        let scalar2 = Backend::tensor_broadcast(&scalar, &[]);
        assert_eq!(scalar2.shape(), &[]);
        assert_eq!(scalar2.as_scalar(), 2.0);
    }

    #[test]
    fn test_tensor_squeeze_scalar() {
        let scalar = SimpleTensor::<f64>::scalar(6.0);
        let squeezed = Backend::tensor_squeeze(&scalar);
        assert_eq!(squeezed.shape(), &[]);
        assert_eq!(squeezed.as_scalar(), 6.0);
    }

    #[test]
    fn test_tensor_unsqueeze_scalar() {
        let scalar = SimpleTensor::<f64>::scalar(8.0);
        let unsqueezed = Backend::tensor_unsqueeze(&scalar, 0);
        assert_eq!(unsqueezed.shape(), &[1]);
        assert_eq!(unsqueezed.to_vec(), vec![8.0]);
    }

    #[test]
    fn test_boolean_operations_on_scalars() {
        let scalar1 = SimpleTensor::<f64>::scalar(5.0);
        let scalar2 = SimpleTensor::<f64>::scalar(5.0);
        let scalar3 = SimpleTensor::<f64>::scalar(3.0);

        // Test equality
        let eq_result = Backend::tensor_eq(&scalar1, &scalar2);
        assert_eq!(eq_result.shape, vec![]);
        assert_eq!(eq_result.data, vec![true]);

        let eq_result2 = Backend::tensor_eq(&scalar1, &scalar3);
        assert_eq!(eq_result2.shape, vec![]);
        assert_eq!(eq_result2.data, vec![false]);

        // Test less than
        let lt_result = Backend::tensor_lt(&scalar3, &scalar1);
        assert_eq!(lt_result.shape, vec![]);
        assert_eq!(lt_result.data, vec![true]);

        // Test greater than
        let gt_result = Backend::tensor_gt(&scalar1, &scalar3);
        assert_eq!(gt_result.shape, vec![]);
        assert_eq!(gt_result.data, vec![true]);
    }

    #[test]
    fn test_scalar_nan_inf_checks() {
        let nan_scalar = SimpleTensor::<f64>::scalar(f64::NAN);
        let inf_scalar = SimpleTensor::<f64>::scalar(f64::INFINITY);
        let finite_scalar = SimpleTensor::<f64>::scalar(42.0);

        // Test NaN detection
        let is_nan = Backend::tensor_isnan(&nan_scalar);
        assert_eq!(is_nan.shape, vec![]);
        assert_eq!(is_nan.data, vec![true]);

        let is_nan2 = Backend::tensor_isnan(&finite_scalar);
        assert_eq!(is_nan2.data, vec![false]);

        // Test infinity detection
        let is_inf = Backend::tensor_isinf(&inf_scalar);
        assert_eq!(is_inf.shape, vec![]);
        assert_eq!(is_inf.data, vec![true]);

        let is_inf2 = Backend::tensor_isinf(&finite_scalar);
        assert_eq!(is_inf2.data, vec![false]);

        // Test finite detection
        let is_finite = Backend::tensor_isfinite(&finite_scalar);
        assert_eq!(is_finite.shape, vec![]);
        assert_eq!(is_finite.data, vec![true]);

        let is_finite2 = Backend::tensor_isfinite(&nan_scalar);
        assert_eq!(is_finite2.data, vec![false]);
    }

    #[test]
    fn test_where_with_scalars() {
        let condition = crate::backend::simple_tensor::SimpleBoolTensor::new(vec![true], vec![]);
        let true_val = SimpleTensor::<f64>::scalar(10.0);
        let false_val = SimpleTensor::<f64>::scalar(20.0);

        let result = Backend::tensor_where(&condition, &true_val, &false_val);
        assert_eq!(result.shape(), &[]);
        assert_eq!(result.as_scalar(), 10.0);

        let condition2 = crate::backend::simple_tensor::SimpleBoolTensor::new(vec![false], vec![]);
        let result2 = Backend::tensor_where(&condition2, &true_val, &false_val);
        assert_eq!(result2.shape(), &[]);
        assert_eq!(result2.as_scalar(), 20.0);
    }
}
