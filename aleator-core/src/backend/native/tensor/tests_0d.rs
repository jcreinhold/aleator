//! Tests for 0D tensor (scalar) support in SimpleTensor
//!
//! This module tests that SimpleTensor properly handles 0D tensors as first-class citizens.

#[cfg(test)]
mod tests {
    use super::super::{SimpleTensor, shape_ops::ShapeOperations};
    use crate::backend::tensor_ops::TensorOps;
    use approx::assert_relative_eq;

    #[test]
    fn test_scalar_creation() {
        let scalar = SimpleTensor::<f64>::scalar(42.0);
        assert_eq!(scalar.shape(), &[]);
        assert_eq!(scalar.numel(), 1);
        assert_eq!(scalar.as_scalar(), 42.0);
        assert!(scalar.is_scalar());
    }

    #[test]
    fn test_scalar_from_data() {
        let scalar = SimpleTensor::<f64>::from_data(&[3.14], &[]);
        assert!(scalar.is_scalar());
        assert_relative_eq!(scalar.as_scalar(), 3.14);
    }

    #[test]
    #[should_panic(expected = "Data length 2 does not match shape [] (expected 1)")]
    fn test_invalid_scalar_creation() {
        SimpleTensor::<f64>::new(vec![1.0, 2.0], vec![]);
    }

    #[test]
    #[should_panic(expected = "Data length 0 does not match shape [] (expected 1)")]
    fn test_empty_scalar_creation() {
        SimpleTensor::<f64>::new(vec![], vec![]);
    }

    #[test]
    fn test_scalar_indexing() {
        let scalar = SimpleTensor::<f64>::scalar(5.0);
        assert_eq!(scalar.index_to_flat(&[]), 0);
        assert_eq!(scalar.flat_to_index(0), vec![]);
    }

    #[test]
    #[should_panic(expected = "Invalid flat index 1 for 0D tensor")]
    fn test_invalid_scalar_flat_index() {
        let scalar = SimpleTensor::<f64>::scalar(5.0);
        scalar.flat_to_index(1);
    }

    #[test]
    #[should_panic(expected = "Index dimension 1 does not match tensor dimension 0")]
    fn test_invalid_scalar_index() {
        let scalar = SimpleTensor::<f64>::scalar(5.0);
        scalar.index_to_flat(&[0]);
    }

    #[test]
    fn test_scalar_to_vec() {
        let scalar = SimpleTensor::<f64>::scalar(2.5);
        assert_eq!(scalar.to_vec(), vec![2.5]);
    }

    #[test]
    fn test_tensor_ops_trait_implementation() {
        // Verify SimpleTensor satisfies TensorOps trait
        fn assert_tensor_ops<T: TensorOps>() {}
        assert_tensor_ops::<SimpleTensor<f64>>();

        // Test all trait methods
        let scalar = SimpleTensor::<f64>::scalar(2.5);
        assert_eq!(scalar.as_scalar(), 2.5);
        assert!(scalar.is_scalar());
        assert_eq!(scalar.shape(), &[]);
        assert_eq!(scalar.numel(), 1);
        assert_eq!(scalar.to_vec(), vec![2.5]);
    }

    #[test]
    fn test_scalar_broadcasting() {
        let scalar = SimpleTensor::<f64>::scalar(5.0);

        // Broadcast to vector
        let broadcast = ShapeOperations::broadcast(&scalar, &[3]);
        assert_eq!(broadcast.shape(), &[3]);
        assert_eq!(broadcast.to_vec(), vec![5.0, 5.0, 5.0]);

        // Broadcast to matrix
        let broadcast = ShapeOperations::broadcast(&scalar, &[2, 2]);
        assert_eq!(broadcast.shape(), &[2, 2]);
        assert_eq!(broadcast.to_vec(), vec![5.0, 5.0, 5.0, 5.0]);

        // Broadcast to another scalar
        let broadcast = ShapeOperations::broadcast(&scalar, &[]);
        assert_eq!(broadcast.shape(), &[]);
        assert_eq!(broadcast.as_scalar(), 5.0);
    }

    #[test]
    fn test_scalar_reshape() {
        let scalar = SimpleTensor::<f64>::scalar(7.0);

        // Reshape scalar to 1-element vector
        let vector = ShapeOperations::reshape(&scalar, &[1]);
        assert_eq!(vector.shape(), &[1]);
        assert_eq!(vector.to_vec(), vec![7.0]);

        // Reshape back to scalar
        let scalar2 = ShapeOperations::reshape(&vector, &[]);
        assert_eq!(scalar2.shape(), &[]);
        assert_eq!(scalar2.as_scalar(), 7.0);

        // Reshape to 1x1 matrix
        let matrix = ShapeOperations::reshape(&scalar, &[1, 1]);
        assert_eq!(matrix.shape(), &[1, 1]);
        assert_eq!(matrix.to_vec(), vec![7.0]);
    }

    #[test]
    #[should_panic(expected = "Cannot reshape tensor with 1 elements to shape [2] (2 elements)")]
    fn test_invalid_scalar_reshape() {
        let scalar = SimpleTensor::<f64>::scalar(7.0);
        ShapeOperations::reshape(&scalar, &[2]);
    }

    #[test]
    fn test_scalar_squeeze_unsqueeze() {
        let scalar = SimpleTensor::<f64>::scalar(3.0);

        // Squeeze does nothing to scalar
        let squeezed = ShapeOperations::squeeze(&scalar);
        assert_eq!(squeezed.shape(), &[]);
        assert_eq!(squeezed.as_scalar(), 3.0);

        // Unsqueeze adds dimension
        let unsqueezed = ShapeOperations::unsqueeze(&scalar, 0);
        assert_eq!(unsqueezed.shape(), &[1]);
        assert_eq!(unsqueezed.to_vec(), vec![3.0]);

        // Squeeze removes it again
        let squeezed_again = ShapeOperations::squeeze(&unsqueezed);
        assert_eq!(squeezed_again.shape(), &[]);
        assert_eq!(squeezed_again.as_scalar(), 3.0);
    }

    #[test]
    #[should_panic(expected = "Invalid axis 1 for 0D tensor")]
    fn test_invalid_scalar_unsqueeze() {
        let scalar = SimpleTensor::<f64>::scalar(3.0);
        ShapeOperations::unsqueeze(&scalar, 1);
    }

    #[test]
    fn test_scalar_squeeze_from_all_ones() {
        // Test squeezing tensor with all dimensions = 1 produces scalar
        let tensor = SimpleTensor::<f64>::new(vec![8.0], vec![1, 1, 1]);
        let squeezed = ShapeOperations::squeeze(&tensor);
        assert_eq!(squeezed.shape(), &[]);
        assert_eq!(squeezed.as_scalar(), 8.0);

        // Test squeezing 1-element vector produces scalar
        let vector = SimpleTensor::<f64>::new(vec![8.0], vec![1]);
        let squeezed = ShapeOperations::squeeze(&vector);
        assert_eq!(squeezed.shape(), &[]);
        assert_eq!(squeezed.as_scalar(), 8.0);
    }

    #[test]
    fn test_vector_to_scalar_conversion() {
        // 1-element vector can be reshaped to scalar
        let vector = SimpleTensor::<f64>::new(vec![9.0], vec![1]);
        let scalar = ShapeOperations::reshape(&vector, &[]);
        assert!(scalar.is_scalar());
        assert_eq!(scalar.as_scalar(), 9.0);

        // Scalar to vector
        let vector2 = ShapeOperations::reshape(&scalar, &[1]);
        assert!(!vector2.is_scalar());
        assert_eq!(vector2.shape(), &[1]);
        assert_eq!(vector2.to_vec(), vec![9.0]);
    }

    #[test]
    fn test_is_scalar_detection() {
        let scalar = SimpleTensor::<f64>::scalar(1.0);
        let vector = SimpleTensor::<f64>::from_data(&[1.0, 2.0], &[2]);
        let matrix = SimpleTensor::<f64>::from_data(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
        let one_vector = SimpleTensor::<f64>::from_data(&[1.0], &[1]);

        assert!(scalar.is_scalar());
        assert!(!vector.is_scalar());
        assert!(!matrix.is_scalar());
        assert!(!one_vector.is_scalar()); // [1] is not the same as []
    }

    #[test]
    fn test_different_float_types() {
        let scalar_f32 = SimpleTensor::<f32>::scalar(1.5);
        assert_eq!(scalar_f32.as_scalar(), 1.5);
        assert!(scalar_f32.is_scalar());

        let scalar_f64 = SimpleTensor::<f64>::scalar(2.5);
        assert_eq!(scalar_f64.as_scalar(), 2.5);
        assert!(scalar_f64.is_scalar());
    }

    #[test]
    #[should_panic(expected = "as_scalar() called on non-scalar tensor with shape [2]")]
    fn test_as_scalar_on_vector_panics() {
        let vector = SimpleTensor::<f64>::from_data(&[1.0, 2.0], &[2]);
        vector.as_scalar();
    }

    #[test]
    #[should_panic(expected = "as_scalar() called on non-scalar tensor with shape [1]")]
    fn test_as_scalar_on_one_vector_panics() {
        let vector = SimpleTensor::<f64>::from_data(&[1.0], &[1]);
        vector.as_scalar(); // [1] is not a scalar, should panic
    }
}
