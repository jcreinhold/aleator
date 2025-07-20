//! Comprehensive tests for the unified tensor backend architecture

#[cfg(test)]
mod tests {
    use aleator_core::backend::{
        compute::ComputeBackend,
        scalar::{IntoTensor, Scalar},
        tensor_ops::TensorOps,
    };

    // Mock tensor type for testing
    #[derive(Clone, Debug)]
    struct MockTensor {
        data: Vec<f64>,
        shape: Vec<usize>,
    }

    impl TensorOps for MockTensor {
        fn scalar(value: f64) -> Self {
            Self {
                data: vec![value],
                shape: vec![], // 0D tensor
            }
        }

        fn as_scalar(&self) -> f64 {
            assert!(self.is_scalar(), "Tensor is not a scalar: shape={:?}", self.shape);
            self.data[0]
        }

        fn is_scalar(&self) -> bool {
            self.shape.is_empty() || self.shape == vec![1]
        }

        fn shape(&self) -> &[usize] {
            &self.shape
        }

        fn from_data(data: &[f64], shape: &[usize]) -> Self {
            let expected_len: usize = shape.iter().product();
            assert_eq!(
                data.len(),
                expected_len,
                "Data length {} doesn't match shape {:?} (expected {})",
                data.len(),
                shape,
                expected_len
            );

            Self {
                data: data.to_vec(),
                shape: shape.to_vec(),
            }
        }

        fn to_vec(&self) -> Vec<f64> {
            self.data.clone()
        }
    }

    // Mock backend for testing
    #[derive(Debug)]
    struct MockBackend;

    impl ComputeBackend for MockBackend {
        type Tensor = MockTensor;

        fn add(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
            // Simple implementation for testing - no broadcasting yet
            if a.shape != b.shape {
                panic!("Shape mismatch: {:?} vs {:?}", a.shape, b.shape);
            }

            let data: Vec<f64> = a.data.iter().zip(&b.data).map(|(x, y)| x + y).collect();

            MockTensor {
                data,
                shape: a.shape.clone(),
            }
        }

        fn sub(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
            if a.shape != b.shape {
                panic!("Shape mismatch: {:?} vs {:?}", a.shape, b.shape);
            }

            let data: Vec<f64> = a.data.iter().zip(&b.data).map(|(x, y)| x - y).collect();

            MockTensor {
                data,
                shape: a.shape.clone(),
            }
        }

        fn mul(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
            if a.shape != b.shape {
                panic!("Shape mismatch: {:?} vs {:?}", a.shape, b.shape);
            }

            let data: Vec<f64> = a.data.iter().zip(&b.data).map(|(x, y)| x * y).collect();

            MockTensor {
                data,
                shape: a.shape.clone(),
            }
        }

        fn div(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
            if a.shape != b.shape {
                panic!("Shape mismatch: {:?} vs {:?}", a.shape, b.shape);
            }

            let data: Vec<f64> = a.data.iter().zip(&b.data).map(|(x, y)| x / y).collect();

            MockTensor {
                data,
                shape: a.shape.clone(),
            }
        }

        fn neg(&self, x: &Self::Tensor) -> Self::Tensor {
            MockTensor {
                data: x.data.iter().map(|v| -v).collect(),
                shape: x.shape.clone(),
            }
        }

        fn exp(&self, x: &Self::Tensor) -> Self::Tensor {
            MockTensor {
                data: x.data.iter().map(|v| v.exp()).collect(),
                shape: x.shape.clone(),
            }
        }

        fn log(&self, x: &Self::Tensor) -> Self::Tensor {
            MockTensor {
                data: x.data.iter().map(|v| v.ln()).collect(),
                shape: x.shape.clone(),
            }
        }

        fn sqrt(&self, x: &Self::Tensor) -> Self::Tensor {
            MockTensor {
                data: x.data.iter().map(|v| v.sqrt()).collect(),
                shape: x.shape.clone(),
            }
        }

        fn pow(&self, base: &Self::Tensor, exp: &Self::Tensor) -> Self::Tensor {
            if base.shape != exp.shape {
                panic!("Shape mismatch: {:?} vs {:?}", base.shape, exp.shape);
            }

            let data: Vec<f64> = base.data.iter().zip(&exp.data).map(|(b, e)| b.powf(*e)).collect();

            MockTensor {
                data,
                shape: base.shape.clone(),
            }
        }

        fn abs(&self, x: &Self::Tensor) -> Self::Tensor {
            MockTensor {
                data: x.data.iter().map(|v| v.abs()).collect(),
                shape: x.shape.clone(),
            }
        }

        fn sin(&self, x: &Self::Tensor) -> Self::Tensor {
            MockTensor {
                data: x.data.iter().map(|v| v.sin()).collect(),
                shape: x.shape.clone(),
            }
        }

        fn cos(&self, x: &Self::Tensor) -> Self::Tensor {
            MockTensor {
                data: x.data.iter().map(|v| v.cos()).collect(),
                shape: x.shape.clone(),
            }
        }

        fn gt(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
            if a.shape != b.shape {
                panic!("Shape mismatch: {:?} vs {:?}", a.shape, b.shape);
            }

            let data: Vec<f64> = a
                .data
                .iter()
                .zip(&b.data)
                .map(|(x, y)| if x > y { 1.0 } else { 0.0 })
                .collect();

            MockTensor {
                data,
                shape: a.shape.clone(),
            }
        }

        fn lt(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
            if a.shape != b.shape {
                panic!("Shape mismatch: {:?} vs {:?}", a.shape, b.shape);
            }

            let data: Vec<f64> = a
                .data
                .iter()
                .zip(&b.data)
                .map(|(x, y)| if x < y { 1.0 } else { 0.0 })
                .collect();

            MockTensor {
                data,
                shape: a.shape.clone(),
            }
        }

        fn eq(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
            if a.shape != b.shape {
                panic!("Shape mismatch: {:?} vs {:?}", a.shape, b.shape);
            }

            let data: Vec<f64> = a
                .data
                .iter()
                .zip(&b.data)
                .map(|(x, y)| if (x - y).abs() < f64::EPSILON { 1.0 } else { 0.0 })
                .collect();

            MockTensor {
                data,
                shape: a.shape.clone(),
            }
        }

        // Simplified implementations for required methods
        fn sum(&self, x: &Self::Tensor, axis: Option<usize>) -> Self::Tensor {
            match axis {
                None => MockTensor::scalar(x.data.iter().sum()),
                Some(_) => unimplemented!("Axis-specific sum not implemented in mock"),
            }
        }

        fn mean(&self, x: &Self::Tensor, axis: Option<usize>) -> Self::Tensor {
            match axis {
                None => {
                    let mean = x.data.iter().sum::<f64>() / x.data.len() as f64;
                    MockTensor::scalar(mean)
                }
                Some(_) => unimplemented!("Axis-specific mean not implemented in mock"),
            }
        }

        fn max(&self, x: &Self::Tensor, axis: Option<usize>) -> Self::Tensor {
            match axis {
                None => MockTensor::scalar(x.data.iter().copied().fold(f64::NEG_INFINITY, f64::max)),
                Some(_) => unimplemented!("Axis-specific max not implemented in mock"),
            }
        }

        fn min(&self, x: &Self::Tensor, axis: Option<usize>) -> Self::Tensor {
            match axis {
                None => MockTensor::scalar(x.data.iter().copied().fold(f64::INFINITY, f64::min)),
                Some(_) => unimplemented!("Axis-specific min not implemented in mock"),
            }
        }

        fn reshape(&self, x: &Self::Tensor, shape: &[usize]) -> Self::Tensor {
            let new_size: usize = shape.iter().product();
            assert_eq!(
                x.data.len(),
                new_size,
                "Cannot reshape tensor of size {} to shape {:?} (size {})",
                x.data.len(),
                shape,
                new_size
            );

            MockTensor {
                data: x.data.clone(),
                shape: shape.to_vec(),
            }
        }

        fn broadcast(&self, _x: &Self::Tensor, _shape: &[usize]) -> Self::Tensor {
            unimplemented!("Broadcasting not implemented in mock")
        }

        fn squeeze(&self, x: &Self::Tensor, axis: Option<usize>) -> Self::Tensor {
            let mut new_shape = x.shape.clone();
            match axis {
                Some(ax) => {
                    if ax < new_shape.len() && new_shape[ax] == 1 {
                        new_shape.remove(ax);
                    }
                }
                None => new_shape.retain(|&dim| dim != 1),
            }

            MockTensor {
                data: x.data.clone(),
                shape: new_shape,
            }
        }

        fn unsqueeze(&self, x: &Self::Tensor, axis: usize) -> Self::Tensor {
            let mut new_shape = x.shape.clone();
            new_shape.insert(axis, 1);

            MockTensor {
                data: x.data.clone(),
                shape: new_shape,
            }
        }

        fn matmul(&self, _a: &Self::Tensor, _b: &Self::Tensor) -> Self::Tensor {
            unimplemented!("Matrix multiplication not implemented in mock")
        }

        fn transpose(&self, _x: &Self::Tensor) -> Self::Tensor {
            unimplemented!("Transpose not implemented in mock")
        }

        fn is_finite(&self, x: &Self::Tensor) -> bool {
            x.data.iter().all(|v| v.is_finite())
        }

        fn has_nan(&self, x: &Self::Tensor) -> bool {
            x.data.iter().any(|v| v.is_nan())
        }
    }

    // === TensorOps Tests ===

    #[test]
    fn test_tensor_ops_scalar_creation() {
        let scalar = MockTensor::scalar(5.0);
        assert!(scalar.is_scalar());
        assert_eq!(scalar.as_scalar(), 5.0);
        assert!(scalar.shape().is_empty());
    }

    #[test]
    fn test_tensor_ops_vector_creation() {
        let vector = MockTensor::from_data(&[1.0, 2.0, 3.0], &[3]);
        assert!(!vector.is_scalar());
        assert_eq!(vector.shape(), &[3]);
        assert_eq!(vector.to_vec(), vec![1.0, 2.0, 3.0]);
        assert_eq!(vector.numel(), 3);
    }

    #[test]
    fn test_tensor_ops_matrix_creation() {
        let matrix = MockTensor::from_data(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
        assert!(!matrix.is_scalar());
        assert_eq!(matrix.shape(), &[2, 2]);
        assert_eq!(matrix.to_vec(), vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(matrix.numel(), 4);
    }

    #[test]
    #[should_panic(expected = "Data length 3 doesn't match shape [2, 2] (expected 4)")]
    fn test_tensor_ops_invalid_shape() {
        MockTensor::from_data(&[1.0, 2.0, 3.0], &[2, 2]);
    }

    // === ComputeBackend Tests ===

    #[test]
    fn test_compute_backend_scalar_arithmetic() {
        let backend = MockBackend;
        let a = MockTensor::scalar(3.0);
        let b = MockTensor::scalar(2.0);

        let sum = backend.add(&a, &b);
        assert!(sum.is_scalar());
        assert_eq!(sum.as_scalar(), 5.0);

        let diff = backend.sub(&a, &b);
        assert_eq!(diff.as_scalar(), 1.0);

        let product = backend.mul(&a, &b);
        assert_eq!(product.as_scalar(), 6.0);

        let quotient = backend.div(&a, &b);
        assert_eq!(quotient.as_scalar(), 1.5);
    }

    #[test]
    fn test_compute_backend_vector_arithmetic() {
        let backend = MockBackend;
        let a = MockTensor::from_data(&[1.0, 2.0, 3.0], &[3]);
        let b = MockTensor::from_data(&[4.0, 5.0, 6.0], &[3]);

        let sum = backend.add(&a, &b);
        assert_eq!(sum.to_vec(), vec![5.0, 7.0, 9.0]);

        let product = backend.mul(&a, &b);
        assert_eq!(product.to_vec(), vec![4.0, 10.0, 18.0]);
    }

    #[test]
    fn test_compute_backend_transcendental() {
        let backend = MockBackend;
        let x = MockTensor::scalar(2.0);

        let exp_x = backend.exp(&x);
        assert!((exp_x.as_scalar() - 2.0_f64.exp()).abs() < 1e-10);

        let log_x = backend.log(&x);
        assert!((log_x.as_scalar() - 2.0_f64.ln()).abs() < 1e-10);

        let sqrt_x = backend.sqrt(&x);
        assert!((sqrt_x.as_scalar() - 2.0_f64.sqrt()).abs() < 1e-10);
    }

    #[test]
    fn test_compute_backend_comparisons() {
        let backend = MockBackend;
        let a = MockTensor::from_data(&[1.0, 3.0, 2.0], &[3]);
        let b = MockTensor::from_data(&[2.0, 2.0, 2.0], &[3]);

        let gt = backend.gt(&a, &b);
        assert_eq!(gt.to_vec(), vec![0.0, 1.0, 0.0]);

        let lt = backend.lt(&a, &b);
        assert_eq!(lt.to_vec(), vec![1.0, 0.0, 0.0]);

        let eq = backend.eq(&a, &b);
        assert_eq!(eq.to_vec(), vec![0.0, 0.0, 1.0]);
    }

    #[test]
    fn test_compute_backend_reductions() {
        let backend = MockBackend;
        let x = MockTensor::from_data(&[1.0, 2.0, 3.0, 4.0], &[4]);

        let sum = backend.sum(&x, None);
        assert!(sum.is_scalar());
        assert_eq!(sum.as_scalar(), 10.0);

        let mean = backend.mean(&x, None);
        assert_eq!(mean.as_scalar(), 2.5);

        let max = backend.max(&x, None);
        assert_eq!(max.as_scalar(), 4.0);

        let min = backend.min(&x, None);
        assert_eq!(min.as_scalar(), 1.0);
    }

    #[test]
    fn test_compute_backend_shape_ops() {
        let backend = MockBackend;
        let x = MockTensor::from_data(&[1.0, 2.0, 3.0, 4.0], &[4]);

        let reshaped = backend.reshape(&x, &[2, 2]);
        assert_eq!(reshaped.shape(), &[2, 2]);
        assert_eq!(reshaped.to_vec(), vec![1.0, 2.0, 3.0, 4.0]);

        let with_dims = MockTensor::from_data(&[1.0, 2.0], &[1, 2, 1]);
        let squeezed = backend.squeeze(&with_dims, None);
        assert_eq!(squeezed.shape(), &[2]);

        let unsqueezed = backend.unsqueeze(&x, 1);
        assert_eq!(unsqueezed.shape(), &[4, 1]);
    }

    #[test]
    fn test_compute_backend_utility() {
        let backend = MockBackend;
        let finite = MockTensor::from_data(&[1.0, 2.0, 3.0], &[3]);
        let with_nan = MockTensor::from_data(&[1.0, f64::NAN, 3.0], &[3]);
        let with_inf = MockTensor::from_data(&[1.0, f64::INFINITY, 3.0], &[3]);

        assert!(backend.is_finite(&finite));
        assert!(!backend.is_finite(&with_nan));
        assert!(!backend.is_finite(&with_inf));

        assert!(!backend.has_nan(&finite));
        assert!(backend.has_nan(&with_nan));
        assert!(!backend.has_nan(&with_inf));
    }

    // === Scalar Wrapper Tests ===

    #[test]
    fn test_scalar_wrapper_creation() {
        let scalar = Scalar::<MockBackend>::new(5.0);
        assert_eq!(scalar.value(), 5.0);
        assert!(scalar.as_tensor().is_scalar());
    }

    #[test]
    fn test_scalar_wrapper_conversions() {
        let value = 3.14;
        let scalar = Scalar::<MockBackend>::from(value);
        assert_eq!(scalar.value(), value);

        let tensor: MockTensor = scalar.into_tensor();
        assert!(tensor.is_scalar());
        assert_eq!(tensor.as_scalar(), value);
    }

    #[test]
    fn test_scalar_wrapper_display() {
        let scalar = Scalar::<MockBackend>::new(2.71);
        assert_eq!(format!("{}", scalar), "2.71");
        assert_eq!(format!("{:?}", scalar), "Scalar(2.71)");
    }

    // === IntoTensor Tests ===

    #[test]
    fn test_into_tensor_f64() {
        let value = 5.0;
        let tensor: MockTensor = <f64 as IntoTensor<MockBackend>>::into_tensor(value);
        assert!(tensor.is_scalar());
        assert_eq!(tensor.as_scalar(), value);
    }

    #[test]
    fn test_into_tensor_scalar() {
        let scalar = Scalar::<MockBackend>::new(3.0);
        let tensor: MockTensor = scalar.into_tensor();
        assert!(tensor.is_scalar());
        assert_eq!(tensor.as_scalar(), 3.0);
    }

    // Note: IntoTensor for tensors is not implemented to avoid orphan rule conflicts
    // Users should pass tensors directly instead of using IntoTensor

    // === Integration Tests ===

    #[test]
    fn test_unified_api_example() {
        let backend = MockBackend;

        // Function that accepts anything convertible to tensor
        fn compute_square<B: ComputeBackend>(backend: &B, x: impl IntoTensor<B>) -> B::Tensor {
            let x_tensor = x.into_tensor();
            backend.mul(&x_tensor, &x_tensor)
        }

        // Works with f64
        let result1 = compute_square(&backend, 3.0);
        assert_eq!(result1.as_scalar(), 9.0);

        // Works with Scalar wrapper
        let scalar = Scalar::<MockBackend>::new(4.0);
        let result2 = compute_square(&backend, scalar);
        assert_eq!(result2.as_scalar(), 16.0);

        // Works with direct tensor operations (no IntoTensor needed)
        let tensor = MockTensor::from_data(&[2.0, 3.0], &[2]);
        let result3 = backend.mul(&tensor, &tensor);
        assert_eq!(result3.to_vec(), vec![4.0, 9.0]);
    }

    #[test]
    fn test_scalar_tensor_equivalence() {
        let backend = MockBackend;

        // Operations should be equivalent whether using scalars or 1-element tensors
        let scalar_a = MockTensor::scalar(2.0);
        let scalar_b = MockTensor::scalar(3.0);
        let scalar_result = backend.add(&scalar_a, &scalar_b);

        let tensor_a = MockTensor::from_data(&[2.0], &[1]);
        let tensor_b = MockTensor::from_data(&[3.0], &[1]);
        let tensor_result = backend.add(&tensor_a, &tensor_b);

        assert_eq!(scalar_result.as_scalar(), 5.0);
        assert_eq!(tensor_result.to_vec(), vec![5.0]);
    }
}
