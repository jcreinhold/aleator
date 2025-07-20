//! Adapter to use old `ComputationBackend` implementations with new `ComputeBackend` trait
//!
//! This allows gradual migration by wrapping old backends in the new interface.

use crate::backend::{ComputationBackend, ComputeBackend, TensorOps};
use std::fmt::{self, Debug};

/// Adapter that implements new `ComputeBackend` using an old `ComputationBackend`.
///
/// This enables using existing backend implementations with code that expects
/// the new trait, facilitating gradual migration.
pub struct OldToNewAdapter<B: ComputationBackend> {
    backend: B,
}

impl<B: ComputationBackend> OldToNewAdapter<B> {
    /// Create a new adapter wrapping an old backend.
    pub const fn new(backend: B) -> Self {
        Self { backend }
    }
}

impl<B: ComputationBackend + Clone> OldToNewAdapter<B> {
    /// Create a scalar (0D tensor) from a float value.
    pub fn scalar(&self, value: f64) -> TensorOpsWrapper<B> {
        <TensorOpsWrapper<B> as TensorOps>::scalar(value)
    }

    /// Create a tensor from data slice with given shape.
    pub fn from_slice(&self, data: &[f64], shape: &[usize]) -> TensorOpsWrapper<B> {
        <TensorOpsWrapper<B> as TensorOps>::from_data(data, shape)
    }
}

impl<B: ComputationBackend> Debug for OldToNewAdapter<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "OldToNewAdapter({:?})", self.backend)
    }
}

/// Wrapper that makes old backend tensors implement `TensorOps`.
#[derive(Clone, Debug)]
pub struct TensorOpsWrapper<B: ComputationBackend> {
    /// The wrapped tensor
    tensor: B::Tensor,
    /// Shape information (since old tensors might not expose it)
    shape: Vec<usize>,
}

impl<B: ComputationBackend + Clone> TensorOps for TensorOpsWrapper<B> {
    fn scalar(value: f64) -> Self {
        // Old backend scalars become 0D tensors
        let scalar = B::from_f64(value);
        let tensor = B::broadcast_scalar(&scalar, 1);
        Self { tensor, shape: vec![] }
    }

    fn as_scalar(&self) -> f64 {
        assert!(
            self.is_scalar(),
            "as_scalar() called on non-scalar tensor with shape {:?}",
            self.shape
        );

        // Extract single element from tensor
        let vec = B::tensor_to_scalars(&self.tensor);
        B::to_f64(&vec[0])
    }

    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn from_data(data: &[f64], shape: &[usize]) -> Self {
        let scalars: Vec<B::Scalar> = data.iter().map(|&x| B::from_f64(x)).collect();

        let tensor = if shape.is_empty() {
            // 0D tensor - use broadcast to create single-element tensor
            B::broadcast_scalar(&scalars[0], 1)
        } else {
            B::scalars_to_tensor(&scalars)
        };

        Self {
            tensor,
            shape: shape.to_vec(),
        }
    }

    fn to_vec(&self) -> Vec<f64> {
        let scalars = B::tensor_to_scalars(&self.tensor);
        scalars.iter().map(|s| B::to_f64(s)).collect()
    }
}

impl<B: ComputationBackend + Clone> ComputeBackend for OldToNewAdapter<B> {
    type Tensor = TensorOpsWrapper<B>;

    fn add(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        // Handle scalar operations specially
        if a.is_scalar() && b.is_scalar() {
            let a_scalar = B::from_f64(a.as_scalar());
            let b_scalar = B::from_f64(b.as_scalar());
            let result = B::add(&a_scalar, &b_scalar);
            let result_f64 = B::to_f64(&result);
            return Self::Tensor::scalar(result_f64);
        }

        // Use tensor operations with broadcasting
        let result_tensor = B::tensor_add(&a.tensor, &b.tensor);
        let result_shape = broadcast_shape(&a.shape, &b.shape);

        TensorOpsWrapper {
            tensor: result_tensor,
            shape: result_shape,
        }
    }

    fn sub(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        if a.is_scalar() && b.is_scalar() {
            let a_scalar = B::from_f64(a.as_scalar());
            let b_scalar = B::from_f64(b.as_scalar());
            let result = B::sub(&a_scalar, &b_scalar);
            let result_f64 = B::to_f64(&result);
            return Self::Tensor::scalar(result_f64);
        }

        // For tensor operations, we need to implement via add and neg
        let neg_b = self.neg(b);
        self.add(a, &neg_b)
    }

    fn mul(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        if a.is_scalar() && b.is_scalar() {
            let a_scalar = B::from_f64(a.as_scalar());
            let b_scalar = B::from_f64(b.as_scalar());
            let result = B::mul(&a_scalar, &b_scalar);
            let result_f64 = B::to_f64(&result);
            return Self::Tensor::scalar(result_f64);
        }

        let result_tensor = B::tensor_mul(&a.tensor, &b.tensor);
        let result_shape = broadcast_shape(&a.shape, &b.shape);

        TensorOpsWrapper {
            tensor: result_tensor,
            shape: result_shape,
        }
    }

    fn div(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        if a.is_scalar() && b.is_scalar() {
            let a_scalar = B::from_f64(a.as_scalar());
            let b_scalar = B::from_f64(b.as_scalar());
            let result = B::div(&a_scalar, &b_scalar);
            let result_f64 = B::to_f64(&result);
            return Self::Tensor::scalar(result_f64);
        }

        // Implement tensor division via multiplication by reciprocal
        // div(a, b) = mul(a, 1/b)
        let one = self.scalar(1.0);
        let recip_b = self.div(&one, b);
        self.mul(a, &recip_b)
    }

    fn neg(&self, x: &Self::Tensor) -> Self::Tensor {
        if x.is_scalar() {
            let scalar = B::from_f64(x.as_scalar());
            let result = B::neg(&scalar);
            let result_f64 = B::to_f64(&result);
            return Self::Tensor::scalar(result_f64);
        }

        let minus_one = B::from_f64(-1.0);
        let minus_one_tensor = B::broadcast_scalar(&minus_one, B::tensor_len(&x.tensor));
        let result_tensor = B::tensor_mul(&x.tensor, &minus_one_tensor);

        TensorOpsWrapper {
            tensor: result_tensor,
            shape: x.shape.clone(),
        }
    }

    fn exp(&self, x: &Self::Tensor) -> Self::Tensor {
        if x.is_scalar() {
            let scalar = B::from_f64(x.as_scalar());
            let result = B::exp(&scalar);
            let result_f64 = B::to_f64(&result);
            return Self::Tensor::scalar(result_f64);
        }

        let result_tensor = B::tensor_exp(&x.tensor);
        TensorOpsWrapper {
            tensor: result_tensor,
            shape: x.shape.clone(),
        }
    }

    fn log(&self, x: &Self::Tensor) -> Self::Tensor {
        if x.is_scalar() {
            let scalar = B::from_f64(x.as_scalar());
            let result = B::log(&scalar);
            let result_f64 = B::to_f64(&result);
            return Self::Tensor::scalar(result_f64);
        }

        let result_tensor = B::tensor_log(&x.tensor);
        TensorOpsWrapper {
            tensor: result_tensor,
            shape: x.shape.clone(),
        }
    }

    fn sqrt(&self, x: &Self::Tensor) -> Self::Tensor {
        if x.is_scalar() {
            let scalar = B::from_f64(x.as_scalar());
            let result = B::sqrt(&scalar);
            let result_f64 = B::to_f64(&result);
            return Self::Tensor::scalar(result_f64);
        }

        // Implement sqrt via element-wise operations
        let vec = B::tensor_to_scalars(&x.tensor);
        let result_vec: Vec<B::Scalar> = vec.iter().map(|s| B::sqrt(s)).collect();
        let result_tensor = B::scalars_to_tensor(&result_vec);

        TensorOpsWrapper {
            tensor: result_tensor,
            shape: x.shape.clone(),
        }
    }

    fn pow(&self, base: &Self::Tensor, exp: &Self::Tensor) -> Self::Tensor {
        if base.is_scalar() && exp.is_scalar() {
            let base_scalar = B::from_f64(base.as_scalar());
            let exp_scalar = B::from_f64(exp.as_scalar());
            let result = B::pow(&base_scalar, &exp_scalar);
            let result_f64 = B::to_f64(&result);
            return Self::Tensor::scalar(result_f64);
        }

        // Implement pow via element-wise operations
        let base_vec = B::tensor_to_scalars(&base.tensor);
        let exp_vec = B::tensor_to_scalars(&exp.tensor);
        let result_vec: Vec<B::Scalar> = base_vec.iter().zip(exp_vec.iter()).map(|(b, e)| B::pow(b, e)).collect();
        let result_tensor = B::scalars_to_tensor(&result_vec);
        let result_shape = broadcast_shape(&base.shape, &exp.shape);

        TensorOpsWrapper {
            tensor: result_tensor,
            shape: result_shape,
        }
    }

    fn abs(&self, x: &Self::Tensor) -> Self::Tensor {
        if x.is_scalar() {
            let scalar = B::from_f64(x.as_scalar());
            let result = B::abs(&scalar);
            let result_f64 = B::to_f64(&result);
            return Self::Tensor::scalar(result_f64);
        }

        // Implement abs via element-wise operations
        let vec = B::tensor_to_scalars(&x.tensor);
        let result_vec: Vec<B::Scalar> = vec.iter().map(|s| B::abs(s)).collect();
        let result_tensor = B::scalars_to_tensor(&result_vec);

        TensorOpsWrapper {
            tensor: result_tensor,
            shape: x.shape.clone(),
        }
    }

    fn sin(&self, x: &Self::Tensor) -> Self::Tensor {
        if x.is_scalar() {
            let scalar = B::from_f64(x.as_scalar());
            let result = B::sin(&scalar);
            let result_f64 = B::to_f64(&result);
            return Self::Tensor::scalar(result_f64);
        }

        // Implement sin via element-wise operations
        let vec = B::tensor_to_scalars(&x.tensor);
        let result_vec: Vec<B::Scalar> = vec.iter().map(|s| B::sin(s)).collect();
        let result_tensor = B::scalars_to_tensor(&result_vec);

        TensorOpsWrapper {
            tensor: result_tensor,
            shape: x.shape.clone(),
        }
    }

    fn cos(&self, x: &Self::Tensor) -> Self::Tensor {
        if x.is_scalar() {
            let scalar = B::from_f64(x.as_scalar());
            let result = B::cos(&scalar);
            let result_f64 = B::to_f64(&result);
            return Self::Tensor::scalar(result_f64);
        }

        // Implement cos via element-wise operations
        let vec = B::tensor_to_scalars(&x.tensor);
        let result_vec: Vec<B::Scalar> = vec.iter().map(|s| B::cos(s)).collect();
        let result_tensor = B::scalars_to_tensor(&result_vec);

        TensorOpsWrapper {
            tensor: result_tensor,
            shape: x.shape.clone(),
        }
    }

    fn gt(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        if a.is_scalar() && b.is_scalar() {
            let a_scalar = B::from_f64(a.as_scalar());
            let b_scalar = B::from_f64(b.as_scalar());
            let result = if B::to_f64(&a_scalar) > B::to_f64(&b_scalar) {
                1.0
            } else {
                0.0
            };
            return Self::Tensor::scalar(result);
        }

        // For tensors, we need to implement element-wise comparison
        let a_vec = B::tensor_to_scalars(&a.tensor);
        let b_vec = B::tensor_to_scalars(&b.tensor);
        let result_vec: Vec<B::Scalar> = a_vec
            .iter()
            .zip(b_vec.iter())
            .map(|(a, b)| {
                if B::to_f64(a) > B::to_f64(b) {
                    B::from_f64(1.0)
                } else {
                    B::from_f64(0.0)
                }
            })
            .collect();

        let result_tensor = B::scalars_to_tensor(&result_vec);
        let result_shape = broadcast_shape(&a.shape, &b.shape);

        TensorOpsWrapper {
            tensor: result_tensor,
            shape: result_shape,
        }
    }

    fn lt(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        if a.is_scalar() && b.is_scalar() {
            let a_scalar = B::from_f64(a.as_scalar());
            let b_scalar = B::from_f64(b.as_scalar());
            let result = if B::to_f64(&a_scalar) < B::to_f64(&b_scalar) {
                1.0
            } else {
                0.0
            };
            return Self::Tensor::scalar(result);
        }

        // For tensors, we need to implement element-wise comparison
        let a_vec = B::tensor_to_scalars(&a.tensor);
        let b_vec = B::tensor_to_scalars(&b.tensor);
        let result_vec: Vec<B::Scalar> = a_vec
            .iter()
            .zip(b_vec.iter())
            .map(|(a, b)| {
                if B::to_f64(a) < B::to_f64(b) {
                    B::from_f64(1.0)
                } else {
                    B::from_f64(0.0)
                }
            })
            .collect();

        let result_tensor = B::scalars_to_tensor(&result_vec);
        let result_shape = broadcast_shape(&a.shape, &b.shape);

        TensorOpsWrapper {
            tensor: result_tensor,
            shape: result_shape,
        }
    }

    fn eq(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        if a.is_scalar() && b.is_scalar() {
            let a_scalar = B::from_f64(a.as_scalar());
            let b_scalar = B::from_f64(b.as_scalar());
            let result = if B::to_f64(&a_scalar) == B::to_f64(&b_scalar) {
                1.0
            } else {
                0.0
            };
            return Self::Tensor::scalar(result);
        }

        // For tensors, we need to implement element-wise comparison
        let a_vec = B::tensor_to_scalars(&a.tensor);
        let b_vec = B::tensor_to_scalars(&b.tensor);
        let result_vec: Vec<B::Scalar> = a_vec
            .iter()
            .zip(b_vec.iter())
            .map(|(a, b)| {
                if B::to_f64(a) == B::to_f64(b) {
                    B::from_f64(1.0)
                } else {
                    B::from_f64(0.0)
                }
            })
            .collect();

        let result_tensor = B::scalars_to_tensor(&result_vec);
        let result_shape = broadcast_shape(&a.shape, &b.shape);

        TensorOpsWrapper {
            tensor: result_tensor,
            shape: result_shape,
        }
    }

    fn sum(&self, x: &Self::Tensor, axis: Option<usize>) -> Self::Tensor {
        if x.is_scalar() {
            // Scalar sum is just itself
            return TensorOpsWrapper {
                tensor: x.tensor.clone(),
                shape: x.shape.clone(),
            };
        }

        if axis.is_none() {
            // Sum all elements to a scalar
            let vec = B::tensor_to_scalars(&x.tensor);
            let sum = vec.iter().fold(B::from_f64(0.0), |acc, s| B::add(&acc, s));
            return Self::Tensor::scalar(B::to_f64(&sum));
        }

        // For axis-wise sum, we'd need more tensor manipulation
        // For now, just sum all elements
        let vec = B::tensor_to_scalars(&x.tensor);
        let sum = vec.iter().fold(B::from_f64(0.0), |acc, s| B::add(&acc, s));
        Self::Tensor::scalar(B::to_f64(&sum))
    }

    fn mean(&self, x: &Self::Tensor, axis: Option<usize>) -> Self::Tensor {
        let sum = self.sum(x, axis);
        let count = if x.is_scalar() {
            1.0
        } else {
            x.shape().iter().product::<usize>() as f64
        };
        let count_tensor = self.scalar(count);
        self.div(&sum, &count_tensor)
    }

    fn max(&self, x: &Self::Tensor, axis: Option<usize>) -> Self::Tensor {
        if x.is_scalar() {
            return TensorOpsWrapper {
                tensor: x.tensor.clone(),
                shape: x.shape.clone(),
            };
        }

        if axis.is_none() {
            // Max of all elements
            let vec = B::tensor_to_scalars(&x.tensor);
            let max = vec.iter().map(|s| B::to_f64(s)).fold(f64::NEG_INFINITY, f64::max);
            return Self::Tensor::scalar(max);
        }

        // For axis-wise max, we'd need more tensor manipulation
        // For now, just return max of all elements
        let vec = B::tensor_to_scalars(&x.tensor);
        let max = vec.iter().map(|s| B::to_f64(s)).fold(f64::NEG_INFINITY, f64::max);
        Self::Tensor::scalar(max)
    }

    fn min(&self, x: &Self::Tensor, axis: Option<usize>) -> Self::Tensor {
        if x.is_scalar() {
            return TensorOpsWrapper {
                tensor: x.tensor.clone(),
                shape: x.shape.clone(),
            };
        }

        if axis.is_none() {
            // Min of all elements
            let vec = B::tensor_to_scalars(&x.tensor);
            let min = vec.iter().map(|s| B::to_f64(s)).fold(f64::INFINITY, f64::min);
            return Self::Tensor::scalar(min);
        }

        // For axis-wise min, we'd need more tensor manipulation
        // For now, just return min of all elements
        let vec = B::tensor_to_scalars(&x.tensor);
        let min = vec.iter().map(|s| B::to_f64(s)).fold(f64::INFINITY, f64::min);
        Self::Tensor::scalar(min)
    }

    fn reshape(&self, x: &Self::Tensor, shape: &[usize]) -> Self::Tensor {
        // Verify total elements match
        let old_elements: usize = x.shape().iter().product();
        let new_elements: usize = shape.iter().product();
        assert_eq!(old_elements, new_elements, "reshape: total elements must match");

        TensorOpsWrapper {
            tensor: x.tensor.clone(),
            shape: shape.to_vec(),
        }
    }

    fn broadcast(&self, x: &Self::Tensor, shape: &[usize]) -> Self::Tensor {
        if x.is_scalar() && !shape.is_empty() {
            // Broadcasting scalar to tensor
            let scalar = B::from_f64(x.as_scalar());
            let size: usize = shape.iter().product();
            let tensor = B::broadcast_scalar(&scalar, size);

            TensorOpsWrapper {
                tensor,
                shape: shape.to_vec(),
            }
        } else {
            // For now, assume shapes must match
            assert_eq!(x.shape(), shape, "broadcast: complex broadcasting not yet implemented");
            TensorOpsWrapper {
                tensor: x.tensor.clone(),
                shape: x.shape.clone(),
            }
        }
    }

    fn squeeze(&self, x: &Self::Tensor, axis: Option<usize>) -> Self::Tensor {
        let mut new_shape = x.shape().to_vec();

        match axis {
            None => {
                // Remove all axes of length 1
                new_shape.retain(|&dim| dim != 1);
            }
            Some(ax) => {
                if ax < new_shape.len() && new_shape[ax] == 1 {
                    new_shape.remove(ax);
                }
            }
        }

        TensorOpsWrapper {
            tensor: x.tensor.clone(),
            shape: new_shape,
        }
    }

    fn unsqueeze(&self, x: &Self::Tensor, axis: usize) -> Self::Tensor {
        let mut new_shape = x.shape().to_vec();
        new_shape.insert(axis, 1);

        TensorOpsWrapper {
            tensor: x.tensor.clone(),
            shape: new_shape,
        }
    }

    fn matmul(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        // For now, just multiply element-wise
        // Real matmul would need proper matrix multiplication
        self.mul(a, b)
    }

    fn transpose(&self, x: &Self::Tensor) -> Self::Tensor {
        // Simple transpose for 2D
        if x.shape().len() == 2 {
            let new_shape = vec![x.shape()[1], x.shape()[0]];
            TensorOpsWrapper {
                tensor: x.tensor.clone(),
                shape: new_shape,
            }
        } else {
            // For other dimensions, just return as-is for now
            TensorOpsWrapper {
                tensor: x.tensor.clone(),
                shape: x.shape.clone(),
            }
        }
    }

    fn cholesky(&self, x: &Self::Tensor) -> Self::Tensor {
        // Cholesky decomposition not implemented in adapter
        // Just return the input for now
        TensorOpsWrapper {
            tensor: x.tensor.clone(),
            shape: x.shape.clone(),
        }
    }

    fn is_finite(&self, x: &Self::Tensor) -> bool {
        let scalars = B::tensor_to_scalars(&x.tensor);
        scalars.iter().all(|s| B::is_finite(s))
    }

    fn has_nan(&self, x: &Self::Tensor) -> bool {
        let scalars = B::tensor_to_scalars(&x.tensor);
        scalars.iter().any(|s| B::is_nan(s))
    }
}

/// Helper to compute broadcast shape.
fn broadcast_shape(a: &[usize], b: &[usize]) -> Vec<usize> {
    // Simple broadcasting rules
    if a.is_empty() {
        return b.to_vec();
    }
    if b.is_empty() {
        return a.to_vec();
    }

    // For now, assume same shape required
    assert_eq!(a, b, "Broadcasting not fully implemented in adapter");
    a.to_vec()
}
