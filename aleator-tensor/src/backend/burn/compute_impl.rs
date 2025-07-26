//! `ComputeBackend` implementation for Burn
//!
//! This module provides the new unified backend implementation for Burn,
//! using only tensors internally with proper support for autodiff.

use super::tensor_wrapper::BurnTensor;
use crate::backend::{ComputeBackend, TensorOps};
use burn::prelude::*;
use std::fmt::{self, Debug};
use std::marker::PhantomData;

/// Burn computation backend.
///
/// This backend leverages Burn's tensor operations and autodiff capabilities
/// while conforming to our `ComputeBackend` trait.
#[derive(Clone)]
pub struct BurnBackend<B: Backend> {
    device: B::Device,
    _phantom: PhantomData<B>,
}

impl<B: Backend> BurnBackend<B> {
    /// Create a new Burn backend with the default device.
    pub fn new() -> Self {
        Self {
            device: B::Device::default(),
            _phantom: PhantomData,
        }
    }

    /// Create a new Burn backend with a specific device.
    pub fn with_device(device: B::Device) -> Self {
        Self {
            device,
            _phantom: PhantomData,
        }
    }

    /// Get the device used by this backend.
    pub fn device(&self) -> &B::Device {
        &self.device
    }
}

impl<B: Backend> Default for BurnBackend<B> {
    fn default() -> Self {
        Self::new()
    }
}

impl<B: Backend> Debug for BurnBackend<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BurnBackend<{}>", std::any::type_name::<B>())
    }
}

impl<B: Backend> ComputeBackend for BurnBackend<B>
where
    B::FloatElem: crate::backend::float_type::AleatorFloat,
{
    type Tensor = BurnTensor<B>;
    type Scalar = B::FloatElem; // Use the backend's float element type

    // === Arithmetic Operations ===

    fn add(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        apply_elementwise_binary(a, b, |a_burn, b_burn| a_burn + b_burn)
    }

    fn sub(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        apply_elementwise_binary(a, b, |a_burn, b_burn| a_burn - b_burn)
    }

    fn mul(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        apply_elementwise_binary(a, b, |a_burn, b_burn| a_burn * b_burn)
    }

    fn div(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        apply_elementwise_binary(a, b, |a_burn, b_burn| a_burn / b_burn)
    }

    fn neg(&self, x: &Self::Tensor) -> Self::Tensor {
        let result = x.tensor.clone().neg();
        BurnTensor::new(result, x.shape.clone())
    }

    // === Mathematical Functions ===

    fn exp(&self, x: &Self::Tensor) -> Self::Tensor {
        let result = x.tensor.clone().exp();
        BurnTensor::new(result, x.shape.clone())
    }

    fn log(&self, x: &Self::Tensor) -> Self::Tensor {
        let result = x.tensor.clone().log();
        BurnTensor::new(result, x.shape.clone())
    }

    fn sqrt(&self, x: &Self::Tensor) -> Self::Tensor {
        let result = x.tensor.clone().sqrt();
        BurnTensor::new(result, x.shape.clone())
    }

    fn pow(&self, base: &Self::Tensor, exp: &Self::Tensor) -> Self::Tensor {
        apply_elementwise_binary(base, exp, |b, e| b.powf_scalar(e.mean().into_scalar()))
    }

    fn abs(&self, x: &Self::Tensor) -> Self::Tensor {
        let result = x.tensor.clone().abs();
        BurnTensor::new(result, x.shape.clone())
    }

    fn sin(&self, x: &Self::Tensor) -> Self::Tensor {
        let result = x.tensor.clone().sin();
        BurnTensor::new(result, x.shape.clone())
    }

    fn cos(&self, x: &Self::Tensor) -> Self::Tensor {
        let result = x.tensor.clone().cos();
        BurnTensor::new(result, x.shape.clone())
    }

    // === Comparison Operations ===

    fn gt(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        apply_comparison_binary(a, b, Tensor::greater)
    }

    fn lt(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        apply_comparison_binary(a, b, Tensor::lower)
    }

    fn eq(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        apply_comparison_binary(a, b, Tensor::equal)
    }

    // === Reduction Operations ===

    fn sum(&self, x: &Self::Tensor, axis: Option<usize>) -> Self::Tensor {
        match axis {
            None => {
                // Sum all elements to scalar
                let sum = x.tensor.clone().sum();
                BurnTensor::new(sum.reshape([1]), vec![])
            }
            Some(_axis) => {
                // For now, flatten and sum (proper axis reduction needs rank-specific tensors)
                let sum = x.tensor.clone().sum();
                BurnTensor::new(sum.reshape([1]), vec![])
            }
        }
    }

    fn mean(&self, x: &Self::Tensor, axis: Option<usize>) -> Self::Tensor {
        match axis {
            None => {
                // Mean of all elements
                let mean = x.tensor.clone().mean();
                BurnTensor::new(mean.reshape([1]), vec![])
            }
            Some(_axis) => {
                // For now, flatten and mean
                let mean = x.tensor.clone().mean();
                BurnTensor::new(mean.reshape([1]), vec![])
            }
        }
    }

    fn max(&self, x: &Self::Tensor, axis: Option<usize>) -> Self::Tensor {
        match axis {
            None => {
                // Max of all elements
                let max = x.tensor.clone().max();
                BurnTensor::new(max.reshape([1]), vec![])
            }
            Some(_axis) => {
                // For now, flatten and max
                let max = x.tensor.clone().max();
                BurnTensor::new(max.reshape([1]), vec![])
            }
        }
    }

    fn min(&self, x: &Self::Tensor, axis: Option<usize>) -> Self::Tensor {
        match axis {
            None => {
                // Min of all elements
                let min = x.tensor.clone().min();
                BurnTensor::new(min.reshape([1]), vec![])
            }
            Some(_axis) => {
                // For now, flatten and min
                let min = x.tensor.clone().min();
                BurnTensor::new(min.reshape([1]), vec![])
            }
        }
    }

    // === Shape Operations ===

    fn reshape(&self, x: &Self::Tensor, shape: &[usize]) -> Self::Tensor {
        let new_size: usize = if shape.is_empty() { 1 } else { shape.iter().product() };
        assert_eq!(
            x.tensor.dims()[0],
            new_size,
            "Cannot reshape tensor with {} elements to shape {:?}",
            x.tensor.dims()[0],
            shape
        );

        BurnTensor::new(x.tensor.clone(), shape.to_vec())
    }

    fn broadcast(&self, x: &Self::Tensor, shape: &[usize]) -> Self::Tensor {
        if x.shape == shape {
            return x.clone();
        }

        // Handle scalar broadcasting
        if x.is_scalar() {
            let size = if shape.is_empty() { 1 } else { shape.iter().product() };
            let expanded = x.tensor.clone().repeat(&[size]);
            return BurnTensor::new(expanded, shape.to_vec());
        }

        // For now, simple broadcasting
        x.clone() // TODO: Implement proper broadcasting
    }

    fn squeeze(&self, x: &Self::Tensor, axis: Option<usize>) -> Self::Tensor {
        match axis {
            None => {
                let new_shape: Vec<usize> = x.shape.iter().filter(|&&dim| dim != 1).copied().collect();
                self.reshape(x, &new_shape)
            }
            Some(axis) => {
                if axis < x.shape.len() && x.shape[axis] == 1 {
                    let mut new_shape = x.shape.clone();
                    new_shape.remove(axis);
                    self.reshape(x, &new_shape)
                } else {
                    x.clone()
                }
            }
        }
    }

    fn unsqueeze(&self, x: &Self::Tensor, axis: usize) -> Self::Tensor {
        let mut new_shape = x.shape.clone();
        new_shape.insert(axis, 1);
        self.reshape(x, &new_shape)
    }

    // === Linear Algebra ===

    fn matmul(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        assert_eq!(a.shape.len(), 2, "matmul requires 2D tensors");
        assert_eq!(b.shape.len(), 2, "matmul requires 2D tensors");

        let a_2d: Tensor<B, 2> = a.to_burn_tensor();
        let b_2d: Tensor<B, 2> = b.to_burn_tensor();
        let result = a_2d.matmul(b_2d);

        BurnTensor::from_burn_tensor(result)
    }

    fn transpose(&self, x: &Self::Tensor) -> Self::Tensor {
        assert!(x.shape.len() >= 2, "transpose requires at least 2D tensor");

        if x.shape.len() == 2 {
            let x_2d: Tensor<B, 2> = x.to_burn_tensor();
            let result = x_2d.transpose();
            BurnTensor::from_burn_tensor(result)
        } else {
            // For higher dimensions, swap last two axes
            x.clone() // TODO: Implement for higher dimensions
        }
    }

    fn cholesky(&self, x: &Self::Tensor) -> Self::Tensor {
        // Burn doesn't have built-in Cholesky yet
        // For now, return identity-like transformation
        x.clone() // TODO: Implement proper Cholesky
    }

    // === Creation Functions ===

    fn create_from_slice(&self, data: &[Self::Scalar], shape: &[usize]) -> Self::Tensor {
        Self::Tensor::from_data(data, shape)
    }

    // === Utility Functions ===

    fn is_finite(&self, x: &Self::Tensor) -> bool {
        // Check if all elements are finite
        let is_nan = x.tensor.clone().is_nan();
        let is_inf = x.tensor.clone().equal(x.tensor.clone().add_scalar(f32::INFINITY));

        // If any element is NaN or Inf, tensor is not finite
        let has_nan = is_nan.any();
        let has_inf = is_inf.any();

        // Extract boolean values as data
        // We check if any value is true by looking at the data
        let has_nan_data = has_nan.into_data();
        let has_inf_data = has_inf.into_data();

        // Convert to slice and check if any value is true (non-zero)
        let has_nan_slice = has_nan_data.as_slice::<bool>().unwrap_or(&[false]);
        let has_inf_slice = has_inf_data.as_slice::<bool>().unwrap_or(&[false]);

        !has_nan_slice[0] && !has_inf_slice[0]
    }

    fn has_nan(&self, x: &Self::Tensor) -> bool {
        let has_nan = x.tensor.clone().is_nan().any();
        // Extract boolean value as data
        let has_nan_data = has_nan.into_data();
        let has_nan_slice = has_nan_data.as_slice::<bool>().unwrap_or(&[false]);
        has_nan_slice[0]
    }
}

// === Helper Functions ===

/// Apply a binary operation element-wise with broadcasting.
fn apply_elementwise_binary<B, F>(a: &BurnTensor<B>, b: &BurnTensor<B>, op: F) -> BurnTensor<B>
where
    B: Backend,
    B::FloatElem: crate::backend::float_type::AleatorFloat,
    F: FnOnce(Tensor<B, 1>, Tensor<B, 1>) -> Tensor<B, 1>,
{
    // Determine broadcast shape
    let result_shape = broadcast_shapes(&a.shape, &b.shape);

    // Broadcast inputs if needed
    let a_broadcast = if a.shape == result_shape {
        a.tensor.clone()
    } else if a.is_scalar() {
        a.tensor.clone().repeat(&[result_shape.iter().product()])
    } else {
        a.tensor.clone() // TODO: Proper broadcasting
    };

    let b_broadcast = if b.shape == result_shape {
        b.tensor.clone()
    } else if b.is_scalar() {
        b.tensor.clone().repeat(&[result_shape.iter().product()])
    } else {
        b.tensor.clone() // TODO: Proper broadcasting
    };

    let result = op(a_broadcast, b_broadcast);
    BurnTensor::new(result, result_shape)
}

/// Apply a comparison operation element-wise.
fn apply_comparison_binary<B, F>(a: &BurnTensor<B>, b: &BurnTensor<B>, op: F) -> BurnTensor<B>
where
    B: Backend,
    F: FnOnce(Tensor<B, 1>, Tensor<B, 1>) -> Tensor<B, 1, Bool>,
{
    let result_shape = broadcast_shapes(&a.shape, &b.shape);

    // Apply comparison
    let bool_result = op(a.tensor.clone(), b.tensor.clone());

    // Convert bool tensor to float (1.0 for true, 0.0 for false)
    let float_result = bool_result.float();

    BurnTensor::new(float_result, result_shape)
}

/// Compute broadcast shape.
fn broadcast_shapes(a: &[usize], b: &[usize]) -> Vec<usize> {
    use std::cmp::max;

    if a.is_empty() {
        return b.to_vec();
    }
    if b.is_empty() {
        return a.to_vec();
    }

    let mut result = vec![];
    let a_rev: Vec<_> = a.iter().rev().copied().collect();
    let b_rev: Vec<_> = b.iter().rev().copied().collect();

    for i in 0..max(a_rev.len(), b_rev.len()) {
        let a_dim = a_rev.get(i).copied().unwrap_or(1);
        let b_dim = b_rev.get(i).copied().unwrap_or(1);

        if a_dim == b_dim {
            result.push(a_dim);
        } else if a_dim == 1 {
            result.push(b_dim);
        } else if b_dim == 1 {
            result.push(a_dim);
        } else {
            // Incompatible dimensions for broadcasting - this is a programming error
            #[allow(clippy::panic)]
            {
                panic!("Cannot broadcast shapes {a:?} and {b:?}");
            }
        }
    }

    result.reverse();
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::NdArray;

    type TestBackend = NdArray<f64>;

    #[test]
    fn test_arithmetic_operations() {
        let backend = BurnBackend::<TestBackend>::new();

        let a = backend.scalar(2.0);
        let b = backend.scalar(3.0);

        let sum = backend.add(&a, &b);
        assert!((sum.as_scalar() - 5.0).abs() < 1e-5);

        let diff = backend.sub(&a, &b);
        assert!((diff.as_scalar() - (-1.0)).abs() < 1e-5);

        let prod = backend.mul(&a, &b);
        assert!((prod.as_scalar() - 6.0).abs() < 1e-5);

        let quot = backend.div(&b, &a);
        assert!((quot.as_scalar() - 1.5).abs() < 1e-5);

        let neg = backend.neg(&a);
        assert!((neg.as_scalar() - (-2.0)).abs() < 1e-5);
    }

    #[test]
    fn test_mathematical_functions() {
        let backend = BurnBackend::<TestBackend>::new();

        let x = backend.scalar(2.0);

        let exp_x = backend.exp(&x);
        assert!((exp_x.as_scalar() - 2.0_f64.exp()).abs() < 1e-4);

        let log_x = backend.log(&x);
        assert!((log_x.as_scalar() - 2.0_f64.ln()).abs() < 1e-4);

        let sqrt_x = backend.sqrt(&x);
        assert!((sqrt_x.as_scalar() - 2.0_f64.sqrt()).abs() < 1e-4);
    }

    #[test]
    fn test_comparison_operations() {
        let backend = BurnBackend::<TestBackend>::new();

        let a = backend.scalar(2.0);
        let b = backend.scalar(3.0);

        let gt = backend.gt(&b, &a);
        assert!((gt.as_scalar() - 1.0).abs() < 1e-5);

        let lt = backend.lt(&a, &b);
        assert!((lt.as_scalar() - 1.0).abs() < 1e-5);

        let eq = backend.eq(&a, &a);
        assert!((eq.as_scalar() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_reduction_operations() {
        let backend = BurnBackend::<TestBackend>::new();

        let data = vec![1.0, 2.0, 3.0, 4.0];
        let tensor = backend.create_from_slice(&data, &[4]);

        let sum = backend.sum(&tensor, None);
        assert!(sum.is_scalar());
        assert!((sum.as_scalar() - 10.0).abs() < 1e-5);

        let mean = backend.mean(&tensor, None);
        assert!(mean.is_scalar());
        assert!((mean.as_scalar() - 2.5).abs() < 1e-5);

        let max = backend.max(&tensor, None);
        assert!((max.as_scalar() - 4.0).abs() < 1e-5);

        let min = backend.min(&tensor, None);
        assert!((min.as_scalar() - 1.0).abs() < 1e-5);
    }
}
