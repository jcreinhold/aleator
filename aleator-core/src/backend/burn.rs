//! Burn backend implementation for Aleator
//!
//! This module provides automatic differentiation capabilities through the Burn deep learning framework.
//! It extends Aleator's `ComputationBackend` trait system to support gradient computation
//! for advanced inference algorithms like HMC and NUTS.

#![allow(clippy::arithmetic_side_effects)] // Tensor operations involve arithmetic
#![allow(clippy::indexing_slicing)] // Tensor indexing is bounds-checked elsewhere
#![allow(clippy::use_self)] // BurnScalar is clearer than Self in many contexts
#![allow(clippy::needless_range_loop)] // Explicit index loops are clearer for tensor ops
#![allow(clippy::missing_const_for_fn)] // Many functions cannot be const due to generics
#![allow(clippy::needless_pass_by_value)] // API consistency is more important
#![allow(clippy::cast_precision_loss)] // Precision loss is expected in numeric computations
#![allow(clippy::panic)] // Panics for unsupported operations are expected
#![allow(clippy::many_single_char_names)] // Many single-character names are used for tensor indices

//!
//! ## Design Philosophy
//!
//! This implementation follows the "Simple Made Easy" principle:
//! - **Simple**: `BurnScalar` wraps Burn tensors with minimal interface
//! - **Easy**: Drop-in replacement for `SimpleBackend` in most cases
//! - **Composable**: Gradient capabilities are additive, not intrusive
//!
//! ## Usage
//!
//! ```rust,ignore
//! use aleator_core::backend::burn::{BurnBackend, BurnScalar, GradientBackend};
//! use aleator_core::backend::ComputationBackend;
//! use burn_autodiff::Autodiff;
//! use burn_ndarray::NdArray;
//!
//! // Use like SimpleBackend for basic operations
//! type Backend = BurnBackend<Autodiff<NdArray>>;
//! let a = Backend::from_f64(2.0);
//! let b = Backend::from_f64(3.0);
//! let sum = Backend::add(&a, &b);
//!
//! // Enable gradients when needed
//! let x = Backend::requires_grad(3.0);
//! let y = Backend::mul(&x, &x);
//! let grads = Backend::backward(y);
//! let grad_x = Backend::grad(&grads, &x);
//! ```

use crate::backend::{ComputationBackend, TensorBackend};
use burn::prelude::*;
use burn::tensor::backend::AutodiffBackend;
use std::fmt::Debug;

/// Newtype wrapper around Burn tensor for `ComputationBackend` compatibility
///
/// This wrapper provides the traits required by `ComputationBackend` while
/// maintaining full compatibility with Burn's tensor operations and autodiff.
///
/// # Design Notes
///
/// - **Copy instead of Clone**: Changed to match `ComputationBackend` trait requirements
/// - **Value semantics**: Operations consume inputs and return new values
/// - **Zero-cost abstraction**: Wrapper is optimized away at runtime
#[derive(Debug, Clone)]
pub struct BurnScalar<B: Backend> {
    tensor: Tensor<B, 1>,
}

impl<B: Backend> BurnScalar<B> {
    /// Create a new `BurnScalar` from a tensor
    #[inline]
    pub const fn new(tensor: Tensor<B, 1>) -> Self {
        Self { tensor }
    }

    /// Extract the underlying tensor
    #[inline]
    pub fn into_tensor(self) -> Tensor<B, 1> {
        self.tensor
    }

    /// Get a reference to the underlying tensor
    #[inline]
    pub const fn tensor(&self) -> &Tensor<B, 1> {
        &self.tensor
    }
}

// Note: BurnScalar cannot implement Copy because Tensor<B, 1> doesn't implement Copy
// The ComputationBackend trait requires Copy, but we need to change it to Clone

impl<B: Backend> PartialEq for BurnScalar<B> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        let self_val = self.tensor.clone().into_scalar().elem::<f64>();
        let other_val = other.tensor.clone().into_scalar().elem::<f64>();
        self_val == other_val
    }
}

impl<B: Backend> PartialOrd for BurnScalar<B> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        let self_val = self.tensor.clone().into_scalar().elem::<f64>();
        let other_val = other.tensor.clone().into_scalar().elem::<f64>();
        self_val.partial_cmp(&other_val)
    }
}

// Implement arithmetic operators for BurnScalar

impl<B: Backend> std::ops::Add for BurnScalar<B> {
    type Output = Self;

    #[inline]
    fn add(self, other: Self) -> Self::Output {
        BurnScalar::new(self.tensor + other.tensor)
    }
}

impl<B: Backend> std::ops::Sub for BurnScalar<B> {
    type Output = Self;

    #[inline]
    fn sub(self, other: Self) -> Self::Output {
        BurnScalar::new(self.tensor - other.tensor)
    }
}

impl<B: Backend> std::ops::Mul for BurnScalar<B> {
    type Output = Self;

    #[inline]
    fn mul(self, other: Self) -> Self::Output {
        BurnScalar::new(self.tensor * other.tensor)
    }
}

impl<B: Backend> std::ops::Div for BurnScalar<B> {
    type Output = Self;

    #[inline]
    fn div(self, other: Self) -> Self::Output {
        BurnScalar::new(self.tensor / other.tensor)
    }
}

// Implement reference arithmetic operators for BurnScalar
impl<'a, B: Backend> std::ops::Add<&'a BurnScalar<B>> for BurnScalar<B> {
    type Output = BurnScalar<B>;

    #[inline]
    fn add(self, other: &'a BurnScalar<B>) -> Self::Output {
        BurnScalar::new(self.tensor + other.tensor.clone())
    }
}

impl<'a, B: Backend> std::ops::Sub<&'a BurnScalar<B>> for BurnScalar<B> {
    type Output = BurnScalar<B>;

    #[inline]
    fn sub(self, other: &'a BurnScalar<B>) -> Self::Output {
        BurnScalar::new(self.tensor - other.tensor.clone())
    }
}

impl<'a, B: Backend> std::ops::Mul<&'a BurnScalar<B>> for BurnScalar<B> {
    type Output = BurnScalar<B>;

    #[inline]
    fn mul(self, other: &'a BurnScalar<B>) -> Self::Output {
        BurnScalar::new(self.tensor * other.tensor.clone())
    }
}

impl<'a, B: Backend> std::ops::Div<&'a BurnScalar<B>> for BurnScalar<B> {
    type Output = BurnScalar<B>;

    #[inline]
    fn div(self, other: &'a BurnScalar<B>) -> Self::Output {
        BurnScalar::new(self.tensor / other.tensor.clone())
    }
}

/// Dynamic tensor wrapper for Burn tensors
///
/// Since Burn uses const generics for dimensions, we need a wrapper
/// that can handle dynamic shapes for our `TensorBackend` trait
#[derive(Debug, Clone)]
pub struct BurnTensor<B: Backend> {
    /// The underlying data as a flattened tensor
    data: Tensor<B, 1>,
    /// The shape of the tensor
    shape: Vec<usize>,
}

impl<B: Backend> BurnTensor<B> {
    /// Create a new tensor with given data and shape
    ///
    /// # Panics
    ///
    /// Panics if the length of `data` does not match the product of dimensions in `shape`.
    pub fn new(data: &[f64], shape: Vec<usize>) -> Self {
        let expected_len: usize = shape.iter().product();
        assert_eq!(data.len(), expected_len, "Data length does not match shape");

        let tensor = Tensor::from_floats(data, &B::Device::default());
        Self { data: tensor, shape }
    }

    /// Create from a 1D tensor and shape
    ///
    /// # Panics
    ///
    /// Panics if the tensor size does not match the product of dimensions in `shape`.
    pub fn from_tensor(tensor: Tensor<B, 1>, shape: Vec<usize>) -> Self {
        let expected_len: usize = shape.iter().product();
        assert_eq!(tensor.dims()[0], expected_len, "Tensor size does not match shape");
        Self { data: tensor, shape }
    }

    /// Get the total number of elements
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// Get the shape
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Get the underlying data tensor
    pub fn data(&self) -> &Tensor<B, 1> {
        &self.data
    }

    /// Convert to vec of f64
    ///
    /// # Panics
    ///
    /// Panics if the tensor data cannot be converted to a Vec.
    pub fn to_vec(&self) -> Vec<f64> {
        let data = self.data.clone().into_data();
        data.into_vec()
            .expect("Tensor data should be convertible to Vec")
            .into_iter()
            .map(|x: B::FloatElem| x.elem::<f64>())
            .collect()
    }
}

/// Boolean tensor for Burn backend
#[derive(Debug, Clone)]
pub struct BurnBoolTensor<B: Backend> {
    /// The underlying bool tensor
    data: Tensor<B, 1, Bool>,
    /// The shape
    shape: Vec<usize>,
}

impl<B: Backend> BurnBoolTensor<B> {
    /// Create a new boolean tensor
    ///
    /// # Panics
    ///
    /// Panics if the length of `data` does not match the product of dimensions in `shape`.
    pub fn new(data: Vec<bool>, shape: Vec<usize>) -> Self {
        let expected_len: usize = shape.iter().product();
        assert_eq!(data.len(), expected_len, "Data length does not match shape");

        // Convert bool vec to tensor - Burn expects bool tensors differently
        let float_data: Vec<f64> = data.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
        let tensor_float = Tensor::<B, 1>::from_floats(float_data.as_slice(), &B::Device::default());
        let tensor = tensor_float.bool();
        Self { data: tensor, shape }
    }

    /// Convert to vec of bool
    ///
    /// # Panics
    ///
    /// Panics if the tensor data cannot be converted to a Vec.
    pub fn to_vec(&self) -> Vec<bool> {
        // Convert bool tensor back to float, then to bool vec
        let float_tensor = self.data.clone().float();
        let data = float_tensor.into_data();
        let float_vec: Vec<f64> = data
            .into_vec()
            .expect("Tensor data should be convertible to Vec")
            .into_iter()
            .map(|x: B::FloatElem| x.elem::<f64>())
            .collect();
        float_vec.into_iter().map(|x| x > 0.5).collect()
    }
}

/// Burn backend implementation for Aleator
///
/// This backend implements `ComputationBackend` using Burn's tensor operations,
/// enabling automatic differentiation for gradient-based inference algorithms.
///
/// # Type Parameters
///
/// * `B` - The underlying Burn backend (e.g., `Autodiff<NdArray>`)
///
/// # Performance Notes
///
/// - All operations are inlined for zero-cost abstraction
/// - Tensor operations are optimized by Burn's JIT compiler
/// - Memory management is handled by Burn's memory pool
#[derive(Debug, Clone, Default)]
pub struct BurnBackend<B: Backend> {
    _phantom: std::marker::PhantomData<B>,
}

#[allow(clippy::arithmetic_side_effects)]
impl<B: Backend> ComputationBackend for BurnBackend<B> {
    type Scalar = BurnScalar<B>;
    type Tensor = BurnTensor<B>;

    #[inline]
    fn from_f64(x: f64) -> Self::Scalar {
        BurnScalar::new(Tensor::from_floats([x], &B::Device::default()))
    }

    #[inline]
    fn to_f64(x: &Self::Scalar) -> f64 {
        x.tensor.clone().into_scalar().elem::<f64>()
    }

    #[inline]
    fn add(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar {
        BurnScalar::new(a.tensor.clone() + b.tensor.clone())
    }

    #[inline]
    fn sub(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar {
        BurnScalar::new(a.tensor.clone() - b.tensor.clone())
    }

    #[inline]
    fn mul(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar {
        BurnScalar::new(a.tensor.clone() * b.tensor.clone())
    }

    #[inline]
    fn div(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar {
        BurnScalar::new(a.tensor.clone() / b.tensor.clone())
    }

    #[inline]
    fn neg(a: &Self::Scalar) -> Self::Scalar {
        BurnScalar::new(-a.tensor.clone())
    }

    #[inline]
    fn abs(a: &Self::Scalar) -> Self::Scalar {
        BurnScalar::new(a.tensor.clone().abs())
    }

    #[inline]
    fn exp(a: &Self::Scalar) -> Self::Scalar {
        BurnScalar::new(a.tensor.clone().exp())
    }

    #[inline]
    fn log(a: &Self::Scalar) -> Self::Scalar {
        BurnScalar::new(a.tensor.clone().log())
    }

    #[inline]
    fn sqrt(a: &Self::Scalar) -> Self::Scalar {
        BurnScalar::new(a.tensor.clone().sqrt())
    }

    #[inline]
    fn pow(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar {
        BurnScalar::new(a.tensor.clone().powf(b.tensor.clone()))
    }

    #[inline]
    fn sin(a: &Self::Scalar) -> Self::Scalar {
        BurnScalar::new(a.tensor.clone().sin())
    }

    #[inline]
    fn cos(a: &Self::Scalar) -> Self::Scalar {
        BurnScalar::new(a.tensor.clone().cos())
    }

    #[inline]
    fn is_finite(a: &Self::Scalar) -> bool {
        a.tensor.clone().into_scalar().elem::<f64>().is_finite()
    }

    #[inline]
    fn is_nan(a: &Self::Scalar) -> bool {
        a.tensor.clone().into_scalar().elem::<f64>().is_nan()
    }

    #[inline]
    fn max(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar {
        let a_val = a.tensor.clone().into_scalar().elem::<f64>();
        let b_val = b.tensor.clone().into_scalar().elem::<f64>();

        if a_val.is_nan() || b_val.is_nan() {
            Self::from_f64(f64::NAN)
        } else if a_val >= b_val {
            a.clone()
        } else {
            b.clone()
        }
    }

    #[inline]
    fn min(a: &Self::Scalar, b: &Self::Scalar) -> Self::Scalar {
        let a_val = a.tensor.clone().into_scalar().elem::<f64>();
        let b_val = b.tensor.clone().into_scalar().elem::<f64>();

        if a_val.is_nan() || b_val.is_nan() {
            Self::from_f64(f64::NAN)
        } else if a_val <= b_val {
            a.clone()
        } else {
            b.clone()
        }
    }

    #[inline]
    fn fma(a: &Self::Scalar, b: &Self::Scalar, c: &Self::Scalar) -> Self::Scalar {
        BurnScalar::new((a.tensor.clone() * b.tensor.clone()) + c.tensor.clone())
    }

    #[inline]
    fn log1p(a: &Self::Scalar) -> Self::Scalar {
        BurnScalar::new((Self::from_f64(1.0).tensor + a.tensor.clone()).log())
    }

    #[inline]
    fn expm1(a: &Self::Scalar) -> Self::Scalar {
        BurnScalar::new(a.tensor.clone().exp() - Self::from_f64(1.0).tensor)
    }

    // === Tensor Operations ===

    #[inline]
    fn scalars_to_tensor(scalars: &[Self::Scalar]) -> Self::Tensor {
        let values: Vec<f64> = scalars.iter().map(Self::to_f64).collect();
        BurnTensor::new(&values, vec![scalars.len()])
    }

    #[inline]
    fn tensor_to_scalars(tensor: &Self::Tensor) -> Vec<Self::Scalar> {
        let values = tensor.to_vec();
        values.into_iter().map(Self::from_f64).collect()
    }

    #[inline]
    fn broadcast_scalar(scalar: &Self::Scalar, count: usize) -> Self::Tensor {
        let value = Self::to_f64(scalar);
        let values = vec![value; count];
        BurnTensor::new(&values, vec![count])
    }

    #[inline]
    fn tensor_len(tensor: &Self::Tensor) -> usize {
        tensor.numel()
    }

    #[inline]
    fn tensor_add(a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        assert_eq!(a.shape(), b.shape(), "Tensor shapes must match for addition");
        let result = a.data().clone() + b.data().clone();
        BurnTensor::from_tensor(result, a.shape.clone())
    }

    #[inline]
    fn tensor_mul(a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        assert_eq!(a.shape(), b.shape(), "Tensor shapes must match for multiplication");
        let result = a.data().clone() * b.data().clone();
        BurnTensor::from_tensor(result, a.shape.clone())
    }

    #[inline]
    fn tensor_mul_scalar(tensor: &Self::Tensor, scalar: &Self::Scalar) -> Self::Tensor {
        let result = tensor.data().clone() * scalar.tensor.clone();
        BurnTensor::from_tensor(result, tensor.shape.clone())
    }

    #[inline]
    fn tensor_add_scalar(tensor: &Self::Tensor, scalar: &Self::Scalar) -> Self::Tensor {
        let result = tensor.data().clone() + scalar.tensor.clone();
        BurnTensor::from_tensor(result, tensor.shape.clone())
    }

    #[inline]
    fn tensor_sum(tensor: &Self::Tensor) -> Self::Scalar {
        BurnScalar::new(tensor.data().clone().sum())
    }

    #[inline]
    fn tensor_exp(tensor: &Self::Tensor) -> Self::Tensor {
        let result = tensor.data().clone().exp();
        BurnTensor::from_tensor(result, tensor.shape.clone())
    }

    #[inline]
    fn tensor_log(tensor: &Self::Tensor) -> Self::Tensor {
        let result = tensor.data().clone().log();
        BurnTensor::from_tensor(result, tensor.shape.clone())
    }
}

impl<B: Backend> TensorBackend for BurnBackend<B> {
    type BoolTensor = BurnBoolTensor<B>;

    // === Tensor Creation ===

    fn zeros(shape: &[usize]) -> Self::Tensor {
        let size: usize = shape.iter().product();
        let data = vec![0.0; size];
        BurnTensor::new(&data, shape.to_vec())
    }

    fn ones(shape: &[usize]) -> Self::Tensor {
        let size: usize = shape.iter().product();
        let data = vec![1.0; size];
        BurnTensor::new(&data, shape.to_vec())
    }

    fn tensor_from_slice(data: &[Self::Scalar], shape: &[usize]) -> Self::Tensor {
        let values: Vec<f64> = data.iter().map(Self::to_f64).collect();
        BurnTensor::new(&values, shape.to_vec())
    }

    fn tensor_shape(tensor: &Self::Tensor) -> Vec<usize> {
        tensor.shape().to_vec()
    }

    fn tensor_to_vec(tensor: &Self::Tensor) -> Vec<Self::Scalar> {
        tensor.to_vec().into_iter().map(Self::from_f64).collect()
    }

    // === Shape Operations ===

    fn tensor_reshape(tensor: &Self::Tensor, shape: &[usize]) -> Self::Tensor {
        let new_size: usize = shape.iter().product();
        assert_eq!(
            tensor.numel(),
            new_size,
            "Cannot reshape tensor of size {} to shape {:?}",
            tensor.numel(),
            shape
        );

        let data = tensor.to_vec();
        BurnTensor::new(&data, shape.to_vec())
    }

    fn tensor_broadcast(tensor: &Self::Tensor, target_shape: &[usize]) -> Self::Tensor {
        let src_shape = tensor.shape();

        // Check if broadcast is valid
        assert!(src_shape.len() <= target_shape.len());

        for (src_dim, target_dim) in src_shape.iter().rev().zip(target_shape.iter().rev()) {
            assert!(
                *src_dim == 1 || src_dim == target_dim,
                "Cannot broadcast shape {src_shape:?} to {target_shape:?}"
            );
        }

        // Perform broadcasting
        let target_size: usize = target_shape.iter().product();
        let mut result = vec![0.0; target_size];
        let src_data = tensor.to_vec();

        for i in 0..target_size {
            let mut src_idx = 0;
            let mut remaining = i;
            let mut stride = 1;

            // Calculate source index considering broadcasting
            for (dim_idx, &target_dim) in target_shape.iter().enumerate().rev() {
                let coord = remaining % target_dim;
                remaining /= target_dim;

                if dim_idx >= target_shape.len() - src_shape.len() {
                    let src_dim_idx = dim_idx - (target_shape.len() - src_shape.len());
                    let src_dim = src_shape[src_dim_idx];
                    if src_dim > 1 {
                        src_idx += coord * stride;
                    }
                    stride *= src_dim;
                }
            }

            result[i] = src_data[src_idx];
        }

        BurnTensor::new(&result, target_shape.to_vec())
    }

    fn tensor_squeeze(tensor: &Self::Tensor) -> Self::Tensor {
        let new_shape: Vec<_> = tensor.shape().iter().filter(|&&dim| dim != 1).copied().collect();

        let data = tensor.to_vec();
        BurnTensor::new(&data, new_shape)
    }

    fn tensor_unsqueeze(tensor: &Self::Tensor, axis: usize) -> Self::Tensor {
        assert!(axis <= tensor.shape().len());

        let mut new_shape = tensor.shape().to_vec();
        new_shape.insert(axis, 1);

        let data = tensor.to_vec();
        BurnTensor::new(&data, new_shape)
    }

    fn tensor_transpose(tensor: &Self::Tensor) -> Self::Tensor {
        let shape = tensor.shape();
        assert!(shape.len() >= 2);

        let mut new_shape = shape.to_vec();
        let rank = new_shape.len();
        new_shape.swap(rank - 2, rank - 1);

        let old_data = tensor.to_vec();
        let mut new_data = vec![0.0; old_data.len()];

        // Compute strides for original tensor
        let mut old_strides = vec![1; rank];
        for i in (0..rank - 1).rev() {
            old_strides[i] = old_strides[i + 1] * shape[i + 1];
        }

        // Compute strides for transposed tensor
        let mut new_strides = vec![1; rank];
        for i in (0..rank - 1).rev() {
            new_strides[i] = new_strides[i + 1] * new_shape[i + 1];
        }

        // Transpose by computing new indices
        for i in 0..old_data.len() {
            let mut old_indices = vec![0; rank];
            let mut temp = i;
            for j in 0..rank {
                old_indices[j] = temp / old_strides[j];
                temp %= old_strides[j];
            }

            // Swap last two dimensions
            old_indices.swap(rank - 2, rank - 1);

            // Compute new flat index
            let mut new_idx = 0;
            for j in 0..rank {
                new_idx += old_indices[j] * new_strides[j];
            }

            new_data[new_idx] = old_data[i];
        }

        BurnTensor::new(&new_data, new_shape)
    }

    // === Linear Algebra ===

    fn tensor_matmul(a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        let a_shape = a.shape();
        let b_shape = b.shape();

        match (a_shape.len(), b_shape.len()) {
            (2, 2) => {
                // Matrix × Matrix
                assert_eq!(a_shape[1], b_shape[0]);
                let rows = a_shape[0];
                let inner = a_shape[1];
                let cols = b_shape[1];

                let a_data = a.to_vec();
                let b_data = b.to_vec();
                let mut result = vec![0.0; rows * cols];

                for i in 0..rows {
                    for j in 0..cols {
                        let mut sum = 0.0;
                        for k in 0..inner {
                            sum += a_data[i * inner + k] * b_data[k * cols + j];
                        }
                        result[i * cols + j] = sum;
                    }
                }

                BurnTensor::new(&result, vec![rows, cols])
            }
            (1, 2) => {
                // Vector × Matrix
                assert_eq!(a_shape[0], b_shape[0]);
                let vec_len = a_shape[0];
                let cols = b_shape[1];

                let a_data = a.to_vec();
                let b_data = b.to_vec();
                let mut result = vec![0.0; cols];

                for j in 0..cols {
                    let mut sum = 0.0;
                    for i in 0..vec_len {
                        sum += a_data[i] * b_data[i * cols + j];
                    }
                    result[j] = sum;
                }

                BurnTensor::new(&result, vec![cols])
            }
            (2, 1) => {
                // Matrix × Vector
                assert_eq!(a_shape[1], b_shape[0]);
                let rows = a_shape[0];
                let inner = a_shape[1];

                let a_data = a.to_vec();
                let b_data = b.to_vec();
                let mut result = vec![0.0; rows];

                for i in 0..rows {
                    let mut sum = 0.0;
                    for j in 0..inner {
                        sum += a_data[i * inner + j] * b_data[j];
                    }
                    result[i] = sum;
                }

                BurnTensor::new(&result, vec![rows])
            }
            _ => panic!("Unsupported shapes for matmul: {a_shape:?} × {b_shape:?}"),
        }
    }

    fn tensor_cholesky(matrix: &Self::Tensor) -> Self::Tensor {
        let shape = matrix.shape();
        assert_eq!(shape.len(), 2, "Matrix must be 2D for Cholesky decomposition");
        assert_eq!(shape[0], shape[1], "Matrix must be square for Cholesky decomposition");

        let n = shape[0];
        let data = matrix.to_vec();
        let mut l = vec![0.0; n * n];

        // Compute Cholesky decomposition L where A = LL^T
        for i in 0..n {
            for j in 0..=i {
                let idx = |row: usize, col: usize| row * n + col;

                let mut sum = 0.0;
                if i == j {
                    // Diagonal element: L[i,i] = sqrt(A[i,i] - sum(L[i,k]^2 for k < i))
                    for k in 0..j {
                        let l_ik = l[idx(i, k)];
                        sum += l_ik * l_ik;
                    }
                    let val = data[idx(i, i)] - sum;
                    assert!(val > 0.0, "Matrix is not positive definite");
                    l[idx(i, i)] = val.sqrt();
                } else {
                    // Off-diagonal element: L[i,j] = (A[i,j] - sum(L[i,k]*L[j,k] for k < j)) / L[j,j]
                    for k in 0..j {
                        sum += l[idx(i, k)] * l[idx(j, k)];
                    }
                    let l_jj = l[idx(j, j)];
                    assert!(l_jj.abs() >= 1e-15, "Matrix is singular");
                    l[idx(i, j)] = (data[idx(i, j)] - sum) / l_jj;
                }
            }
        }

        BurnTensor::new(&l, vec![n, n])
    }

    fn tensor_solve_triangular_lower(l: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        let l_shape = l.shape();
        let b_shape = b.shape();

        assert_eq!(l_shape.len(), 2, "L must be 2D matrix");
        assert_eq!(l_shape[0], l_shape[1], "L must be square");

        let n = l_shape[0];
        let l_data = l.to_vec();

        match b_shape.len() {
            1 => {
                // Solve L * x = b where b is a vector
                assert_eq!(b_shape[0], n, "Vector dimension must match matrix size");
                let b_data = b.to_vec();
                let mut x = vec![0.0; n];

                // Forward substitution
                for i in 0..n {
                    let mut sum = 0.0;
                    for j in 0..i {
                        sum += l_data[i * n + j] * x[j];
                    }
                    x[i] = (b_data[i] - sum) / l_data[i * n + i];
                }

                BurnTensor::new(&x, vec![n])
            }
            2 => {
                // Solve L * X = B where B is a matrix
                assert_eq!(b_shape[0], n, "Matrix dimension must match");
                let k = b_shape[1];
                let b_data = b.to_vec();
                let mut x = vec![0.0; n * k];

                // Forward substitution for each column
                for col in 0..k {
                    for i in 0..n {
                        let mut sum = 0.0;
                        for j in 0..i {
                            sum += l_data[i * n + j] * x[j * k + col];
                        }
                        x[i * k + col] = (b_data[i * k + col] - sum) / l_data[i * n + i];
                    }
                }

                BurnTensor::new(&x, vec![n, k])
            }
            _ => panic!("Unsupported tensor shape for solve: {:?}", b.shape()),
        }
    }

    fn tensor_solve_triangular_upper(u: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        let u_shape = u.shape();
        let b_shape = b.shape();

        assert_eq!(u_shape.len(), 2, "U must be 2D matrix");
        assert_eq!(u_shape[0], u_shape[1], "U must be square");

        let n = u_shape[0];
        let u_data = u.to_vec();

        match b_shape.len() {
            1 => {
                // Solve U * x = b where b is a vector
                assert_eq!(b_shape[0], n, "Vector dimension must match matrix size");
                let b_data = b.to_vec();
                let mut x = vec![0.0; n];

                // Backward substitution
                for i in (0..n).rev() {
                    let mut sum = 0.0;
                    for j in (i + 1)..n {
                        sum += u_data[i * n + j] * x[j];
                    }
                    x[i] = (b_data[i] - sum) / u_data[i * n + i];
                }

                BurnTensor::new(&x, vec![n])
            }
            2 => {
                // Solve U * X = B where B is a matrix
                assert_eq!(b_shape[0], n, "Matrix dimension must match");
                let k = b_shape[1];
                let b_data = b.to_vec();
                let mut x = vec![0.0; n * k];

                // Backward substitution for each column
                for col in 0..k {
                    for i in (0..n).rev() {
                        let mut sum = 0.0;
                        for j in (i + 1)..n {
                            sum += u_data[i * n + j] * x[j * k + col];
                        }
                        x[i * k + col] = (b_data[i * k + col] - sum) / u_data[i * n + i];
                    }
                }

                BurnTensor::new(&x, vec![n, k])
            }
            _ => panic!("Unsupported tensor shape for solve: {:?}", b.shape()),
        }
    }

    fn tensor_solve_cholesky(matrix: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        // Solve A * x = b where A = L * L^T using Cholesky decomposition
        // Step 1: Compute L = cholesky(A)
        let l = Self::tensor_cholesky(matrix);

        // Step 2: Solve L * y = b
        let y = Self::tensor_solve_triangular_lower(&l, b);

        // Step 3: Solve L^T * x = y
        let l_t = Self::tensor_transpose(&l);
        Self::tensor_solve_triangular_upper(&l_t, &y)
    }

    // === Reduction Operations ===

    fn tensor_sum_axis(tensor: &Self::Tensor, axis: usize) -> Self::Tensor {
        let shape = tensor.shape();
        assert!(axis < shape.len());

        let mut new_shape = shape.to_vec();
        new_shape.remove(axis);

        if new_shape.is_empty() {
            // Result is a scalar
            let sum: f64 = tensor.to_vec().iter().sum();
            return BurnTensor::new(&[sum], vec![]);
        }

        let new_size: usize = new_shape.iter().product();
        let mut result = vec![0.0; new_size];
        let data = tensor.to_vec();

        // Compute strides
        let mut strides = vec![1; shape.len()];
        for i in (0..shape.len() - 1).rev() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }

        // Sum along axis
        for i in 0..data.len() {
            let mut indices = vec![0; shape.len()];
            let mut temp = i;
            for j in 0..shape.len() {
                indices[j] = temp / strides[j];
                temp %= strides[j];
            }

            indices.remove(axis);

            let mut dst_idx = 0;
            let mut dst_stride = 1;
            for j in (0..new_shape.len()).rev() {
                dst_idx += indices[j] * dst_stride;
                dst_stride *= new_shape[j];
            }

            result[dst_idx] += data[i];
        }

        BurnTensor::new(&result, new_shape)
    }

    fn tensor_mean_axis(tensor: &Self::Tensor, axis: usize) -> Self::Tensor {
        let sum = Self::tensor_sum_axis(tensor, axis);
        let axis_size = tensor.shape()[axis] as f64;

        let mut result_data = sum.to_vec();
        for val in &mut result_data {
            *val /= axis_size;
        }

        BurnTensor::new(&result_data, sum.shape().to_vec())
    }

    fn tensor_max_axis(tensor: &Self::Tensor, axis: usize) -> Self::Tensor {
        let shape = tensor.shape();
        assert!(axis < shape.len());

        let mut new_shape = shape.to_vec();
        new_shape.remove(axis);

        let new_size: usize = new_shape.iter().product();
        let mut result = vec![f64::NEG_INFINITY; new_size];
        let data = tensor.to_vec();

        // Similar logic to sum_axis but taking max
        let mut strides = vec![1; shape.len()];
        for i in (0..shape.len() - 1).rev() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }

        for i in 0..data.len() {
            let mut indices = vec![0; shape.len()];
            let mut temp = i;
            for j in 0..shape.len() {
                indices[j] = temp / strides[j];
                temp %= strides[j];
            }

            indices.remove(axis);

            let mut dst_idx = 0;
            let mut dst_stride = 1;
            for j in (0..new_shape.len()).rev() {
                dst_idx += indices[j] * dst_stride;
                dst_stride *= new_shape[j];
            }

            result[dst_idx] = result[dst_idx].max(data[i]);
        }

        BurnTensor::new(&result, new_shape)
    }

    fn tensor_min_axis(tensor: &Self::Tensor, axis: usize) -> Self::Tensor {
        let shape = tensor.shape();
        assert!(axis < shape.len());

        let mut new_shape = shape.to_vec();
        new_shape.remove(axis);

        let new_size: usize = new_shape.iter().product();
        let mut result = vec![f64::INFINITY; new_size];
        let data = tensor.to_vec();

        // Similar logic to sum_axis but taking min
        let mut strides = vec![1; shape.len()];
        for i in (0..shape.len() - 1).rev() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }

        for i in 0..data.len() {
            let mut indices = vec![0; shape.len()];
            let mut temp = i;
            for j in 0..shape.len() {
                indices[j] = temp / strides[j];
                temp %= strides[j];
            }

            indices.remove(axis);

            let mut dst_idx = 0;
            let mut dst_stride = 1;
            for j in (0..new_shape.len()).rev() {
                dst_idx += indices[j] * dst_stride;
                dst_stride *= new_shape[j];
            }

            result[dst_idx] = result[dst_idx].min(data[i]);
        }

        BurnTensor::new(&result, new_shape)
    }

    // === Indexing and Slicing ===

    fn tensor_get(tensor: &Self::Tensor, indices: &[usize]) -> Self::Scalar {
        let shape = tensor.shape();
        assert_eq!(indices.len(), shape.len());

        let mut flat_idx = 0;
        let mut stride = 1;

        for (i, (&idx, &dim)) in indices.iter().zip(shape).rev().enumerate() {
            assert!(
                idx < dim,
                "Index {} out of bounds for dimension {} (size {})",
                idx,
                shape.len() - i - 1,
                dim
            );
            flat_idx += idx * stride;
            stride *= dim;
        }

        let data = tensor.to_vec();
        Self::from_f64(data[flat_idx])
    }

    fn tensor_slice(tensor: &Self::Tensor, axis: usize, index: usize) -> Self::Tensor {
        let shape = tensor.shape();
        assert!(axis < shape.len());
        assert!(index < shape[axis]);

        let mut new_shape = shape.to_vec();
        new_shape.remove(axis);

        let new_size: usize = new_shape.iter().product();
        let mut result = vec![0.0; new_size];
        let data = tensor.to_vec();

        let mut result_idx = 0;

        // Compute strides
        let mut strides = vec![1; shape.len()];
        for i in (0..shape.len() - 1).rev() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }

        for i in 0..data.len() {
            let mut indices = vec![0; shape.len()];
            let mut temp = i;
            for j in 0..shape.len() {
                indices[j] = temp / strides[j];
                temp %= strides[j];
            }

            if indices[axis] == index {
                result[result_idx] = data[i];
                result_idx += 1;
            }
        }

        BurnTensor::new(&result, new_shape)
    }

    fn tensor_gather(tensor: &Self::Tensor, indices: &[usize], axis: usize) -> Self::Tensor {
        let shape = tensor.shape();
        assert!(axis < shape.len());

        let mut new_shape = shape.to_vec();
        new_shape[axis] = indices.len();

        let new_size: usize = new_shape.iter().product();
        let mut result = vec![0.0; new_size];

        for (gather_idx, &source_idx) in indices.iter().enumerate() {
            assert!(source_idx < shape[axis]);

            // Copy the slice at source_idx to gather_idx
            let slice = Self::tensor_slice(tensor, axis, source_idx);
            let slice_data = slice.to_vec();

            // Compute where to place this slice in the result
            let slice_size = slice_data.len();
            let start_idx = gather_idx * slice_size;

            result[start_idx..start_idx + slice_size].copy_from_slice(&slice_data);
        }

        BurnTensor::new(&result, new_shape)
    }

    // === Concatenation and Splitting ===

    fn tensor_concat(tensors: &[&Self::Tensor], axis: usize) -> Self::Tensor {
        assert!(!tensors.is_empty());

        let first_shape = tensors[0].shape();
        assert!(axis < first_shape.len());

        // Check all tensors have compatible shapes
        for tensor in tensors.iter().skip(1) {
            assert_eq!(tensor.shape().len(), first_shape.len());
            for (i, (&dim1, &dim2)) in first_shape.iter().zip(tensor.shape()).enumerate() {
                if i != axis {
                    assert_eq!(dim1, dim2);
                }
            }
        }

        // Calculate result shape
        let mut result_shape = first_shape.to_vec();
        result_shape[axis] = tensors.iter().map(|t| t.shape()[axis]).sum();

        let result_size: usize = result_shape.iter().product();
        let mut result = vec![0.0; result_size];

        // Copy data from each tensor
        let mut axis_offset = 0;
        for tensor in tensors {
            let tensor_data = tensor.to_vec();
            let tensor_shape = tensor.shape();

            // Compute strides
            let mut strides = vec![1; tensor_shape.len()];
            for i in (0..tensor_shape.len() - 1).rev() {
                strides[i] = strides[i + 1] * tensor_shape[i + 1];
            }

            let mut result_strides = vec![1; result_shape.len()];
            for i in (0..result_shape.len() - 1).rev() {
                result_strides[i] = result_strides[i + 1] * result_shape[i + 1];
            }

            for i in 0..tensor_data.len() {
                let mut indices = vec![0; tensor_shape.len()];
                let mut temp = i;
                for j in 0..tensor_shape.len() {
                    indices[j] = temp / strides[j];
                    temp %= strides[j];
                }

                indices[axis] += axis_offset;

                let mut dst_idx = 0;
                for j in 0..result_shape.len() {
                    dst_idx += indices[j] * result_strides[j];
                }

                result[dst_idx] = tensor_data[i];
            }

            axis_offset += tensor_shape[axis];
        }

        BurnTensor::new(&result, result_shape)
    }

    fn tensor_split(tensor: &Self::Tensor, parts: usize, axis: usize) -> Vec<Self::Tensor> {
        let shape = tensor.shape();
        assert!(axis < shape.len());
        assert_eq!(shape[axis] % parts, 0);

        let split_size = shape[axis] / parts;
        let mut results = Vec::new();

        for part in 0..parts {
            let start_idx = part * split_size;
            let indices: Vec<_> = (start_idx..start_idx + split_size).collect();
            let split = Self::tensor_gather(tensor, &indices, axis);
            results.push(split);
        }

        results
    }

    // === Conditional Operations ===

    fn tensor_where(condition: &Self::BoolTensor, true_vals: &Self::Tensor, false_vals: &Self::Tensor) -> Self::Tensor {
        assert_eq!(condition.shape, true_vals.shape());
        assert_eq!(condition.shape, false_vals.shape());

        let cond_data = condition.to_vec();
        let true_data = true_vals.to_vec();
        let false_data = false_vals.to_vec();

        let result_data: Vec<f64> = cond_data
            .iter()
            .zip(true_data.iter())
            .zip(false_data.iter())
            .map(|((&cond, &t), &f)| if cond { t } else { f })
            .collect();

        BurnTensor::new(&result_data, condition.shape.clone())
    }

    // === Comparison Operations ===

    fn tensor_eq(a: &Self::Tensor, b: &Self::Tensor) -> Self::BoolTensor {
        assert_eq!(a.shape(), b.shape());

        let a_data = a.to_vec();
        let b_data = b.to_vec();

        let result_data: Vec<bool> = a_data.iter().zip(b_data.iter()).map(|(&x, &y)| x == y).collect();

        BurnBoolTensor::new(result_data, a.shape().to_vec())
    }

    fn tensor_lt(a: &Self::Tensor, b: &Self::Tensor) -> Self::BoolTensor {
        assert_eq!(a.shape(), b.shape());

        let a_data = a.to_vec();
        let b_data = b.to_vec();

        let result_data: Vec<bool> = a_data.iter().zip(b_data.iter()).map(|(&x, &y)| x < y).collect();

        BurnBoolTensor::new(result_data, a.shape().to_vec())
    }

    fn tensor_gt(a: &Self::Tensor, b: &Self::Tensor) -> Self::BoolTensor {
        assert_eq!(a.shape(), b.shape());

        let a_data = a.to_vec();
        let b_data = b.to_vec();

        let result_data: Vec<bool> = a_data.iter().zip(b_data.iter()).map(|(&x, &y)| x > y).collect();

        BurnBoolTensor::new(result_data, a.shape().to_vec())
    }

    // === Special Value Checks ===

    fn tensor_isnan(tensor: &Self::Tensor) -> Self::BoolTensor {
        let data = tensor.to_vec();
        let result_data: Vec<bool> = data.iter().map(|&x| x.is_nan()).collect();
        BurnBoolTensor::new(result_data, tensor.shape().to_vec())
    }

    fn tensor_isinf(tensor: &Self::Tensor) -> Self::BoolTensor {
        let data = tensor.to_vec();
        let result_data: Vec<bool> = data.iter().map(|&x| x.is_infinite()).collect();
        BurnBoolTensor::new(result_data, tensor.shape().to_vec())
    }

    fn tensor_isfinite(tensor: &Self::Tensor) -> Self::BoolTensor {
        let data = tensor.to_vec();
        let result_data: Vec<bool> = data.iter().map(|&x| x.is_finite()).collect();
        BurnBoolTensor::new(result_data, tensor.shape().to_vec())
    }

    // === Conversion ===

    fn tensor_to_bool(tensor: &Self::BoolTensor) -> Vec<bool> {
        tensor.to_vec()
    }
}

/// Extension trait for gradient computation capabilities
///
/// This trait extends `ComputationBackend` with automatic differentiation
/// capabilities when using Burn's autodiff backend.
pub trait GradientBackend: ComputationBackend
where
    Self::Scalar: Clone,
{
    /// Type representing computed gradients
    type Gradients;

    /// Compute gradients by backward propagation
    fn backward(output: Self::Scalar) -> Self::Gradients;

    /// Extract gradient for a specific input tensor
    fn grad(gradients: &Self::Gradients, input: &Self::Scalar) -> Option<Self::Scalar>;

    /// Create a scalar that requires gradients
    fn requires_grad(value: f64) -> Self::Scalar;
}

impl<B: AutodiffBackend> GradientBackend for BurnBackend<B> {
    type Gradients = B::Gradients;

    #[inline]
    fn backward(output: Self::Scalar) -> Self::Gradients {
        output.tensor.backward()
    }

    #[inline]
    fn grad(gradients: &Self::Gradients, input: &Self::Scalar) -> Option<Self::Scalar> {
        // Note: This needs to handle the type mismatch between AutodiffBackend and InnerBackend
        input.tensor.grad(gradients).map(|grad_tensor| {
            // Convert the gradient tensor to the appropriate type
            let grad_data = grad_tensor.into_data();
            let grad_values_raw: Vec<_> = grad_data
                .into_vec()
                .expect("Gradient data should be convertible to Vec");
            let grad_values: Vec<f64> = grad_values_raw
                .into_iter()
                .map(|x: B::FloatElem| x.elem::<f64>())
                .collect();
            BurnScalar::new(Tensor::from_floats(grad_values.as_slice(), &B::Device::default()))
        })
    }

    #[inline]
    fn requires_grad(value: f64) -> Self::Scalar {
        BurnScalar::new(Tensor::from_floats([value], &B::Device::default()).require_grad())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[cfg(feature = "burn-backend")]
    mod burn_scalar_tests {
        use super::*;
        use burn_ndarray::NdArray;

        type TestBackend = BurnBackend<NdArray>;

        #[test]
        fn test_burnscalar_creation() {
            let scalar = TestBackend::from_f64(42.0);
            assert_relative_eq!(TestBackend::to_f64(&scalar), 42.0);
        }

        #[test]
        fn test_burnscalar_partial_eq() {
            let a = TestBackend::from_f64(2.0);
            let b = TestBackend::from_f64(2.0);
            let c = TestBackend::from_f64(3.0);

            assert_eq!(a, b);
            assert_ne!(a, c);
        }

        #[test]
        fn test_burnscalar_partial_ord() {
            let a = TestBackend::from_f64(2.0);
            let b = TestBackend::from_f64(3.0);

            assert!(a < b);
            assert!(b > a);
        }

        #[test]
        fn test_burnscalar_debug() {
            let scalar = TestBackend::from_f64(42.0);
            let debug_str = format!("{scalar:?}");
            assert!(debug_str.contains("BurnScalar"));
        }
    }

    #[cfg(feature = "burn-backend")]
    mod burn_backend_tests {
        use super::*;
        use burn_ndarray::NdArray;

        type TestBackend = BurnBackend<NdArray>;

        #[test]
        fn test_basic_arithmetic() {
            let a = TestBackend::from_f64(2.0);
            let b = TestBackend::from_f64(3.0);

            let sum = TestBackend::add(&a, &b);
            assert_relative_eq!(TestBackend::to_f64(&sum), 5.0);

            let diff = TestBackend::sub(&a, &b);
            assert_relative_eq!(TestBackend::to_f64(&diff), -1.0);

            let product = TestBackend::mul(&a, &b);
            assert_relative_eq!(TestBackend::to_f64(&product), 6.0);

            let quotient = TestBackend::div(&a, &b);
            assert_relative_eq!(TestBackend::to_f64(&quotient), 2.0 / 3.0, epsilon = 1e-6);
        }

        #[test]
        fn test_transcendental_functions() {
            let x = TestBackend::from_f64(1.0);

            let exp_x = TestBackend::exp(&x);
            assert_relative_eq!(TestBackend::to_f64(&exp_x), std::f64::consts::E, epsilon = 1e-6);

            let log_e = TestBackend::log(&exp_x);
            assert_relative_eq!(TestBackend::to_f64(&log_e), 1.0, epsilon = 1e-6);

            let sqrt_4 = TestBackend::sqrt(&TestBackend::from_f64(4.0));
            assert_relative_eq!(TestBackend::to_f64(&sqrt_4), 2.0, epsilon = 1e-6);
        }

        #[test]
        #[allow(clippy::indexing_slicing)]
        fn test_tensor_operations() {
            let scalars = vec![
                TestBackend::from_f64(1.0),
                TestBackend::from_f64(2.0),
                TestBackend::from_f64(3.0),
            ];

            let tensor = TestBackend::scalars_to_tensor(&scalars);
            assert_eq!(TestBackend::tensor_len(&tensor), 3);

            let back_to_scalars = TestBackend::tensor_to_scalars(&tensor);
            assert_eq!(back_to_scalars.len(), 3);

            assert_relative_eq!(TestBackend::to_f64(&back_to_scalars[0]), 1.0);
            assert_relative_eq!(TestBackend::to_f64(&back_to_scalars[1]), 2.0);
            assert_relative_eq!(TestBackend::to_f64(&back_to_scalars[2]), 3.0);
        }

        #[test]
        #[allow(clippy::indexing_slicing)]
        fn test_tensor_arithmetic() {
            let a = TestBackend::scalars_to_tensor(&[
                TestBackend::from_f64(1.0),
                TestBackend::from_f64(2.0),
                TestBackend::from_f64(3.0),
            ]);
            let b = TestBackend::scalars_to_tensor(&[
                TestBackend::from_f64(4.0),
                TestBackend::from_f64(5.0),
                TestBackend::from_f64(6.0),
            ]);

            let sum = TestBackend::tensor_add(&a, &b);
            let result = TestBackend::tensor_to_scalars(&sum);

            assert_relative_eq!(TestBackend::to_f64(&result[0]), 5.0);
            assert_relative_eq!(TestBackend::to_f64(&result[1]), 7.0);
            assert_relative_eq!(TestBackend::to_f64(&result[2]), 9.0);
        }

        #[test]
        fn test_broadcast_and_scalar_ops() {
            let scalar = TestBackend::from_f64(2.0);
            let tensor = TestBackend::broadcast_scalar(&scalar, 3);

            let result = TestBackend::tensor_to_scalars(&tensor);
            assert_eq!(result.len(), 3);

            for scalar_val in result {
                assert_relative_eq!(TestBackend::to_f64(&scalar_val), 2.0);
            }

            // Test tensor-scalar operations
            let doubled = TestBackend::tensor_mul_scalar(&tensor, &TestBackend::from_f64(2.0));
            let doubled_result = TestBackend::tensor_to_scalars(&doubled);

            for scalar_val in doubled_result {
                assert_relative_eq!(TestBackend::to_f64(&scalar_val), 4.0);
            }
        }
    }

    #[cfg(feature = "burn-backend")]
    mod gradient_tests {
        use super::*;
        use burn_autodiff::Autodiff;
        use burn_ndarray::NdArray;

        type TestBackend = BurnBackend<Autodiff<NdArray>>;

        #[test]
        fn test_gradient_computation() {
            // Test f(x) = x^2, f'(x) = 2x
            let x = TestBackend::requires_grad(3.0);
            let y = TestBackend::mul(&x, &x);

            let gradients = TestBackend::backward(y);
            let grad_x = TestBackend::grad(&gradients, &x).expect("Gradient should exist");

            assert_relative_eq!(TestBackend::to_f64(&grad_x), 6.0, epsilon = 1e-6);
        }

        #[test]
        fn test_chain_rule() {
            // Test f(x) = exp(x^2), f'(x) = 2x * exp(x^2)
            let x = TestBackend::requires_grad(1.0);
            let x_squared = TestBackend::mul(&x, &x);
            let y = TestBackend::exp(&x_squared);

            let gradients = TestBackend::backward(y);
            let grad_x = TestBackend::grad(&gradients, &x).expect("Gradient should exist");

            let expected = 2.0 * 1.0 * (1.0_f64).exp(); // 2x * exp(x^2) at x=1
            assert_relative_eq!(TestBackend::to_f64(&grad_x), expected, epsilon = 1e-6);
        }
    }
}
