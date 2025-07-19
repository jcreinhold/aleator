//! Core type definitions for Burn backend integration
//!
//! This module contains the fundamental types used throughout the Burn backend:
//! - `BurnScalar<B>`: Wrapper for scalar values with autodiff support
//! - `BurnTensor<B>`: Dynamic tensor wrapper for multi-dimensional data
//! - `BurnBoolTensor<B>`: Boolean tensor for conditional operations

use burn::prelude::*;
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
    pub(crate) tensor: Tensor<B, 1>,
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

/// Dynamic tensor wrapper for Burn tensors
///
/// Since Burn uses const generics for dimensions, we need a wrapper
/// that can handle dynamic shapes for our `TensorBackend` trait
#[derive(Debug, Clone)]
pub struct BurnTensor<B: Backend> {
    /// The underlying data as a flattened tensor
    pub(crate) data: Tensor<B, 1>,
    /// The shape of the tensor
    pub(crate) shape: Vec<usize>,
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
    pub(crate) data: Tensor<B, 1, Bool>,
    /// The shape
    pub(crate) shape: Vec<usize>,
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
