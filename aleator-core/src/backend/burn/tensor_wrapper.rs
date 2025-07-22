//! Wrapper to make Burn tensors implement `TensorOps`
//!
//! This module provides a wrapper type that implements our `TensorOps` trait
//! for Burn tensors, enabling them to work with the unified backend.

#![allow(clippy::cast_possible_truncation)] // f64 to f32 conversions are intentional
#![allow(clippy::cast_lossless)] // f32 to f64 conversions are intentional

use crate::backend::TensorOps;
use burn::prelude::*;
use std::fmt::{self, Debug};

/// Wrapper around Burn tensor that implements `TensorOps`.
///
/// This type handles the conversion between our tensor abstraction
/// and Burn's tensor types, including proper handling of 0D tensors
/// (scalars) and shape tracking.
#[derive(Clone)]
pub struct BurnTensor<B: Backend> {
    /// The underlying Burn tensor (always rank 1 or higher internally)
    pub(crate) tensor: Tensor<B, 1>,
    /// The logical shape (can be empty for scalars)
    pub(crate) shape: Vec<usize>,
}

impl<B: Backend> BurnTensor<B> {
    /// Create a new `BurnTensor` with given data and shape.
    ///
    /// # Panics
    ///
    /// Panics if the tensor size doesn't match the expected size from the shape.
    pub fn new(tensor: Tensor<B, 1>, shape: Vec<usize>) -> Self {
        let expected_size: usize = if shape.is_empty() { 1 } else { shape.iter().product() };
        assert_eq!(
            tensor.dims()[0],
            expected_size,
            "Tensor size {} doesn't match shape {:?} (expected {})",
            tensor.dims()[0],
            shape,
            expected_size
        );

        Self { tensor, shape }
    }

    /// Create from a higher-dimensional Burn tensor.
    pub fn from_burn_tensor<const D: usize>(tensor: Tensor<B, D>) -> Self {
        let shape: Vec<usize> = tensor.dims().to_vec();
        let num_elems: usize = tensor.dims().iter().product();
        let flat_tensor = tensor.reshape([num_elems]);
        Self::new(flat_tensor, shape)
    }

    /// Get as a Burn tensor with specific dimensionality.
    ///
    /// # Panics
    ///
    /// Panics if the tensor's dimension count doesn't match the requested dimensionality.
    pub fn to_burn_tensor<const D: usize>(&self) -> Tensor<B, D> {
        assert_eq!(
            self.shape.len(),
            D,
            "Cannot convert tensor with {} dimensions to {}-D tensor",
            self.shape.len(),
            D
        );

        let shape_array: [usize; D] = self.shape.clone().try_into().expect("Shape conversion failed");

        self.tensor.clone().reshape(shape_array)
    }
}

impl<B: Backend> Debug for BurnTensor<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BurnTensor(shape={:?})", self.shape)
    }
}

impl<B: Backend> TensorOps for BurnTensor<B>
where
    B::FloatElem: crate::backend::float_type::AleatorFloat,
{
    type Scalar = B::FloatElem; // Use the backend's float element type
    fn scalar(value: Self::Scalar) -> Self {
        // Create tensor from scalar value
        let data = TensorData::new(vec![value], [1]);
        let tensor = Tensor::<B, 1>::from_data(data, &B::Device::default());
        Self::new(tensor, vec![])
    }

    fn as_scalar(&self) -> Self::Scalar {
        // Handle both scalar tensors (shape []) and single-element tensors (shape [1])
        let num_elements: usize = self.shape.iter().product();
        assert!(
            num_elements == 1 || self.shape.is_empty(),
            "as_scalar() called on tensor with {} elements, shape {:?}",
            num_elements,
            self.shape
        );

        // Extract single value
        let data = self.tensor.clone().into_data();
        let values = data.as_slice::<B::FloatElem>().expect("Failed to get tensor data");
        values[0]
    }

    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn from_data(data: &[Self::Scalar], shape: &[usize]) -> Self {
        let float_data: Vec<B::FloatElem> = data.to_vec();
        let expected_size = if shape.is_empty() { 1 } else { shape.iter().product() };

        assert_eq!(
            float_data.len(),
            expected_size,
            "Data length {} doesn't match shape {:?}",
            float_data.len(),
            shape
        );

        let tensor_data = TensorData::new(float_data, [expected_size]);
        let tensor = Tensor::<B, 1>::from_data(tensor_data, &B::Device::default());

        Self::new(tensor, shape.to_vec())
    }

    fn to_vec(&self) -> Vec<Self::Scalar> {
        let data = self.tensor.clone().into_data();
        let values = data.as_slice::<B::FloatElem>().expect("Failed to get tensor data");
        values.to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::NdArray;

    type TestBackend = NdArray;

    #[test]
    fn test_scalar_creation() {
        let scalar = BurnTensor::<TestBackend>::scalar(42.0);
        assert!(scalar.is_scalar());
        assert_eq!(scalar.shape(), &[] as &[usize]);
        assert!((scalar.as_scalar() - 42.0).abs() < 1e-6);
    }

    #[test]
    fn test_tensor_creation() {
        let data = vec![1.0, 2.0, 3.0, 4.0];
        let tensor = BurnTensor::<TestBackend>::from_data(&data, &[2, 2]);

        assert_eq!(tensor.shape(), &[2, 2]);
        assert_eq!(tensor.numel(), 4);

        let vec_data = tensor.to_vec();
        for (i, &val) in data.iter().enumerate() {
            assert!((vec_data[i] - val).abs() < 1e-6);
        }
    }

    #[test]
    fn test_burn_tensor_conversion() {
        let burn_tensor: Tensor<TestBackend, 2> = Tensor::from_floats(
            [[1.0, 2.0], [3.0, 4.0]],
            &<NdArray as burn::prelude::Backend>::Device::default(),
        );

        let wrapped = BurnTensor::from_burn_tensor(burn_tensor);
        assert_eq!(wrapped.shape(), &[2, 2]);

        let back: Tensor<TestBackend, 2> = wrapped.to_burn_tensor();
        assert_eq!(back.dims(), [2, 2]);
    }
}
