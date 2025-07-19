//! Gradient computation functionality for Burn backend
//!
//! This module provides the `GradientBackend` trait and its implementation
//! for `BurnBackend` when using Burn's autodiff backend capabilities.

use super::backend_impl::BurnBackend;
use super::types::BurnScalar;
use crate::backend::ComputationBackend;
use burn::prelude::*;
use burn::tensor::backend::AutodiffBackend;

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
