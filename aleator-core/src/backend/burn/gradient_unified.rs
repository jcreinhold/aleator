//! Gradient computation for unified `BurnBackend`
//!
//! This module extends the unified `BurnBackend` with gradient computation
//! capabilities when using Burn's autodiff backend.

use super::compute_impl::UnifiedBurnBackend;
use super::tensor_wrapper::BurnTensor;
use crate::backend::{ComputeBackend, TensorOps};
use burn::tensor::{Tensor, backend::AutodiffBackend};

/// Extension trait for gradient computation with unified backend.
pub trait GradientBackend: ComputeBackend {
    /// Type representing computed gradients.
    type Gradients;

    /// Mark a tensor as requiring gradients.
    fn requires_grad(&self, tensor: Self::Tensor) -> Self::Tensor;

    /// Compute gradients by backward propagation.
    fn backward(&self, output: Self::Tensor) -> Self::Gradients;

    /// Extract gradient for a specific input tensor.
    fn grad(&self, gradients: &Self::Gradients, input: &Self::Tensor) -> Option<Self::Tensor>;
}

impl<B: AutodiffBackend> GradientBackend for UnifiedBurnBackend<B> {
    type Gradients = B::Gradients;

    fn requires_grad(&self, tensor: Self::Tensor) -> Self::Tensor {
        let burn_tensor = tensor.tensor.require_grad();
        BurnTensor::new(burn_tensor, tensor.shape)
    }

    fn backward(&self, output: Self::Tensor) -> Self::Gradients {
        assert!(
            output.is_scalar(),
            "backward() requires scalar output, got shape {:?}",
            output.shape()
        );

        output.tensor.backward()
    }

    fn grad(&self, gradients: &Self::Gradients, input: &Self::Tensor) -> Option<Self::Tensor> {
        // Get gradient from inner backend
        let grad_inner = input.tensor.grad(gradients)?;

        // Convert from inner backend tensor to autodiff backend tensor
        // We need to create a new tensor without gradient tracking
        let grad_tensor = Tensor::<B, 1>::from_inner(grad_inner);

        Some(BurnTensor::new(grad_tensor, input.shape.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::Autodiff;
    use burn::backend::NdArray;

    type TestBackend = Autodiff<NdArray>;

    #[test]
    fn test_gradient_computation() {
        let backend = UnifiedBurnBackend::<TestBackend>::new();

        // Create input that requires grad
        let x = backend.scalar(2.0);
        let x = backend.requires_grad(x);

        // Compute y = x^2
        let y = backend.mul(&x, &x);

        // Backward pass
        let grads = backend.backward(y.clone());

        // Get gradient: dy/dx = 2x = 4
        let dx = backend.grad(&grads, &x).unwrap();
        assert!((dx.as_scalar() - 4.0).abs() < 1e-5);
    }

    #[test]
    fn test_gradient_of_complex_function() {
        let backend = UnifiedBurnBackend::<TestBackend>::new();

        // Test gradient of x^2 + 2x + 1
        let x = backend.scalar(3.0);
        let x = backend.requires_grad(x);

        let x_squared = backend.mul(&x, &x);
        let two_x = backend.mul(&backend.scalar(2.0), &x);
        let one = backend.scalar(1.0);

        let y = backend.add(&backend.add(&x_squared, &two_x), &one);

        let grads = backend.backward(y);
        let dx = backend.grad(&grads, &x).unwrap();

        // dy/dx = 2x + 2 = 8 at x=3
        assert!((dx.as_scalar() - 8.0).abs() < 1e-5);
    }

    #[test]
    fn test_gradient_of_exp() {
        let backend = UnifiedBurnBackend::<TestBackend>::new();

        // Test gradient of exp(x^2)
        let x = backend.scalar(2.0);
        let x = backend.requires_grad(x);

        let x_squared = backend.mul(&x, &x);
        let f = backend.exp(&x_squared);

        let grads = backend.backward(f.clone());
        let df_dx = backend.grad(&grads, &x).unwrap();

        // df/dx = 2x * exp(x^2) at x=2 = 4 * exp(4)
        let expected = 4.0 * 4.0_f64.exp();
        assert!((df_dx.as_scalar() - expected).abs() / expected < 1e-3);
    }

    #[test]
    fn test_gradient_of_vector_operations() {
        let backend = UnifiedBurnBackend::<TestBackend>::new();

        // Create a vector that requires grad
        let x = backend.from_slice(&[1.0, 2.0, 3.0], &[3]);
        let x = backend.requires_grad(x);

        // Compute sum of squares
        let x_squared = backend.mul(&x, &x);
        let sum = backend.sum(&x_squared, None);

        // Backward pass
        let grads = backend.backward(sum);

        // Get gradient: d(sum(x^2))/dx = 2x
        let dx = backend.grad(&grads, &x).unwrap();
        let grad_values = dx.to_vec();

        assert!((grad_values[0] - 2.0).abs() < 1e-5);
        assert!((grad_values[1] - 4.0).abs() < 1e-5);
        assert!((grad_values[2] - 6.0).abs() < 1e-5);
    }
}
