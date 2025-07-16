//! Burn backend implementation for Aleator
//!
//! This module provides automatic differentiation capabilities through the Burn deep learning framework.
//! It extends Aleator's `ComputationBackend` trait system to support gradient computation
//! for advanced inference algorithms like HMC and NUTS.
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

use crate::backend::ComputationBackend;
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
    type Tensor = Tensor<B, 1>;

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
        Tensor::from_floats(values.as_slice(), &B::Device::default())
    }

    #[inline]
    fn tensor_to_scalars(tensor: &Self::Tensor) -> Vec<Self::Scalar> {
        let data = tensor.clone().into_data();
        let values: Vec<f64> = data
            .into_vec()
            .expect("Tensor data should be convertible to Vec")
            .into_iter()
            .map(|x: B::FloatElem| x.elem::<f64>())
            .collect();
        values.into_iter().map(Self::from_f64).collect()
    }

    #[inline]
    fn broadcast_scalar(scalar: &Self::Scalar, count: usize) -> Self::Tensor {
        let value = Self::to_f64(scalar);
        let values = vec![value; count];
        Tensor::from_floats(values.as_slice(), &B::Device::default())
    }

    #[inline]
    fn tensor_len(tensor: &Self::Tensor) -> usize {
        tensor.dims()[0]
    }

    #[inline]
    fn tensor_add(a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        a.clone() + b.clone()
    }

    #[inline]
    fn tensor_mul(a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        a.clone() * b.clone()
    }

    #[inline]
    fn tensor_mul_scalar(tensor: &Self::Tensor, scalar: &Self::Scalar) -> Self::Tensor {
        tensor.clone() * scalar.tensor.clone()
    }

    #[inline]
    fn tensor_add_scalar(tensor: &Self::Tensor, scalar: &Self::Scalar) -> Self::Tensor {
        tensor.clone() + scalar.tensor.clone()
    }

    #[inline]
    fn tensor_sum(tensor: &Self::Tensor) -> Self::Scalar {
        BurnScalar::new(tensor.clone().sum())
    }

    #[inline]
    fn tensor_exp(tensor: &Self::Tensor) -> Self::Tensor {
        tensor.clone().exp()
    }

    #[inline]
    fn tensor_log(tensor: &Self::Tensor) -> Self::Tensor {
        tensor.clone().log()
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
