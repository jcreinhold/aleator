//! Differentiable parameter transforms using Burn tensors.
//!
//! This module provides transforms that work within Burn's autodiff computational graph,
//! enabling gradient-based HMC sampling for constrained parameters.

use aleator_core::backend::ComputeBackend;
use aleator_core::backend::burn::BurnBackend;
use burn::tensor::backend::AutodiffBackend;

/// Trait for transforms that work within Burn's autodiff graph
pub trait DifferentiableTransform<B: AutodiffBackend>: Send + Sync {
    /// Transform from constrained to unconstrained space using Burn operations
    fn transform(
        &self,
        constrained: <BurnBackend<B> as ComputeBackend>::Tensor,
    ) -> <BurnBackend<B> as ComputeBackend>::Tensor;

    /// Transform from unconstrained to constrained space using Burn operations
    fn inverse_transform(
        &self,
        unconstrained: <BurnBackend<B> as ComputeBackend>::Tensor,
    ) -> <BurnBackend<B> as ComputeBackend>::Tensor;

    /// Check if a value is in the valid constrained domain
    fn is_valid_constrained(&self, constrained: f64) -> bool;
}

/// Identity transform for unconstrained parameters
#[derive(Debug, Clone, Copy)]
pub struct DifferentiableIdentity;

impl<B: AutodiffBackend> DifferentiableTransform<B> for DifferentiableIdentity {
    fn transform(&self, constrained: BurnScalar<B>) -> BurnScalar<B> {
        constrained
    }

    fn inverse_transform(&self, unconstrained: BurnScalar<B>) -> BurnScalar<B> {
        unconstrained
    }

    fn is_valid_constrained(&self, _constrained: f64) -> bool {
        true
    }
}

/// Logit transform for (0,1) constrained parameters
#[derive(Debug, Clone, Copy)]
pub struct DifferentiableLogit;

impl DifferentiableLogit {
    const EPSILON: f64 = 1e-7;
}

impl<B: AutodiffBackend> DifferentiableTransform<B> for DifferentiableLogit {
    fn transform(&self, constrained: BurnScalar<B>) -> BurnScalar<B> {
        // logit(x) = log(x / (1 - x))
        // Use Burn operations to stay in the autodiff graph
        use burn::tensor::Tensor;

        let x = constrained.tensor().clone();

        // x' = clamp(x, epsilon, 1 - epsilon)
        let clamped = x.clamp(Self::EPSILON, 1.0 - Self::EPSILON);

        // log(x' / (1 - x'))
        let one = Tensor::<B, 1>::from_floats([1.0], &B::Device::default());
        let one_minus_clamped = one - clamped.clone();
        let ratio = clamped / one_minus_clamped;
        let result = ratio.log();

        BurnScalar::new(result)
    }

    fn inverse_transform(&self, unconstrained: BurnScalar<B>) -> BurnScalar<B> {
        // sigmoid(x) = 1 / (1 + exp(-x))
        use burn::tensor::Tensor;

        let x = unconstrained.tensor().clone();
        let neg_x = -x;
        let exp_neg_x = neg_x.exp();

        let one = Tensor::<B, 1>::from_floats([1.0], &B::Device::default());
        let result = one.clone() / (exp_neg_x + one);

        BurnScalar::new(result)
    }

    fn is_valid_constrained(&self, constrained: f64) -> bool {
        constrained > 0.0 && constrained < 1.0
    }
}

/// Log transform for positive constrained parameters
#[derive(Debug, Clone, Copy)]
pub struct DifferentiableLog;

impl DifferentiableLog {
    const EPSILON: f64 = 1e-10;
}

impl<B: AutodiffBackend> DifferentiableTransform<B> for DifferentiableLog {
    fn transform(&self, constrained: BurnScalar<B>) -> BurnScalar<B> {
        // log(x)
        let x = constrained.tensor().clone();
        // Clamp to avoid log(0)
        let clamped = x.clamp_min(Self::EPSILON);

        let result = clamped.log();

        BurnScalar::new(result)
    }

    fn inverse_transform(&self, unconstrained: BurnScalar<B>) -> BurnScalar<B> {
        // exp(x)
        let x = unconstrained.tensor().clone();
        let result = x.exp();

        BurnScalar::new(result)
    }

    fn is_valid_constrained(&self, constrained: f64) -> bool {
        constrained > 0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::prelude::Backend;
    use burn::tensor::{ElementConversion, Tensor};
    use burn_autodiff::Autodiff;
    use burn_ndarray::NdArray;

    type TestBackend = Autodiff<NdArray<f64>>;

    #[test]
    fn test_logit_transform_gradients_flow() {
        let transform = DifferentiableLogit;

        // Create a value that requires gradients
        let x =
            Tensor::<TestBackend, 1>::from_floats([0.7], &<TestBackend as Backend>::Device::default()).require_grad();
        let x_scalar = BurnScalar::new(x);

        // Transform and inverse transform
        let y = transform.transform(x_scalar.clone());
        let x_back = transform.inverse_transform(y);

        // Compute gradient - this should work because we stay in the autodiff graph
        let grads = x_back.tensor().backward();
        let grad = x_scalar.tensor().grad(&grads).expect("Gradient should exist");

        // Gradient should be approximately 1 (derivative of identity function)
        let grad_value: f64 = grad.into_scalar().elem();
        assert!((grad_value - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_log_transform_gradients_flow() {
        let transform = DifferentiableLog;

        // Create a value that requires gradients
        let x =
            Tensor::<TestBackend, 1>::from_floats([2.0], &<TestBackend as Backend>::Device::default()).require_grad();
        let x_scalar = BurnScalar::new(x);

        // Transform and inverse transform
        let y = transform.transform(x_scalar.clone());
        let x_back = transform.inverse_transform(y);

        // Compute gradient
        let grads = x_back.tensor().backward();
        let grad = x_scalar.tensor().grad(&grads).expect("Gradient should exist");

        // Gradient should be approximately 1
        let grad_value: f64 = grad.into_scalar().elem();
        assert!((grad_value - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_identity_transform_gradients_flow() {
        let transform = DifferentiableIdentity;

        // Create a value that requires gradients
        let x =
            Tensor::<TestBackend, 1>::from_floats([5.0], &<TestBackend as Backend>::Device::default()).require_grad();
        let x_scalar = BurnScalar::new(x);

        // Transform and inverse transform
        let y = transform.transform(x_scalar.clone());
        let x_back = transform.inverse_transform(y);

        // Compute gradient
        let grads = x_back.tensor().backward();
        let grad = x_scalar.tensor().grad(&grads).expect("Gradient should exist");

        // Gradient should be exactly 1
        let grad_value: f64 = grad.into_scalar().elem();
        assert!((grad_value - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_logit_transform_bounds() {
        let transform = DifferentiableLogit;

        // Test edge cases
        let near_zero = Tensor::<TestBackend, 1>::from_floats([1e-8], &<TestBackend as Backend>::Device::default());
        let near_one =
            Tensor::<TestBackend, 1>::from_floats([1.0 - 1e-8], &<TestBackend as Backend>::Device::default());

        let y_zero = transform.transform(BurnScalar::new(near_zero));
        let y_one = transform.transform(BurnScalar::new(near_one));

        // Should not produce NaN or infinity
        let val_zero: f64 = y_zero.into_tensor().into_scalar().elem();
        let val_one: f64 = y_one.into_tensor().into_scalar().elem();

        assert!(val_zero.is_finite());
        assert!(val_one.is_finite());
    }

    #[test]
    fn test_log_transform_bounds() {
        let transform = DifferentiableLog;

        // Test near-zero value
        let near_zero = Tensor::<TestBackend, 1>::from_floats([1e-11], &<TestBackend as Backend>::Device::default());
        let y = transform.transform(BurnScalar::new(near_zero));

        // Should not produce NaN or infinity
        let val: f64 = y.into_tensor().into_scalar().elem();
        assert!(val.is_finite());
    }

    #[test]
    fn test_transforms_roundtrip() {
        // Test that transform -> inverse_transform gives identity
        let test_values = [0.1, 0.5, 0.9];

        for &val in &test_values {
            // Logit transform
            let logit = DifferentiableLogit;
            let x = Tensor::<TestBackend, 1>::from_floats([val], &<TestBackend as Backend>::Device::default());
            let y = logit.transform(BurnScalar::new(x.clone()));
            let x_back = logit.inverse_transform(y);
            let recovered: f64 = x_back.into_tensor().into_scalar().elem();
            assert!(
                (recovered - val).abs() < 1e-6,
                "Logit roundtrip failed: {recovered} != {val}"
            );

            // Log transform
            let log = DifferentiableLog;
            let x = Tensor::<TestBackend, 1>::from_floats([val + 0.1], &<TestBackend as Backend>::Device::default());
            let y = log.transform(BurnScalar::new(x.clone()));
            let x_back = log.inverse_transform(y);
            let recovered: f64 = x_back.into_tensor().into_scalar().elem();
            assert!(
                (recovered - (val + 0.1)).abs() < 1e-6,
                "Log roundtrip failed: {} != {}",
                recovered,
                val + 0.1
            );
        }
    }
}
