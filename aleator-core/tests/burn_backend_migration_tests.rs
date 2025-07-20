//! Tests for UnifiedBurnBackend migration to unified architecture

#![cfg(feature = "burn-backend")]

use aleator_core::backend::burn::{GradientBackend, UnifiedBurnBackend};
use aleator_core::backend::{ComputeBackend, TensorOps};
use burn_autodiff::Autodiff;
use burn_ndarray::NdArray;
#[cfg(all(feature = "wgpu", feature = "burn-wgpu"))]
use burn_wgpu::Wgpu;

type TestBackend = NdArray;
type TestAutodiffBackend = Autodiff<NdArray>;

#[cfg(all(feature = "wgpu", feature = "burn-wgpu"))]
type TestGpuBackend = Wgpu;

#[test]
fn test_scalar_operations() {
    let backend = UnifiedBurnBackend::<TestBackend>::new();

    // Test scalar arithmetic
    let a = backend.scalar(2.0);
    let b = backend.scalar(3.0);

    let sum = backend.add(&a, &b);
    assert!((sum.as_scalar() - 5.0).abs() < 1e-5);

    let prod = backend.mul(&a, &b);
    assert!((prod.as_scalar() - 6.0).abs() < 1e-5);

    let quot = backend.div(&b, &a);
    assert!((quot.as_scalar() - 1.5).abs() < 1e-5);
}

#[test]
fn test_mathematical_functions() {
    let backend = UnifiedBurnBackend::<TestBackend>::new();

    let x = backend.scalar(2.0);

    let exp_x = backend.exp(&x);
    assert!((exp_x.as_scalar() - 2.0_f64.exp()).abs() < 1e-5);

    let log_x = backend.log(&x);
    assert!((log_x.as_scalar() - 2.0_f64.ln()).abs() < 1e-5);

    let sqrt_x = backend.sqrt(&x);
    assert!((sqrt_x.as_scalar() - 2.0_f64.sqrt()).abs() < 1e-5);
}

#[test]
fn test_broadcasting() {
    let backend = UnifiedBurnBackend::<TestBackend>::new();

    // Scalar + Vector
    let scalar = backend.scalar(10.0);
    let vector = backend.create_from_slice(&[1.0, 2.0, 3.0], &[3]);

    let result = backend.add(&scalar, &vector);
    assert_eq!(result.shape(), &[3]);

    let values = result.to_vec();
    assert!((values[0] - 11.0).abs() < 1e-5);
    assert!((values[1] - 12.0).abs() < 1e-5);
    assert!((values[2] - 13.0).abs() < 1e-5);
}

#[test]
fn test_reductions() {
    let backend = UnifiedBurnBackend::<TestBackend>::new();

    let tensor = backend.create_from_slice(&[1.0, 2.0, 3.0, 4.0], &[4]);

    // Sum all elements
    let sum = backend.sum(&tensor, None);
    assert!(sum.is_scalar());
    assert!((sum.as_scalar() - 10.0).abs() < 1e-5);

    // Mean
    let mean = backend.mean(&tensor, None);
    assert!(mean.is_scalar());
    assert!((mean.as_scalar() - 2.5).abs() < 1e-5);

    // Max/Min
    let max = backend.max(&tensor, None);
    assert!((max.as_scalar() - 4.0).abs() < 1e-5);

    let min = backend.min(&tensor, None);
    assert!((min.as_scalar() - 1.0).abs() < 1e-5);
}

#[test]
fn test_gradients() {
    let backend = UnifiedBurnBackend::<TestAutodiffBackend>::new();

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
fn test_shape_operations() {
    let backend = UnifiedBurnBackend::<TestBackend>::new();

    let tensor = backend.create_from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);

    // Reshape
    let reshaped = backend.reshape(&tensor, &[4]);
    assert_eq!(reshaped.shape(), &[4]);

    // Transpose
    let transposed = backend.transpose(&tensor);
    assert_eq!(transposed.shape(), &[2, 2]);

    // Squeeze/Unsqueeze
    let vector = backend.create_from_slice(&[1.0, 2.0, 3.0], &[3]);
    let unsqueezed = backend.unsqueeze(&vector, 0);
    assert_eq!(unsqueezed.shape(), &[1, 3]);

    let squeezed = backend.squeeze(&unsqueezed, Some(0));
    assert_eq!(squeezed.shape(), &[3]);
}

#[cfg(all(feature = "wgpu", feature = "burn-wgpu"))]
#[test]
fn test_gpu_cpu_consistency() {
    // Test that GPU backend gives same results as CPU
    let gpu_backend = UnifiedBurnBackend::<TestGpuBackend>::new();
    let cpu_backend = UnifiedBurnBackend::<TestBackend>::new();

    let data = vec![1.0, 2.0, 3.0, 4.0];

    let gpu_tensor = gpu_backend.create_from_slice(&data, &[2, 2]);
    let cpu_tensor = cpu_backend.create_from_slice(&data, &[2, 2]);

    let gpu_sum = gpu_backend.sum(&gpu_tensor, None);
    let cpu_sum = cpu_backend.sum(&cpu_tensor, None);

    assert!((gpu_sum.as_scalar() - cpu_sum.as_scalar()).abs() < 1e-4);
}

#[test]
fn test_numerical_accuracy() {
    let backend = UnifiedBurnBackend::<TestBackend>::new();

    // Test transcendental functions
    for x in [0.1f64, 0.5, 1.0, 2.0, 10.0] {
        let tensor = backend.scalar(x);

        let exp_result = backend.exp(&tensor).as_scalar();
        let exp_expected = x.exp();
        let exp_error = if exp_expected.abs() > 1.0 {
            // Use relative error for large values
            ((exp_result - exp_expected) / exp_expected).abs()
        } else {
            // Use absolute error for small values
            (exp_result - exp_expected).abs()
        };
        assert!(
            exp_error < 1e-4,
            "exp({}) failed: {} vs {} (error: {})",
            x,
            exp_result,
            exp_expected,
            exp_error
        );

        let log_result = backend.log(&tensor).as_scalar();
        assert!(
            (log_result - x.ln()).abs() < 1e-4,
            "log({}) failed: {} vs {}",
            x,
            log_result,
            x.ln()
        );

        let sin_result = backend.sin(&tensor).as_scalar();
        assert!(
            (sin_result - x.sin()).abs() < 1e-4,
            "sin({}) failed: {} vs {}",
            x,
            sin_result,
            x.sin()
        );

        let cos_result = backend.cos(&tensor).as_scalar();
        assert!(
            (cos_result - x.cos()).abs() < 1e-4,
            "cos({}) failed: {} vs {}",
            x,
            cos_result,
            x.cos()
        );
    }
}

#[test]
fn test_gradient_correctness() {
    let backend = UnifiedBurnBackend::<TestAutodiffBackend>::new();

    // Test gradient of complex function
    let x = backend.scalar(2.0);
    let x = backend.requires_grad(x);

    // f(x) = exp(x^2)
    let x_squared = backend.mul(&x, &x);
    let f = backend.exp(&x_squared);

    let grads = backend.backward(f.clone());
    let df_dx = backend.grad(&grads, &x).unwrap();

    // df/dx = 2x * exp(x^2) at x=2 = 4 * exp(4)
    let expected = 4.0 * 4.0_f64.exp();
    assert!((df_dx.as_scalar() - expected).abs() / expected < 1e-4);
}

#[test]
fn test_comparison_consistency() {
    let backend = UnifiedBurnBackend::<TestBackend>::new();

    let a = backend.scalar(2.0);
    let b = backend.scalar(3.0);

    // Test gt
    let gt_result = backend.gt(&b, &a);
    assert!((gt_result.as_scalar() - 1.0).abs() < 1e-5);

    let gt_false = backend.gt(&a, &b);
    assert!((gt_false.as_scalar() - 0.0).abs() < 1e-5);

    // Test lt
    let lt_result = backend.lt(&a, &b);
    assert!((lt_result.as_scalar() - 1.0).abs() < 1e-5);

    // Test eq
    let eq_result = backend.eq(&a, &a);
    assert!((eq_result.as_scalar() - 1.0).abs() < 1e-5);

    let eq_false = backend.eq(&a, &b);
    assert!((eq_false.as_scalar() - 0.0).abs() < 1e-5);
}

#[test]
fn test_matrix_operations() {
    let backend = UnifiedBurnBackend::<TestBackend>::new();

    // Test matrix multiplication
    let a = backend.create_from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let b = backend.create_from_slice(&[5.0, 6.0, 7.0, 8.0], &[2, 2]);

    let c = backend.matmul(&a, &b);
    assert_eq!(c.shape(), &[2, 2]);

    let result = c.to_vec();
    // [1 2] * [5 6] = [1*5+2*7  1*6+2*8] = [19 22]
    // [3 4]   [7 8]   [3*5+4*7  3*6+4*8]   [43 50]
    assert!((result[0] - 19.0).abs() < 1e-5);
    assert!((result[1] - 22.0).abs() < 1e-5);
    assert!((result[2] - 43.0).abs() < 1e-5);
    assert!((result[3] - 50.0).abs() < 1e-5);
}

#[test]
fn test_utility_functions() {
    let backend = UnifiedBurnBackend::<TestBackend>::new();

    // Test is_finite
    let finite_tensor = backend.scalar(1.0);
    assert!(backend.is_finite(&finite_tensor));

    // Test has_nan - Note: We can't easily create NaN in Burn without special handling
    let normal_tensor = backend.scalar(1.0);
    assert!(!backend.has_nan(&normal_tensor));
}

#[test]
fn test_vector_gradient_propagation() {
    let backend = UnifiedBurnBackend::<TestAutodiffBackend>::new();

    // Test gradient propagation through vector operations
    let x = backend.create_from_slice(&[1.0, 2.0, 3.0], &[3]);
    let x = backend.requires_grad(x);

    // Element-wise square
    let x_squared = backend.mul(&x, &x);

    // Sum to get scalar output
    let sum = backend.sum(&x_squared, None);

    // Backward pass
    let grads = backend.backward(sum);
    let dx = backend.grad(&grads, &x).unwrap();

    // d(sum(x^2))/dx = 2x
    let grad_values = dx.to_vec();
    assert!((grad_values[0] - 2.0).abs() < 1e-5);
    assert!((grad_values[1] - 4.0).abs() < 1e-5);
    assert!((grad_values[2] - 6.0).abs() < 1e-5);
}

#[test]
fn test_backend_conversion_compatibility() {
    let backend = UnifiedBurnBackend::<TestBackend>::new();
    let native = aleator_core::backend::native::NativeBackend::<f64>::new();

    // Create equivalent tensors in both backends
    let data = vec![1.0, 2.0, 3.0, 4.0];
    let shape = vec![2, 2];

    let burn_tensor = backend.create_from_slice(&data, &shape);
    let native_tensor = native.from_slice(&data, &shape);

    // Test that they have the same properties
    assert_eq!(burn_tensor.shape(), native_tensor.shape());
    assert_eq!(burn_tensor.numel(), native_tensor.numel());

    // Test operations give same results
    let burn_sum = backend.sum(&burn_tensor, None);
    let native_sum = native.sum(&native_tensor, None);

    assert!((burn_sum.as_scalar() - native_sum.as_scalar()).abs() < 1e-5);
}
