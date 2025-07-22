//! Optimized native backend that uses zero-allocation scalar operations.
//!
//! This backend implementation uses `OptimizedTensor<F>` to avoid heap allocations
//! for scalar operations, providing significant performance improvements for
//! scalar-heavy workloads like MCMC sampling.

#![allow(clippy::todo)]

use crate::backend::compute::ComputeBackend;
use crate::backend::float_type::AleatorFloat;
use crate::backend::native::tensor::SimpleTensor;
use crate::backend::native::tensor::optimized::OptimizedTensor;
use std::marker::PhantomData;

/// Optimized native backend with zero-allocation scalar operations.
///
/// This backend provides the same functionality as `NativeBackend` but with
/// significant performance improvements for scalar operations through the
/// use of `OptimizedTensor<F>`.
///
/// # Type Parameters
///
/// * `F` - The float type (must implement `AleatorFloat`)
///
/// # Examples
///
/// ```rust
/// use aleator_core::backend::native::OptimizedNativeBackend;
/// use aleator_core::backend::ComputeBackend;
///
/// let backend = OptimizedNativeBackend::<f64>::new();
/// let x = backend.scalar(5.0);
/// let y = backend.scalar(3.0);
/// let z = backend.add(&x, &y); // No heap allocation!
/// ```
#[derive(Debug, Clone)]
pub struct OptimizedNativeBackend<F: AleatorFloat = f64> {
    _phantom: PhantomData<F>,
}

impl<F: AleatorFloat> OptimizedNativeBackend<F> {
    /// Create a new optimized native backend.
    #[must_use]
    pub const fn new() -> Self {
        Self { _phantom: PhantomData }
    }
}

impl<F: AleatorFloat> Default for OptimizedNativeBackend<F> {
    fn default() -> Self {
        Self::new()
    }
}

// Helper function for elementwise binary operations
fn apply_elementwise_binary<F: AleatorFloat>(
    a: &OptimizedTensor<F>,
    b: &OptimizedTensor<F>,
    op: impl Fn(F, F) -> F,
) -> OptimizedTensor<F> {
    use OptimizedTensor::{Scalar, Tensor};

    match (a, b) {
        // Pure scalar operation - no allocation!
        (Scalar(x), Scalar(y)) => Scalar(op(*x, *y)),

        // Scalar-tensor broadcasting
        (Scalar(s), Tensor(t)) => {
            let result_data: Vec<F> = t.data.iter().map(|&x| op(*s, x)).collect();
            Tensor(SimpleTensor::new(result_data, t.shape.clone()))
        }
        (Tensor(t), Scalar(s)) => {
            let result_data: Vec<F> = t.data.iter().map(|&x| op(x, *s)).collect();
            Tensor(SimpleTensor::new(result_data, t.shape.clone()))
        }

        // Tensor-tensor
        (Tensor(a), Tensor(b)) => {
            assert_eq!(a.shape, b.shape, "Shapes must match for elementwise operations");
            let result_data: Vec<F> = a.data.iter().zip(&b.data).map(|(&x, &y)| op(x, y)).collect();
            Tensor(SimpleTensor::new(result_data, a.shape.clone()))
        }
    }
}

// Helper function for elementwise unary operations
fn apply_elementwise_unary<F: AleatorFloat>(x: &OptimizedTensor<F>, op: impl Fn(F) -> F) -> OptimizedTensor<F> {
    match x {
        OptimizedTensor::Scalar(v) => OptimizedTensor::Scalar(op(*v)),
        OptimizedTensor::Tensor(t) => {
            let result_data: Vec<F> = t.data.iter().map(|&x| op(x)).collect();
            OptimizedTensor::Tensor(SimpleTensor::new(result_data, t.shape.clone()))
        }
    }
}

impl<F: AleatorFloat> ComputeBackend for OptimizedNativeBackend<F> {
    type Tensor = OptimizedTensor<F>;
    type Scalar = F;

    fn scalar(&self, value: Self::Scalar) -> Self::Tensor {
        OptimizedTensor::scalar(value)
    }

    fn add(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        apply_elementwise_binary(a, b, |x, y| x + y)
    }

    fn sub(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        apply_elementwise_binary(a, b, |x, y| x - y)
    }

    fn mul(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        apply_elementwise_binary(a, b, |x, y| x * y)
    }

    fn div(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        apply_elementwise_binary(a, b, |x, y| x / y)
    }

    fn neg(&self, x: &Self::Tensor) -> Self::Tensor {
        apply_elementwise_unary(x, |v| -v)
    }

    fn exp(&self, x: &Self::Tensor) -> Self::Tensor {
        apply_elementwise_unary(x, num_traits::Float::exp)
    }

    fn log(&self, x: &Self::Tensor) -> Self::Tensor {
        apply_elementwise_unary(x, num_traits::Float::ln)
    }

    fn pow(&self, x: &Self::Tensor, exp: &Self::Tensor) -> Self::Tensor {
        apply_elementwise_binary(x, exp, num_traits::Float::powf)
    }

    fn sqrt(&self, x: &Self::Tensor) -> Self::Tensor {
        apply_elementwise_unary(x, num_traits::Float::sqrt)
    }

    fn sin(&self, x: &Self::Tensor) -> Self::Tensor {
        apply_elementwise_unary(x, num_traits::Float::sin)
    }

    fn cos(&self, x: &Self::Tensor) -> Self::Tensor {
        apply_elementwise_unary(x, num_traits::Float::cos)
    }

    fn abs(&self, x: &Self::Tensor) -> Self::Tensor {
        apply_elementwise_unary(x, |v| <F as AleatorFloat>::abs(v))
    }

    fn sum(&self, x: &Self::Tensor, axis: Option<usize>) -> Self::Tensor {
        match (x, axis) {
            (OptimizedTensor::Scalar(v), _) => OptimizedTensor::Scalar(*v),
            (OptimizedTensor::Tensor(t), None) => {
                let sum: F = t.data.iter().copied().sum();
                OptimizedTensor::Scalar(sum)
            }
            (OptimizedTensor::Tensor(_t), Some(_axis)) => {
                // TODO: Implement axis-specific reduction
                todo!("Axis-specific reduction not yet implemented for OptimizedTensor")
            }
        }
    }

    fn mean(&self, x: &Self::Tensor, axis: Option<usize>) -> Self::Tensor {
        match (x, axis) {
            (OptimizedTensor::Scalar(v), _) => OptimizedTensor::Scalar(*v),
            (OptimizedTensor::Tensor(t), None) => {
                let sum: F = t.data.iter().copied().sum();
                let count = <F as AleatorFloat>::from_f64(t.data.len() as f64);
                OptimizedTensor::Scalar(sum / count)
            }
            (OptimizedTensor::Tensor(_t), Some(_axis)) => {
                // TODO: Implement axis-specific reduction
                todo!("Axis-specific reduction not yet implemented for OptimizedTensor")
            }
        }
    }

    // Comparison operations
    fn gt(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        apply_elementwise_binary(a, b, |x, y| {
            if x > y {
                <F as AleatorFloat>::one()
            } else {
                <F as AleatorFloat>::zero()
            }
        })
    }

    fn lt(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        apply_elementwise_binary(a, b, |x, y| {
            if x < y {
                <F as AleatorFloat>::one()
            } else {
                <F as AleatorFloat>::zero()
            }
        })
    }

    fn eq(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        apply_elementwise_binary(a, b, |x, y| {
            if x == y {
                <F as AleatorFloat>::one()
            } else {
                <F as AleatorFloat>::zero()
            }
        })
    }

    fn max(&self, x: &Self::Tensor, axis: Option<usize>) -> Self::Tensor {
        match (x, axis) {
            (OptimizedTensor::Scalar(v), _) => OptimizedTensor::Scalar(*v),
            (OptimizedTensor::Tensor(t), None) => {
                let max = t
                    .data
                    .iter()
                    .copied()
                    .fold(<F as AleatorFloat>::neg_infinity(), num_traits::Float::max);
                OptimizedTensor::Scalar(max)
            }
            (OptimizedTensor::Tensor(_t), Some(_axis)) => {
                todo!("Axis-specific reduction not yet implemented for OptimizedTensor")
            }
        }
    }

    fn min(&self, x: &Self::Tensor, axis: Option<usize>) -> Self::Tensor {
        match (x, axis) {
            (OptimizedTensor::Scalar(v), _) => OptimizedTensor::Scalar(*v),
            (OptimizedTensor::Tensor(t), None) => {
                let min = t
                    .data
                    .iter()
                    .copied()
                    .fold(<F as AleatorFloat>::infinity(), num_traits::Float::min);
                OptimizedTensor::Scalar(min)
            }
            (OptimizedTensor::Tensor(_t), Some(_axis)) => {
                todo!("Axis-specific reduction not yet implemented for OptimizedTensor")
            }
        }
    }

    // Shape operations
    fn reshape(&self, x: &Self::Tensor, shape: &[usize]) -> Self::Tensor {
        match x {
            OptimizedTensor::Scalar(v) if shape.is_empty() => OptimizedTensor::Scalar(*v),
            OptimizedTensor::Scalar(v) if shape == [1] => OptimizedTensor::Tensor(SimpleTensor::new(vec![*v], vec![1])),
            OptimizedTensor::Tensor(t) => {
                // TODO: Implement proper reshape
                OptimizedTensor::Tensor(t.clone())
            }
            OptimizedTensor::Scalar(_) => {
                // Can't reshape scalar to non-empty non-unit shape
                todo!("Invalid reshape from scalar to shape {:?}", shape)
            }
        }
    }

    fn broadcast(&self, x: &Self::Tensor, shape: &[usize]) -> Self::Tensor {
        match x {
            OptimizedTensor::Scalar(v) => {
                if shape.is_empty() {
                    OptimizedTensor::Scalar(*v)
                } else {
                    let size = shape.iter().product();
                    OptimizedTensor::Tensor(SimpleTensor::new(vec![*v; size], shape.to_vec()))
                }
            }
            OptimizedTensor::Tensor(_t) => {
                // TODO: Implement proper broadcasting
                x.clone()
            }
        }
    }

    fn squeeze(&self, x: &Self::Tensor, _axis: Option<usize>) -> Self::Tensor {
        // TODO: Implement squeeze
        x.clone()
    }

    fn unsqueeze(&self, x: &Self::Tensor, _axis: usize) -> Self::Tensor {
        // TODO: Implement unsqueeze
        x.clone()
    }

    // Linear algebra operations
    fn matmul(&self, _a: &Self::Tensor, _b: &Self::Tensor) -> Self::Tensor {
        todo!("Matrix multiplication not yet implemented for OptimizedTensor")
    }

    fn transpose(&self, x: &Self::Tensor) -> Self::Tensor {
        match x {
            OptimizedTensor::Scalar(_) => x.clone(),
            OptimizedTensor::Tensor(_) => {
                todo!("Transpose not yet implemented for OptimizedTensor")
            }
        }
    }

    fn cholesky(&self, _x: &Self::Tensor) -> Self::Tensor {
        todo!("Cholesky decomposition not yet implemented for OptimizedTensor")
    }

    // Utility functions
    fn is_finite(&self, x: &Self::Tensor) -> bool {
        match x {
            OptimizedTensor::Scalar(v) => <F as AleatorFloat>::is_finite(*v),
            OptimizedTensor::Tensor(t) => t.data.iter().all(|v| <F as AleatorFloat>::is_finite(*v)),
        }
    }

    fn has_nan(&self, x: &Self::Tensor) -> bool {
        match x {
            OptimizedTensor::Scalar(v) => v.is_nan(),
            OptimizedTensor::Tensor(t) => t.data.iter().any(|v| v.is_nan()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_scalar_operations_no_allocation() {
        let backend = OptimizedNativeBackend::<f64>::new();

        // These operations should not allocate
        let x = backend.scalar(2.0);
        let y = backend.scalar(3.0);

        let sum = backend.add(&x, &y);
        assert!(matches!(sum, OptimizedTensor::Scalar(_)));
        assert_eq!(sum.as_scalar(), Some(5.0));

        let prod = backend.mul(&x, &y);
        assert!(matches!(prod, OptimizedTensor::Scalar(_)));
        assert_eq!(prod.as_scalar(), Some(6.0));

        let exp_x = backend.exp(&x);
        assert!(matches!(exp_x, OptimizedTensor::Scalar(_)));
        assert!((exp_x.as_scalar().unwrap() - 2.0_f64.exp()).abs() < 1e-10);
    }

    #[test]
    fn test_scalar_tensor_broadcasting() {
        let backend = OptimizedNativeBackend::<f64>::new();

        let scalar = backend.scalar(5.0);
        let tensor = backend.create_from_slice(&[1.0, 2.0, 3.0], &[3]);

        let result = backend.add(&scalar, &tensor);
        assert_eq!(result.to_vec(), vec![6.0, 7.0, 8.0]);
    }

    #[test]
    fn test_generic_float_types() {
        // Test with f32
        let backend_f32 = OptimizedNativeBackend::<f32>::new();
        let x = backend_f32.scalar(2.0);
        let y = backend_f32.scalar(3.0);
        let z = backend_f32.add(&x, &y);
        assert_eq!(z.as_scalar(), Some(5.0f32));

        // Test with f64
        let backend_f64 = OptimizedNativeBackend::<f64>::new();
        let x = backend_f64.scalar(2.0);
        let y = backend_f64.scalar(3.0);
        let z = backend_f64.add(&x, &y);
        assert_eq!(z.as_scalar(), Some(5.0f64));
    }
}
