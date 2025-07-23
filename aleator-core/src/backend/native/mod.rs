//! Native Rust backend using the new tensor-only architecture
//!
//! This backend provides pure Rust computation without external dependencies,
//! using only tensors internally (scalars are 0D tensors).

pub mod tensor;

pub use self::tensor::{BaseTensor, SimpleTensor};
use crate::backend::{ComputeBackend, TensorOps, float_type::AleatorFloat};
use num_traits::{Float, FloatConst, FromPrimitive, Signed, ToPrimitive};
use std::fmt::{self, Debug};
use std::marker::PhantomData;

/// Native Rust computation backend.
///
/// This backend uses `SimpleTensor` for all operations, with scalars
/// represented as 0D tensors. It provides CPU-only computation using
/// standard Rust numeric types.
///
/// # Type Parameters
///
/// - `F`: The floating-point type (f32 or f64)
///
/// # Examples
///
/// ```rust
/// use aleator_core::backend::{NativeBackend, ComputeBackend, TensorOps};
///
/// let backend = NativeBackend::<f64>::new();
/// let x = backend.scalar(2.0);
/// let y = backend.scalar(3.0);
/// let z = backend.add(&x, &y);
/// assert_eq!(z.as_scalar(), 5.0);
/// ```
#[derive(Clone)]
pub struct NativeBackend<F: Float = f64> {
    _phantom: PhantomData<F>,
}

impl<F: Float> NativeBackend<F> {
    /// Create a new native backend instance.
    pub const fn new() -> Self {
        Self { _phantom: PhantomData }
    }
}

impl<F> NativeBackend<F>
where
    F: Float + FromPrimitive + ToPrimitive + Debug + Send + Sync + 'static + AleatorFloat,
{
    /// Create a scalar (0D tensor) from a float value.
    pub const fn scalar(&self, value: F) -> SimpleTensor<F> {
        SimpleTensor::scalar(value)
    }

    /// Create a tensor from data slice with given shape.
    pub fn from_slice(&self, data: &[F], shape: &[usize]) -> SimpleTensor<F> {
        SimpleTensor::from_data(data, shape)
    }
}

impl<F: Float> Default for NativeBackend<F> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F: Float> Debug for NativeBackend<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "NativeBackend<{}>", std::any::type_name::<F>())
    }
}

// Helper trait for tensor operations that need numeric bounds
trait NativeFloat:
    Float
    + FloatConst
    + FromPrimitive
    + ToPrimitive
    + Signed
    + Debug
    + Send
    + Sync
    + 'static
    + std::iter::Sum
    + std::ops::AddAssign
    + AleatorFloat
{
}

impl NativeFloat for f32 {}
impl NativeFloat for f64 {}

impl<F> ComputeBackend for NativeBackend<F>
where
    F: NativeFloat,
{
    type Tensor = SimpleTensor<F>;
    type Scalar = F;

    // === Arithmetic Operations ===

    #[inline]
    fn add(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        apply_elementwise_binary(a, b, |x, y| x + y)
    }

    #[inline]
    fn sub(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        apply_elementwise_binary(a, b, |x, y| x - y)
    }

    #[inline]
    fn mul(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        apply_elementwise_binary(a, b, |x, y| x * y)
    }

    #[inline]
    fn div(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        apply_elementwise_binary(a, b, |x, y| x / y)
    }

    #[inline]
    fn neg(&self, x: &Self::Tensor) -> Self::Tensor {
        apply_elementwise_unary(x, |v| -v)
    }

    // === Mathematical Functions ===

    #[inline]
    fn exp(&self, x: &Self::Tensor) -> Self::Tensor {
        apply_elementwise_unary(x, F::exp)
    }

    #[inline]
    fn log(&self, x: &Self::Tensor) -> Self::Tensor {
        apply_elementwise_unary(x, F::ln)
    }

    #[inline]
    fn sqrt(&self, x: &Self::Tensor) -> Self::Tensor {
        apply_elementwise_unary(x, F::sqrt)
    }

    fn pow(&self, base: &Self::Tensor, exp: &Self::Tensor) -> Self::Tensor {
        apply_elementwise_binary(base, exp, F::powf)
    }

    #[inline]
    fn abs(&self, x: &Self::Tensor) -> Self::Tensor {
        apply_elementwise_unary(x, num_traits::Float::abs)
    }

    fn sin(&self, x: &Self::Tensor) -> Self::Tensor {
        apply_elementwise_unary(x, F::sin)
    }

    fn cos(&self, x: &Self::Tensor) -> Self::Tensor {
        apply_elementwise_unary(x, F::cos)
    }

    // === Comparison Operations ===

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

    // === Reduction Operations ===

    fn sum(&self, x: &Self::Tensor, axis: Option<usize>) -> Self::Tensor {
        match axis {
            None => {
                // Sum all elements to scalar
                let total: F = match x {
                    SimpleTensor::Scalar(v) => *v,
                    SimpleTensor::Tensor(t) => t.data.iter().copied().sum(),
                };
                SimpleTensor::scalar(total)
            }
            Some(axis) => reduce_along_axis(x, axis, |iter: &mut dyn Iterator<Item = &F>| iter.copied().sum()),
        }
    }

    fn mean(&self, x: &Self::Tensor, axis: Option<usize>) -> Self::Tensor {
        match axis {
            None => {
                // Mean of all elements
                let (sum, count) = match x {
                    SimpleTensor::Scalar(v) => (*v, 1),
                    SimpleTensor::Tensor(t) => {
                        let s: F = t.data.iter().copied().sum();
                        (s, t.numel())
                    }
                };
                let count_f = F::from_usize(count).expect("usize to F conversion");
                SimpleTensor::scalar(sum / count_f)
            }
            Some(axis) => reduce_along_axis(x, axis, |iter: &mut dyn Iterator<Item = &F>| {
                let values: Vec<F> = iter.copied().collect();
                let sum: F = values.iter().copied().sum();
                let count = F::from_usize(values.len()).expect("usize to F conversion");
                sum / count
            }),
        }
    }

    fn max(&self, x: &Self::Tensor, axis: Option<usize>) -> Self::Tensor {
        match axis {
            None => {
                // Max of all elements
                let max = match x {
                    SimpleTensor::Scalar(v) => *v,
                    SimpleTensor::Tensor(t) => t.data.iter().copied().fold(<F as Float>::neg_infinity(), F::max),
                };
                SimpleTensor::scalar(max)
            }
            Some(axis) => reduce_along_axis(x, axis, |iter: &mut dyn Iterator<Item = &F>| {
                iter.copied().fold(<F as Float>::neg_infinity(), F::max)
            }),
        }
    }

    fn min(&self, x: &Self::Tensor, axis: Option<usize>) -> Self::Tensor {
        match axis {
            None => {
                // Min of all elements
                let min = match x {
                    SimpleTensor::Scalar(v) => *v,
                    SimpleTensor::Tensor(t) => t.data.iter().copied().fold(<F as Float>::infinity(), F::min),
                };
                SimpleTensor::scalar(min)
            }
            Some(axis) => reduce_along_axis(x, axis, |iter: &mut dyn Iterator<Item = &F>| {
                iter.copied().fold(<F as Float>::infinity(), F::min)
            }),
        }
    }

    // === Shape Operations ===

    fn reshape(&self, x: &Self::Tensor, shape: &[usize]) -> Self::Tensor {
        use self::tensor::shape_ops::ShapeOperations;
        ShapeOperations::reshape(x, shape)
    }

    fn broadcast(&self, x: &Self::Tensor, shape: &[usize]) -> Self::Tensor {
        use self::tensor::shape_ops::ShapeOperations;
        ShapeOperations::broadcast(x, shape)
    }

    fn squeeze(&self, x: &Self::Tensor, axis: Option<usize>) -> Self::Tensor {
        use self::tensor::shape_ops::ShapeOperations;
        match axis {
            None => ShapeOperations::squeeze(x),
            Some(axis) => match x {
                SimpleTensor::Scalar(_) => x.clone(),
                SimpleTensor::Tensor(t) => {
                    let mut new_shape = t.shape.clone();
                    if axis < new_shape.len() && new_shape[axis] == 1 {
                        new_shape.remove(axis);
                        SimpleTensor::from_slice(&t.data, &new_shape)
                    } else {
                        x.clone()
                    }
                }
            },
        }
    }

    fn unsqueeze(&self, x: &Self::Tensor, axis: usize) -> Self::Tensor {
        use self::tensor::shape_ops::ShapeOperations;
        ShapeOperations::unsqueeze(x, axis)
    }

    // === Linear Algebra ===

    fn matmul(&self, a: &Self::Tensor, b: &Self::Tensor) -> Self::Tensor {
        use self::tensor::linalg::LinearAlgebra;
        LinearAlgebra::matmul(a, b)
    }

    fn transpose(&self, x: &Self::Tensor) -> Self::Tensor {
        use self::tensor::shape_ops::ShapeOperations;
        ShapeOperations::transpose(x)
    }

    fn cholesky(&self, x: &Self::Tensor) -> Self::Tensor {
        use self::tensor::linalg::LinearAlgebra;
        LinearAlgebra::cholesky(x)
    }

    // === Utility Functions ===

    fn is_finite(&self, x: &Self::Tensor) -> bool {
        match x {
            SimpleTensor::Scalar(v) => <F as AleatorFloat>::is_finite(*v),
            SimpleTensor::Tensor(t) => t.data.iter().all(|v| <F as AleatorFloat>::is_finite(*v)),
        }
    }

    fn has_nan(&self, x: &Self::Tensor) -> bool {
        match x {
            SimpleTensor::Scalar(v) => v.is_nan(),
            SimpleTensor::Tensor(t) => t.data.iter().any(|v| v.is_nan()),
        }
    }
}

// === Helper Functions ===

/// Apply a unary operation element-wise.
#[inline]
fn apply_elementwise_unary<F, Op>(tensor: &SimpleTensor<F>, op: Op) -> SimpleTensor<F>
where
    F: AleatorFloat,
    Op: Fn(F) -> F,
{
    match tensor {
        SimpleTensor::Scalar(v) => SimpleTensor::Scalar(op(*v)),
        SimpleTensor::Tensor(t) => {
            let result_data: Vec<F> = t.data.iter().map(|&x| op(x)).collect();
            SimpleTensor::Tensor(BaseTensor::new(result_data, t.shape.clone()))
        }
    }
}

/// Apply a binary operation element-wise with broadcasting.
#[inline]
fn apply_elementwise_binary<F, Op>(a: &SimpleTensor<F>, b: &SimpleTensor<F>, op: Op) -> SimpleTensor<F>
where
    F: AleatorFloat,
    Op: Fn(F, F) -> F,
{
    match (a, b) {
        // Pure scalar operation - no allocation!
        (SimpleTensor::Scalar(x), SimpleTensor::Scalar(y)) => SimpleTensor::Scalar(op(*x, *y)),

        // Scalar-tensor broadcasting
        (SimpleTensor::Scalar(s), SimpleTensor::Tensor(t)) => {
            let result_data: Vec<F> = t.data.iter().map(|&x| op(*s, x)).collect();
            SimpleTensor::Tensor(BaseTensor::new(result_data, t.shape.clone()))
        }
        (SimpleTensor::Tensor(t), SimpleTensor::Scalar(s)) => {
            let result_data: Vec<F> = t.data.iter().map(|&x| op(x, *s)).collect();
            SimpleTensor::Tensor(BaseTensor::new(result_data, t.shape.clone()))
        }

        // Tensor-tensor
        (SimpleTensor::Tensor(a_t), SimpleTensor::Tensor(b_t)) => {
            // Broadcast to common shape
            let result_shape = broadcast_shapes(&a_t.shape, &b_t.shape);
            let a_broadcast = broadcast_to(a, &result_shape);
            let b_broadcast = broadcast_to(b, &result_shape);

            match (&a_broadcast, &b_broadcast) {
                (SimpleTensor::Tensor(a_b), SimpleTensor::Tensor(b_b)) => {
                    let result_data: Vec<F> = a_b.data.iter().zip(&b_b.data).map(|(&x, &y)| op(x, y)).collect();
                    SimpleTensor::Tensor(BaseTensor::new(result_data, result_shape))
                }
                _ => unreachable!("broadcast_to should always return tensors for tensor inputs"),
            }
        }
    }
}

/// Compute the broadcast shape of two shapes.
fn broadcast_shapes(a: &[usize], b: &[usize]) -> Vec<usize> {
    use std::cmp::max;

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
            // For now, we'll use debug_assert to catch this in debug builds
            // In the future, this should return a Result
            debug_assert!(false, "Cannot broadcast shapes {a:?} and {b:?}");
            // In release builds, return the larger dimension as a fallback
            result.push(max(a_dim, b_dim));
        }
    }

    result.reverse();
    result
}

/// Broadcast tensor to target shape.
fn broadcast_to<F: AleatorFloat>(tensor: &SimpleTensor<F>, shape: &[usize]) -> SimpleTensor<F> {
    use self::tensor::shape_ops::ShapeOperations;
    ShapeOperations::broadcast(tensor, shape)
}

/// Reduce along a specific axis.
#[allow(clippy::panic)] // Panics for invalid operations are expected
fn reduce_along_axis<F, Op>(tensor: &SimpleTensor<F>, axis: usize, op: Op) -> SimpleTensor<F>
where
    F: AleatorFloat,
    Op: Fn(&mut dyn Iterator<Item = &F>) -> F,
{
    // Handle scalar tensors
    match tensor {
        SimpleTensor::Scalar(_v) => {
            // Can't reduce a scalar along any axis
            panic!("Cannot reduce scalar tensor along axis {axis}");
        }
        SimpleTensor::Tensor(t) => {
            assert!(axis < t.shape.len(), "Axis {axis} out of bounds");

            // Calculate result shape
            let mut result_shape = t.shape.clone();
            result_shape.remove(axis);

            // Calculate strides
            let mut strides = vec![1; t.shape.len()];
            for i in (0..t.shape.len() - 1).rev() {
                strides[i] = strides[i + 1] * t.shape[i + 1];
            }

            let result_size: usize = result_shape.iter().product::<usize>().max(1);
            let mut result_data = vec![<F as AleatorFloat>::zero(); result_size];

            // Iterate over result positions
            for (result_idx, result_elem) in result_data.iter_mut().enumerate() {
                let mut values = vec![];

                // Collect all values along the reduction axis
                for axis_val in 0..t.shape[axis] {
                    let mut tensor_idx = 0;
                    let mut temp_result_idx = result_idx;

                    for dim in (0..t.shape.len()).rev() {
                        if dim == axis {
                            tensor_idx += axis_val * strides[dim];
                        } else {
                            let dim_idx = if dim > axis { dim - 1 } else { dim };
                            let dim_size = result_shape.get(dim_idx).copied().unwrap_or(1);
                            if dim_size > 0 {
                                tensor_idx += (temp_result_idx % dim_size) * strides[dim];
                                temp_result_idx /= dim_size;
                            }
                        }
                    }

                    values.push(&t.data[tensor_idx]);
                }

                *result_elem = op(&mut values.iter().copied());
            }

            SimpleTensor::from_slice(&result_data, &result_shape)
        }
    }
}
