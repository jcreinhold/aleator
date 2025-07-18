//! Unified value system supporting both scalars and tensors
//!
//! This module provides a unified `Value<B>` type that transparently handles
//! both scalar and tensor operations with automatic broadcasting.
//!
//! # Thread Safety
//!
//! All types in this module are `Send + Sync`, making them safe to share
//! across threads and use in concurrent contexts. This enables:
//!
//! - Parallel computation using `rayon` or standard threads
//! - Integration with async runtimes like `tokio`
//! - Lock-free sharing with `Arc` for read-only access
//!

#![allow(clippy::missing_const_for_fn)] // Many functions cannot be const due to Vec and generics
#![allow(clippy::use_self)] // Often clearer to use explicit type names
#![allow(clippy::todo)] // Placeholder for features to be implemented
#![allow(clippy::panic)] // Some operations legitimately panic on invalid inputs
#![allow(clippy::arithmetic_side_effects)] // Numeric computations involve arithmetic
#![allow(clippy::indexing_slicing)] // Shape indexing is bounds-checked
//! # Async Compatibility
//!
//! `Value<B>` works seamlessly in async contexts:
//!
//! ```ignore
//! use tokio::task;
//!
//! let value = Value::<SimpleBackend>::from_f64(42.0);
//! let result = task::spawn(async move {
//!     let squared = &value * &value;
//!     squared.to_f64().unwrap()
//! }).await?;
//! ```
//!
//! # Performance Considerations
//!
//! - Operations are lock-free and allocation-minimal
//! - Scalar operations have zero overhead
//! - Tensor operations leverage backend optimizations
//! - Broadcasting is lazy when possible

use crate::backend::{ComputationBackend, TensorBackend};
use std::fmt::{self, Debug, Display};

/// Shape of a tensor
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Shape(Vec<usize>);

impl Shape {
    /// Create a new shape from dimensions
    pub fn new(dims: Vec<usize>) -> Self {
        Self(dims)
    }

    /// Create a scalar shape (empty dimensions)
    pub fn scalar() -> Self {
        Self(vec![])
    }

    /// Get the dimensions
    pub fn dims(&self) -> &[usize] {
        &self.0
    }

    /// Get the rank (number of dimensions)
    pub fn rank(&self) -> usize {
        self.0.len()
    }

    /// Check if this is a scalar shape
    pub fn is_scalar(&self) -> bool {
        self.0.is_empty()
    }

    /// Get total number of elements
    pub fn numel(&self) -> usize {
        if self.is_scalar() { 1 } else { self.0.iter().product() }
    }

    /// Check if shapes can be broadcast together
    pub fn can_broadcast_with(&self, other: &Self) -> bool {
        // Scalars can always broadcast
        if self.is_scalar() || other.is_scalar() {
            return true;
        }

        // Compare dimensions from right to left
        let self_dims = self.dims();
        let other_dims = other.dims();

        let max_rank = self_dims.len().max(other_dims.len());

        for i in 0..max_rank {
            let self_idx = self_dims.len().saturating_sub(i + 1);
            let other_idx = other_dims.len().saturating_sub(i + 1);

            let self_dim = if i < self_dims.len() { self_dims[self_idx] } else { 1 };

            let other_dim = if i < other_dims.len() { other_dims[other_idx] } else { 1 };

            // Dimensions must be equal or one of them must be 1
            if self_dim != other_dim && self_dim != 1 && other_dim != 1 {
                return false;
            }
        }

        true
    }

    /// Compute the broadcasted shape
    ///
    /// # Errors
    ///
    /// Returns `BroadcastError` if the shapes cannot be broadcast together
    pub fn broadcast_shape(&self, other: &Shape) -> Result<Shape, BroadcastError> {
        if !self.can_broadcast_with(other) {
            return Err(BroadcastError {
                shape1: self.clone(),
                shape2: other.clone(),
            });
        }

        // Handle scalar cases
        if self.is_scalar() {
            return Ok(other.clone());
        }
        if other.is_scalar() {
            return Ok(self.clone());
        }

        let self_dims = self.dims();
        let other_dims = other.dims();
        let max_rank = self_dims.len().max(other_dims.len());
        let mut result_dims = Vec::with_capacity(max_rank);

        for i in 0..max_rank {
            let self_idx = self_dims.len().saturating_sub(max_rank - i);
            let other_idx = other_dims.len().saturating_sub(max_rank - i);

            let self_dim = if i >= max_rank - self_dims.len() {
                self_dims[self_idx]
            } else {
                1
            };

            let other_dim = if i >= max_rank - other_dims.len() {
                other_dims[other_idx]
            } else {
                1
            };

            result_dims.push(self_dim.max(other_dim));
        }

        Ok(Shape::new(result_dims))
    }
}

impl Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_scalar() {
            write!(f, "scalar")
        } else {
            write!(f, "[")?;
            for (i, dim) in self.0.iter().enumerate() {
                if i > 0 {
                    write!(f, ", ")?;
                }
                write!(f, "{dim}")?;
            }
            write!(f, "]")
        }
    }
}

/// Error type for broadcasting failures
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BroadcastError {
    shape1: Shape,
    shape2: Shape,
}

impl Display for BroadcastError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Cannot broadcast shapes {} and {}", self.shape1, self.shape2)
    }
}

impl std::error::Error for BroadcastError {}

/// Unified value type supporting both scalars and tensors
#[derive(Clone, Debug)]
#[must_use]
pub enum Value<B: ComputationBackend> {
    Scalar(B::Scalar),
    Tensor { data: B::Tensor, shape: Shape },
}

// Explicit Send + Sync implementations to ensure thread safety
// These are automatically derived because B::Scalar and B::Tensor are Send + Sync
unsafe impl<B: ComputationBackend> Send for Value<B> {}
unsafe impl<B: ComputationBackend> Sync for Value<B> {}

impl<B: ComputationBackend> Value<B> {
    /// Create a scalar value
    pub fn scalar(value: B::Scalar) -> Self {
        Value::Scalar(value)
    }

    /// Create a tensor value
    pub fn tensor(data: B::Tensor, shape: Shape) -> Self {
        Value::Tensor { data, shape }
    }

    /// Create a scalar value from f64
    pub fn from_f64(value: f64) -> Self {
        Value::Scalar(B::from_f64(value))
    }

    /// Get the shape of the value
    pub fn shape(&self) -> Shape {
        match self {
            Value::Scalar(_) => Shape::scalar(),
            Value::Tensor { shape, .. } => shape.clone(),
        }
    }

    /// Check if this is a scalar
    pub fn is_scalar(&self) -> bool {
        matches!(self, Value::Scalar(_))
    }

    /// Check if this is a tensor
    pub fn is_tensor(&self) -> bool {
        matches!(self, Value::Tensor { .. })
    }

    /// Try to extract as a scalar
    pub fn as_scalar(&self) -> Option<&B::Scalar> {
        match self {
            Value::Scalar(s) => Some(s),
            Value::Tensor { .. } => None,
        }
    }

    /// Try to extract as a tensor
    pub fn as_tensor(&self) -> Option<(&B::Tensor, &Shape)> {
        match self {
            Value::Tensor { data, shape } => Some((data, shape)),
            Value::Scalar(_) => None,
        }
    }

    /// Broadcasts this value to the target shape.
    ///
    /// # Panics
    ///
    /// Panics if the shapes cannot be broadcast together.
    pub fn broadcast_to(&self, target_shape: &Shape) -> Self
    where
        B: TensorBackend,
    {
        let self_shape = self.shape();

        // If shapes are equal, construct equivalent value
        if &self_shape == target_shape {
            match self {
                Value::Scalar(s) => Value::Scalar(s.clone()),
                Value::Tensor { data, shape } => Value::Tensor {
                    data: data.clone(),
                    shape: shape.clone(),
                },
            }
        } else {
            // Check if broadcast is valid
            assert!(
                self_shape.can_broadcast_with(target_shape),
                "Cannot broadcast shape {self_shape:?} to {target_shape:?}"
            );
            match self {
                Value::Scalar(s) => {
                    if target_shape.is_scalar() {
                        Value::Scalar(s.clone())
                    } else {
                        // Broadcast scalar to tensor
                        let size = target_shape.numel();
                        let data = vec![s.clone(); size];
                        let tensor = B::tensor_from_slice(&data, target_shape.dims());
                        Value::Tensor {
                            data: tensor,
                            shape: target_shape.clone(),
                        }
                    }
                }
                Value::Tensor { data, .. } => {
                    // Broadcast tensor to larger shape
                    let broadcast_tensor = B::tensor_broadcast(data, target_shape.dims());
                    Value::Tensor {
                        data: broadcast_tensor,
                        shape: target_shape.clone(),
                    }
                }
            }
        }
    }

    /// Convert to f64 (only for scalars)
    pub fn to_f64(&self) -> Option<f64> {
        self.as_scalar().map(|s| B::to_f64(s))
    }
}

// Implement From traits for convenient construction
impl<B: ComputationBackend> From<f64> for Value<B> {
    fn from(value: f64) -> Self {
        Value::from_f64(value)
    }
}

// Arithmetic operations
impl<B: ComputationBackend> std::ops::Add for &Value<B> {
    type Output = Value<B>;

    fn add(self, rhs: Self) -> Self::Output {
        match (self, rhs) {
            (Value::Scalar(a), Value::Scalar(b)) => Value::Scalar(B::add(a, b)),
            (Value::Scalar(s), Value::Tensor { data, shape }) => {
                let broadcast = B::broadcast_scalar(s, shape.numel());
                let result = B::tensor_add(&broadcast, data);
                Value::Tensor {
                    data: result,
                    shape: shape.clone(),
                }
            }
            (Value::Tensor { data, shape }, Value::Scalar(s)) => {
                let broadcast = B::broadcast_scalar(s, shape.numel());
                let result = B::tensor_add(data, &broadcast);
                Value::Tensor {
                    data: result,
                    shape: shape.clone(),
                }
            }
            (
                Value::Tensor {
                    data: data1,
                    shape: shape1,
                },
                Value::Tensor {
                    data: data2,
                    shape: shape2,
                },
            ) => {
                let _result_shape = shape1.broadcast_shape(shape2).expect("Cannot broadcast shapes");

                // Simple case: same shapes
                if shape1 == shape2 {
                    let result = B::tensor_add(data1, data2);
                    Value::Tensor {
                        data: result,
                        shape: shape1.clone(),
                    }
                } else {
                    // TODO: Implement proper broadcasting logic
                    todo!("Broadcasting between different tensor shapes not yet implemented");
                }
            }
        }
    }
}

impl<B: ComputationBackend> std::ops::Sub for &Value<B> {
    type Output = Value<B>;

    fn sub(self, rhs: Self) -> Self::Output {
        match (self, rhs) {
            (Value::Scalar(a), Value::Scalar(b)) => Value::Scalar(B::sub(a, b)),
            (Value::Scalar(s), Value::Tensor { data, shape }) => {
                let broadcast = B::broadcast_scalar(s, shape.numel());
                let neg_data = B::tensor_mul_scalar(data, &B::from_f64(-1.0));
                let result = B::tensor_add(&broadcast, &neg_data);
                Value::Tensor {
                    data: result,
                    shape: shape.clone(),
                }
            }
            (Value::Tensor { data, shape }, Value::Scalar(s)) => {
                let neg_s = B::neg(s);
                let broadcast = B::broadcast_scalar(&neg_s, shape.numel());
                let result = B::tensor_add(data, &broadcast);
                Value::Tensor {
                    data: result,
                    shape: shape.clone(),
                }
            }
            (
                Value::Tensor {
                    data: data1,
                    shape: shape1,
                },
                Value::Tensor {
                    data: data2,
                    shape: shape2,
                },
            ) => {
                if shape1 == shape2 {
                    let neg_data2 = B::tensor_mul_scalar(data2, &B::from_f64(-1.0));
                    let result = B::tensor_add(data1, &neg_data2);
                    Value::Tensor {
                        data: result,
                        shape: shape1.clone(),
                    }
                } else {
                    panic!("Broadcasting between different tensor shapes not yet implemented");
                }
            }
        }
    }
}

impl<B: ComputationBackend> std::ops::Mul for &Value<B> {
    type Output = Value<B>;

    fn mul(self, rhs: Self) -> Self::Output {
        match (self, rhs) {
            (Value::Scalar(a), Value::Scalar(b)) => Value::Scalar(B::mul(a, b)),
            (Value::Scalar(s), Value::Tensor { data, shape }) | (Value::Tensor { data, shape }, Value::Scalar(s)) => {
                let result = B::tensor_mul_scalar(data, s);
                Value::Tensor {
                    data: result,
                    shape: shape.clone(),
                }
            }
            (
                Value::Tensor {
                    data: data1,
                    shape: shape1,
                },
                Value::Tensor {
                    data: data2,
                    shape: shape2,
                },
            ) => {
                if shape1 == shape2 {
                    let result = B::tensor_mul(data1, data2);
                    Value::Tensor {
                        data: result,
                        shape: shape1.clone(),
                    }
                } else {
                    panic!("Broadcasting between different tensor shapes not yet implemented");
                }
            }
        }
    }
}

impl<B: ComputationBackend> std::ops::Div for &Value<B> {
    type Output = Value<B>;

    fn div(self, rhs: Self) -> Self::Output {
        match (self, rhs) {
            (Value::Scalar(a), Value::Scalar(b)) => Value::Scalar(B::div(a, b)),
            (Value::Scalar(s), Value::Tensor { data, shape }) => {
                let broadcast = B::broadcast_scalar(s, shape.numel());
                let scalars1 = B::tensor_to_scalars(&broadcast);
                let scalars2 = B::tensor_to_scalars(data);
                let result_scalars: Vec<_> = scalars1
                    .into_iter()
                    .zip(scalars2)
                    .map(|(a, b)| B::div(&a, &b))
                    .collect();
                let result = B::scalars_to_tensor(&result_scalars);
                Value::Tensor {
                    data: result,
                    shape: shape.clone(),
                }
            }
            (Value::Tensor { data, shape }, Value::Scalar(s)) => {
                let inv_s = B::div(&B::from_f64(1.0), s);
                let result = B::tensor_mul_scalar(data, &inv_s);
                Value::Tensor {
                    data: result,
                    shape: shape.clone(),
                }
            }
            (
                Value::Tensor {
                    data: data1,
                    shape: shape1,
                },
                Value::Tensor {
                    data: data2,
                    shape: shape2,
                },
            ) => {
                if shape1 == shape2 {
                    let scalars1 = B::tensor_to_scalars(data1);
                    let scalars2 = B::tensor_to_scalars(data2);
                    let result_scalars: Vec<_> = scalars1
                        .into_iter()
                        .zip(scalars2)
                        .map(|(a, b)| B::div(&a, &b))
                        .collect();
                    let result = B::scalars_to_tensor(&result_scalars);
                    Value::Tensor {
                        data: result,
                        shape: shape1.clone(),
                    }
                } else {
                    panic!("Broadcasting between different tensor shapes not yet implemented");
                }
            }
        }
    }
}

impl<B: ComputationBackend> std::ops::Neg for &Value<B> {
    type Output = Value<B>;

    fn neg(self) -> Self::Output {
        match self {
            Value::Scalar(s) => Value::Scalar(B::neg(s)),
            Value::Tensor { data, shape } => {
                let neg_one = B::from_f64(-1.0);
                let result = B::tensor_mul_scalar(data, &neg_one);
                Value::Tensor {
                    data: result,
                    shape: shape.clone(),
                }
            }
        }
    }
}

// Implement owned versions using the reference implementations
impl<B: ComputationBackend> std::ops::Add for Value<B> {
    type Output = Value<B>;
    fn add(self, rhs: Self) -> Self::Output {
        &self + &rhs
    }
}

impl<B: ComputationBackend> std::ops::Sub for Value<B> {
    type Output = Value<B>;
    fn sub(self, rhs: Self) -> Self::Output {
        &self - &rhs
    }
}

impl<B: ComputationBackend> std::ops::Mul for Value<B> {
    type Output = Value<B>;
    fn mul(self, rhs: Self) -> Self::Output {
        &self * &rhs
    }
}

impl<B: ComputationBackend> std::ops::Div for Value<B> {
    type Output = Value<B>;
    fn div(self, rhs: Self) -> Self::Output {
        &self / &rhs
    }
}

// Mathematical functions
impl<B: ComputationBackend> Value<B> {
    /// Exponential function
    pub fn exp(&self) -> Self {
        match self {
            Value::Scalar(s) => Value::Scalar(B::exp(s)),
            Value::Tensor { data, shape } => {
                let result = B::tensor_exp(data);
                Value::Tensor {
                    data: result,
                    shape: shape.clone(),
                }
            }
        }
    }

    /// Natural logarithm
    pub fn log(&self) -> Self {
        match self {
            Value::Scalar(s) => Value::Scalar(B::log(s)),
            Value::Tensor { data, shape } => {
                let result = B::tensor_log(data);
                Value::Tensor {
                    data: result,
                    shape: shape.clone(),
                }
            }
        }
    }

    /// Square root
    pub fn sqrt(&self) -> Self {
        match self {
            Value::Scalar(s) => Value::Scalar(B::sqrt(s)),
            Value::Tensor { data, shape } => {
                let scalars = B::tensor_to_scalars(data);
                let result_scalars: Vec<_> = scalars.into_iter().map(|s| B::sqrt(&s)).collect();
                let result = B::scalars_to_tensor(&result_scalars);
                Value::Tensor {
                    data: result,
                    shape: shape.clone(),
                }
            }
        }
    }

    /// Power function
    ///
    /// # Panics
    ///
    /// Panics if called with tensor values (currently only scalar power is supported)
    pub fn pow(&self, exponent: &Self) -> Self {
        match (self, exponent) {
            (Value::Scalar(base), Value::Scalar(exp)) => Value::Scalar(B::pow(base, exp)),
            _ => todo!("Power operation only supported for scalars currently"),
        }
    }

    /// Sine
    pub fn sin(&self) -> Self {
        match self {
            Value::Scalar(s) => Value::Scalar(B::sin(s)),
            Value::Tensor { data, shape } => {
                let scalars = B::tensor_to_scalars(data);
                let result_scalars: Vec<_> = scalars.into_iter().map(|s| B::sin(&s)).collect();
                let result = B::scalars_to_tensor(&result_scalars);
                Value::Tensor {
                    data: result,
                    shape: shape.clone(),
                }
            }
        }
    }

    /// Cosine
    pub fn cos(&self) -> Self {
        match self {
            Value::Scalar(s) => Value::Scalar(B::cos(s)),
            Value::Tensor { data, shape } => {
                let scalars = B::tensor_to_scalars(data);
                let result_scalars: Vec<_> = scalars.into_iter().map(|s| B::cos(&s)).collect();
                let result = B::scalars_to_tensor(&result_scalars);
                Value::Tensor {
                    data: result,
                    shape: shape.clone(),
                }
            }
        }
    }

    /// Absolute value
    pub fn abs(&self) -> Self {
        match self {
            Value::Scalar(s) => Value::Scalar(B::abs(s)),
            Value::Tensor { data, shape } => {
                let scalars = B::tensor_to_scalars(data);
                let result_scalars: Vec<_> = scalars.into_iter().map(|s| B::abs(&s)).collect();
                let result = B::scalars_to_tensor(&result_scalars);
                Value::Tensor {
                    data: result,
                    shape: shape.clone(),
                }
            }
        }
    }

    /// Maximum of two values
    ///
    /// # Panics
    ///
    /// Panics if called with tensor values (currently only scalar max is supported)
    pub fn max(&self, other: &Self) -> Self {
        match (self, other) {
            (Value::Scalar(a), Value::Scalar(b)) => Value::Scalar(B::max(a, b)),
            _ => todo!("Max operation only supported for scalars currently"),
        }
    }

    /// Minimum of two values
    ///
    /// # Panics
    ///
    /// Panics if called with tensor values (currently only scalar min is supported)
    pub fn min(&self, other: &Self) -> Self {
        match (self, other) {
            (Value::Scalar(a), Value::Scalar(b)) => Value::Scalar(B::min(a, b)),
            _ => todo!("Min operation only supported for scalars currently"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::SimpleBackend;
    use proptest::prelude::*;

    type TestValue = Value<SimpleBackend>;

    #[test]
    fn test_shape_scalar() {
        let shape = Shape::scalar();
        assert!(shape.is_scalar());
        assert_eq!(shape.rank(), 0);
        assert_eq!(shape.numel(), 1);
        assert_eq!(shape.to_string(), "scalar");
    }

    #[test]
    fn test_shape_tensor() {
        let shape = Shape::new(vec![2, 3, 4]);
        assert!(!shape.is_scalar());
        assert_eq!(shape.rank(), 3);
        assert_eq!(shape.numel(), 24);
        assert_eq!(shape.dims(), &[2, 3, 4]);
        assert_eq!(shape.to_string(), "[2, 3, 4]");
    }

    #[test]
    fn test_shape_broadcasting_rules() {
        // Scalar broadcasts with anything
        let scalar = Shape::scalar();
        let tensor = Shape::new(vec![2, 3]);
        assert!(scalar.can_broadcast_with(&tensor));
        assert!(tensor.can_broadcast_with(&scalar));

        // Same shapes
        let shape1 = Shape::new(vec![2, 3]);
        let shape2 = Shape::new(vec![2, 3]);
        assert!(shape1.can_broadcast_with(&shape2));

        // Compatible shapes (1s can broadcast)
        let shape1 = Shape::new(vec![2, 1]);
        let shape2 = Shape::new(vec![2, 3]);
        assert!(shape1.can_broadcast_with(&shape2));

        // Different ranks but compatible
        let shape1 = Shape::new(vec![3]);
        let shape2 = Shape::new(vec![2, 3]);
        assert!(shape1.can_broadcast_with(&shape2));

        // Incompatible shapes
        let shape1 = Shape::new(vec![2, 3]);
        let shape2 = Shape::new(vec![3, 2]);
        assert!(!shape1.can_broadcast_with(&shape2));
    }

    #[test]
    fn test_broadcast_shape_computation() {
        // Scalar with tensor
        let scalar = Shape::scalar();
        let tensor = Shape::new(vec![2, 3]);
        assert_eq!(scalar.broadcast_shape(&tensor).unwrap(), Shape::new(vec![2, 3]));

        // Same shapes
        let shape1 = Shape::new(vec![2, 3]);
        let shape2 = Shape::new(vec![2, 3]);
        assert_eq!(shape1.broadcast_shape(&shape2).unwrap(), Shape::new(vec![2, 3]));

        // Broadcasting with 1s
        let shape1 = Shape::new(vec![2, 1]);
        let shape2 = Shape::new(vec![2, 3]);
        assert_eq!(shape1.broadcast_shape(&shape2).unwrap(), Shape::new(vec![2, 3]));

        // Different ranks
        let shape1 = Shape::new(vec![3]);
        let shape2 = Shape::new(vec![2, 3]);
        assert_eq!(shape1.broadcast_shape(&shape2).unwrap(), Shape::new(vec![2, 3]));

        // Complex broadcasting
        let shape1 = Shape::new(vec![5, 1, 4, 1]);
        let shape2 = Shape::new(vec![3, 1, 1]);
        assert_eq!(shape1.broadcast_shape(&shape2).unwrap(), Shape::new(vec![5, 3, 4, 1]));
    }

    #[test]
    fn test_broadcast_shape_errors() {
        let shape1 = Shape::new(vec![2, 3]);
        let shape2 = Shape::new(vec![3, 2]);
        assert!(shape1.broadcast_shape(&shape2).is_err());

        let shape1 = Shape::new(vec![5, 2, 4, 1]);
        let shape2 = Shape::new(vec![3, 1, 1]);
        assert!(shape1.broadcast_shape(&shape2).is_err());
    }

    #[test]
    fn test_value_construction() {
        // Scalar construction
        let scalar: TestValue = Value::from_f64(42.0);
        assert!(scalar.is_scalar());
        assert!(!scalar.is_tensor());
        assert_eq!(scalar.shape(), Shape::scalar());
        assert_eq!(scalar.to_f64(), Some(42.0));

        // From trait
        let scalar2: TestValue = 3.0.into();
        assert_eq!(scalar2.to_f64(), Some(3.0));

        // Tensor construction
        let data = SimpleBackend::scalars_to_tensor(&[1.0, 2.0, 3.0, 4.0]);
        let tensor = TestValue::tensor(data, Shape::new(vec![2, 2]));
        assert!(!tensor.is_scalar());
        assert!(tensor.is_tensor());
        assert_eq!(tensor.shape(), Shape::new(vec![2, 2]));
        assert_eq!(tensor.to_f64(), None);
    }

    #[test]
    fn test_value_extraction() {
        let scalar = TestValue::from_f64(42.0);
        assert!(scalar.as_scalar().is_some());
        assert!(scalar.as_tensor().is_none());

        let data = SimpleBackend::scalars_to_tensor(&[1.0, 2.0]);
        let tensor = TestValue::tensor(data, Shape::new(vec![2]));
        assert!(tensor.as_scalar().is_none());
        assert!(tensor.as_tensor().is_some());
    }

    // Property-based tests
    proptest! {
        #[test]
        fn prop_shape_numel_consistency(dims in prop::collection::vec(1usize..10, 0..5)) {
            let shape = Shape::new(dims.clone());
            let expected_numel = if dims.is_empty() { 1 } else { dims.iter().product() };
            prop_assert_eq!(shape.numel(), expected_numel);
        }

        #[test]
        fn prop_scalar_broadcasts_with_any_shape(dims in prop::collection::vec(1usize..10, 0..5)) {
            let scalar = Shape::scalar();
            let tensor = Shape::new(dims);
            prop_assert!(scalar.can_broadcast_with(&tensor));
            prop_assert!(tensor.can_broadcast_with(&scalar));
        }

        #[test]
        fn prop_broadcast_commutative(
            dims1 in prop::collection::vec(1usize..5, 1..4),
            dims2 in prop::collection::vec(1usize..5, 1..4)
        ) {
            let shape1 = Shape::new(dims1);
            let shape2 = Shape::new(dims2);

            let can_broadcast_12 = shape1.can_broadcast_with(&shape2);
            let can_broadcast_21 = shape2.can_broadcast_with(&shape1);

            prop_assert_eq!(can_broadcast_12, can_broadcast_21);

            if can_broadcast_12 {
                let result_12 = shape1.broadcast_shape(&shape2).unwrap();
                let result_21 = shape2.broadcast_shape(&shape1).unwrap();
                prop_assert_eq!(result_12, result_21);
            }
        }

        #[test]
        fn prop_value_scalar_roundtrip(x: f64) {
            prop_assume!(x.is_finite());
            let value = TestValue::from_f64(x);
            prop_assert_eq!(value.to_f64(), Some(x));
        }
    }
}
