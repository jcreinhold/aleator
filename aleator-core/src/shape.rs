//! Tensor shape representation and broadcasting logic
//!
//! This module provides the `Shape` type for representing tensor dimensions
//! and computing broadcast compatibility.

use std::fmt::{self, Display};

/// Shape of a tensor
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Shape(Vec<usize>);

impl Shape {
    /// Create a new shape from dimensions
    #[allow(clippy::missing_const_for_fn)] // Cannot be const due to Vec parameter
    pub fn new(dims: Vec<usize>) -> Self {
        Self(dims)
    }

    /// Create a scalar shape (empty dimensions)
    #[allow(clippy::missing_const_for_fn)] // Cannot be const due to vec![] usage
    pub fn scalar() -> Self {
        Self(vec![])
    }

    /// Get the dimensions
    pub fn dims(&self) -> &[usize] {
        &self.0
    }

    /// Get the rank (number of dimensions)
    pub const fn rank(&self) -> usize {
        self.0.len()
    }

    /// Check if this is a scalar shape
    pub const fn is_scalar(&self) -> bool {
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

            if self_dim != other_dim && self_dim != 1 && other_dim != 1 {
                return false;
            }
        }

        true
    }

    /// Compute the broadcast shape
    ///
    /// # Errors
    ///
    /// Returns an error if the shapes cannot be broadcast together.
    pub fn broadcast_shape(&self, other: &Self) -> Result<Self, BroadcastError> {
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

        Ok(Self::new(result_dims))
    }
}

impl Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_scalar() {
            write!(f, "()")
        } else {
            write!(f, "(")?;
            for (i, dim) in self.0.iter().enumerate() {
                if i > 0 {
                    write!(f, ", ")?;
                }
                write!(f, "{dim}")?;
            }
            write!(f, ")")
        }
    }
}

/// Error type for broadcasting operations
#[derive(Debug, Clone)]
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_shape_creation() {
        let scalar = Shape::scalar();
        assert!(scalar.is_scalar());
        assert_eq!(scalar.rank(), 0);
        assert_eq!(scalar.numel(), 1);

        let vector = Shape::new(vec![5]);
        assert!(!vector.is_scalar());
        assert_eq!(vector.rank(), 1);
        assert_eq!(vector.numel(), 5);

        let matrix = Shape::new(vec![3, 4]);
        assert_eq!(matrix.rank(), 2);
        assert_eq!(matrix.numel(), 12);
    }

    #[test]
    fn test_broadcast_compatibility() {
        let scalar = Shape::scalar();
        let vector = Shape::new(vec![5]);
        let matrix = Shape::new(vec![3, 5]);

        // Scalar broadcasts with everything
        assert!(scalar.can_broadcast_with(&vector));
        assert!(scalar.can_broadcast_with(&matrix));

        // Compatible broadcasts
        assert!(vector.can_broadcast_with(&matrix)); // [5] with [3, 5]
        assert!(matrix.can_broadcast_with(&vector)); // [3, 5] with [5]

        // Incompatible broadcasts
        let other_vector = Shape::new(vec![3]);
        assert!(!vector.can_broadcast_with(&other_vector)); // [5] with [3]
    }

    #[test]
    fn test_broadcast_shape_computation() {
        let scalar = Shape::scalar();
        let vector = Shape::new(vec![5]);
        let matrix = Shape::new(vec![3, 5]);

        // Scalar broadcast
        assert_eq!(scalar.broadcast_shape(&vector).unwrap(), vector);
        assert_eq!(vector.broadcast_shape(&scalar).unwrap(), vector);

        // Vector-matrix broadcast
        let broadcast_shape = vector.broadcast_shape(&matrix).unwrap();
        assert_eq!(broadcast_shape.dims(), &[3, 5]);

        // Error case
        let incompatible = Shape::new(vec![3]);
        assert!(vector.broadcast_shape(&incompatible).is_err());
    }

    #[test]
    fn test_shape_display() {
        assert_eq!(Shape::scalar().to_string(), "()");
        assert_eq!(Shape::new(vec![5]).to_string(), "(5)");
        assert_eq!(Shape::new(vec![3, 4]).to_string(), "(3, 4)");
        assert_eq!(Shape::new(vec![2, 3, 4]).to_string(), "(2, 3, 4)");
    }
}
