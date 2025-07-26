//! Core tensor operations trait that unifies scalar and tensor operations
//!
//! This trait defines the minimal set of operations that tensor types must
//! support to work with Aleator's unified backend architecture.

use crate::backend::float_type::AleatorFloat;
use std::fmt::Debug;

/// Core operations that all tensor types must support.
///
/// This trait unifies scalar and tensor operations by treating scalars
/// as 0-dimensional tensors. This approach, used by `PyTorch`, `JAX`, and
/// `TensorFlow`, simplifies the backend architecture significantly.
///
/// # Performance Warning
///
/// Using tensors for scalar operations adds ~320ns overhead compared
/// to direct f64 operations. This trait is designed for gradient-based
/// inference that requires automatic differentiation.
///
/// # Design Philosophy
///
/// - Scalars are just 0D tensors (shape = [])
/// - All operations work uniformly on any tensor shape
/// - Broadcasting happens naturally
/// - No duplicate scalar/tensor APIs
pub trait TensorOps: Clone + Debug + Send + Sync + 'static {
    /// The scalar type for this tensor (f32, f64, etc.)
    type Scalar: AleatorFloat;

    /// Create a 0D tensor (scalar) from the native scalar type.
    ///
    /// This is the primary way to create scalar values in the unified system.
    /// The resulting tensor has shape [] (empty).
    fn scalar(value: Self::Scalar) -> Self;

    /// Extract scalar value from 0D tensor.
    ///
    /// # Panics
    ///
    /// Panics if the tensor is not 0D (scalar). Check with `is_scalar()` first
    /// if you're unsure about the tensor's shape.
    fn as_scalar(&self) -> Self::Scalar;

    /// Check if this is a 0D tensor (scalar).
    ///
    /// Returns true if the tensor has shape [].
    /// This is useful for APIs that want to provide scalar-specific behavior.
    fn is_scalar(&self) -> bool {
        self.shape().is_empty()
    }

    /// Get the shape of the tensor.
    ///
    /// - Scalars return []
    /// - Vectors return [n]
    /// - Matrices return [m, n]
    /// - Higher rank tensors return [d1, d2, ..., dn]
    fn shape(&self) -> &[usize];

    /// Create tensor from data and shape.
    ///
    /// # Panics
    ///
    /// Panics if the length of `data` doesn't match the product of `shape`.
    fn from_data(data: &[Self::Scalar], shape: &[usize]) -> Self;

    /// Extract data as a vector.
    ///
    /// Returns the tensor's data in row-major order.
    fn to_vec(&self) -> Vec<Self::Scalar>;

    /// Get the total number of elements.
    ///
    /// For scalars, this returns 1.
    fn numel(&self) -> usize {
        if self.shape().is_empty() {
            1
        } else {
            self.shape().iter().product()
        }
    }
}
