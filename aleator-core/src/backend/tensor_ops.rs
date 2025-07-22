//! Core tensor operations trait that unifies scalar and tensor operations
//!
//! This trait defines the minimal set of operations that tensor types must
//! support to work with Aleator's unified backend architecture.

use super::float_type::AleatorFloat;
use std::fmt::Debug;

/// Core operations that all tensor types must support.
///
/// This trait unifies scalar and tensor operations by treating scalars
/// as 0-dimensional tensors. This approach, used by `PyTorch`, `JAX`, and
/// `TensorFlow`, simplifies the backend architecture significantly.
///
/// # Design Philosophy
///
/// - Scalars are just 0D tensors (shape = [])
/// - All operations work uniformly on any tensor shape
/// - Broadcasting happens naturally
/// - No duplicate scalar/tensor APIs
///
/// # Examples
///
/// ```rust
/// use aleator_core::backend::{tensor_ops::TensorOps, native::SimpleTensor};
///
/// // Create a scalar (0D tensor)
/// let scalar = SimpleTensor::<f64>::scalar(5.0);
/// assert!(scalar.is_scalar());
/// assert_eq!(scalar.as_scalar(), 5.0);
/// assert_eq!(scalar.shape(), &[] as &[usize]);
/// assert_eq!(scalar.numel(), 1);
///
/// // Create a vector (1D tensor)
/// let vector = SimpleTensor::<f64>::from_data(&[1.0, 2.0, 3.0], &[3]);
/// assert!(!vector.is_scalar());
/// assert_eq!(vector.shape(), &[3]);
///
/// // 0D tensors broadcast naturally to any shape
/// let matrix = SimpleTensor::<f64>::from_data(&[0.0; 6], &[2, 3]);
/// // Broadcasting scalar to matrix shape would give all elements = 5.0
/// ```
pub trait TensorOps: Clone + Debug + Send + Sync + 'static {
    /// The scalar type for this tensor (f32, f64, etc.)
    type Scalar: AleatorFloat;

    /// Create a 0D tensor (scalar) from the native scalar type.
    ///
    /// This is the primary way to create scalar values in the unified system.
    /// The resulting tensor has shape [] (empty).
    ///
    /// # Examples
    ///
    /// ```rust
    /// use aleator_core::backend::{tensor_ops::TensorOps, native::SimpleTensor};
    ///
    /// let five = SimpleTensor::<f64>::scalar(5.0);
    /// assert!(five.is_scalar());
    /// ```
    fn scalar(value: Self::Scalar) -> Self;

    /// Extract scalar value from 0D tensor.
    ///
    /// # Panics
    ///
    /// Panics if the tensor is not 0D (scalar). Check with `is_scalar()` first
    /// if you're unsure about the tensor's shape.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use aleator_core::backend::{tensor_ops::TensorOps, native::SimpleTensor};
    ///
    /// let tensor = SimpleTensor::<f64>::scalar(3.14);
    /// assert_eq!(tensor.as_scalar(), 3.14);
    /// ```
    fn as_scalar(&self) -> Self::Scalar;

    /// Check if this is a 0D tensor (scalar).
    ///
    /// Returns true if the tensor has shape [].
    /// This is useful for APIs that want to provide scalar-specific behavior.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use aleator_core::backend::{tensor_ops::TensorOps, native::SimpleTensor};
    ///
    /// let scalar = SimpleTensor::<f64>::scalar(1.0);
    /// let vector = SimpleTensor::<f64>::from_data(&[1.0, 2.0], &[2]);
    ///
    /// assert!(scalar.is_scalar());
    /// assert!(!vector.is_scalar());
    /// ```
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
    ///
    /// # Examples
    ///
    /// ```rust
    /// use aleator_core::backend::{tensor_ops::TensorOps, native::SimpleTensor};
    ///
    /// // Create a 2x3 matrix
    /// let matrix = SimpleTensor::<f64>::from_data(
    ///     &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    ///     &[2, 3]
    /// );
    /// ```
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
