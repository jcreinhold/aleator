//! Core tensor operations trait that unifies scalar and tensor operations
//!
//! This trait defines the minimal set of operations that tensor types must
//! support to work with Aleator's unified backend architecture.

use std::fmt::Debug;

/// Core operations that all tensor types must support.
///
/// This trait unifies scalar and tensor operations by treating scalars
/// as 0-dimensional tensors. This approach, used by PyTorch, JAX, and
/// TensorFlow, simplifies the backend architecture significantly.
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
/// use aleator_core::backend::tensor_ops::TensorOps;
///
/// // Create a scalar (0D tensor)
/// let scalar = SimpleTensor::scalar(5.0);
/// assert!(scalar.is_scalar());
/// assert_eq!(scalar.as_scalar(), 5.0);
///
/// // Create a vector (1D tensor)
/// let vector = SimpleTensor::from_data(&[1.0, 2.0, 3.0], &[3]);
/// assert!(!vector.is_scalar());
/// assert_eq!(vector.shape(), &[3]);
/// ```
pub trait TensorOps: Clone + Debug + Send + Sync + 'static {
    /// Create a 0D tensor (scalar) from f64.
    ///
    /// This is the primary way to create scalar values in the unified system.
    /// The resulting tensor has shape [] (empty) or [1] depending on backend.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use aleator_core::backend::tensor_ops::TensorOps;
    ///
    /// let five = SimpleTensor::scalar(5.0);
    /// assert!(five.is_scalar());
    /// ```
    fn scalar(value: f64) -> Self;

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
    /// use aleator_core::backend::tensor_ops::TensorOps;
    ///
    /// let tensor = SimpleTensor::scalar(3.14);
    /// assert_eq!(tensor.as_scalar(), 3.14);
    /// ```
    fn as_scalar(&self) -> f64;

    /// Check if this is a 0D tensor (scalar).
    ///
    /// Returns true if the tensor has shape [] or [1].
    /// This is useful for APIs that want to provide scalar-specific behavior.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use aleator_core::backend::tensor_ops::TensorOps;
    ///
    /// let scalar = SimpleTensor::scalar(1.0);
    /// let vector = SimpleTensor::from_data(&[1.0, 2.0], &[2]);
    ///
    /// assert!(scalar.is_scalar());
    /// assert!(!vector.is_scalar());
    /// ```
    fn is_scalar(&self) -> bool {
        let shape = self.shape();
        shape.is_empty() || shape == &[1]
    }

    /// Get the shape of the tensor.
    ///
    /// - Scalars return [] or [1]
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
    /// use aleator_core::backend::tensor_ops::TensorOps;
    ///
    /// // Create a 2x3 matrix
    /// let matrix = SimpleTensor::from_data(
    ///     &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    ///     &[2, 3]
    /// );
    /// ```
    fn from_data(data: &[f64], shape: &[usize]) -> Self;

    /// Extract data as a vector.
    ///
    /// Returns the tensor's data in row-major order.
    fn to_vec(&self) -> Vec<f64>;

    /// Get the total number of elements.
    fn numel(&self) -> usize {
        self.shape().iter().product()
    }
}
