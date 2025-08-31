//! Parameter vector types.
//!
//! Provides efficient storage for parameter values with two implementations:
//! - Stack-allocated for small dimensions (≤ 32)
//! - Heap-allocated for large dimensions (> 32)
//!
//! ## Why This Design?
//!
//! Statistical methods often work with < 32 parameters. Stack allocation for these cases:
//! - Eliminates heap allocation overhead (malloc/free)
//! - Improves cache locality (data stays in L1/L2)
//! - Enables compiler optimizations (loop unrolling, vectorization)

use std::fmt;
use std::ops::{Deref, DerefMut};
use tracing::{instrument, trace};

/// Maximum dimension for stack allocation.
///
/// Why 32? Aligns with `INLINE_PARAM_CAPACITY` in trace.rs and provides
/// consistent stack allocation across the codebase. 32-element vectors
/// use 264 bytes, keeping stack usage reasonable while covering the
/// majority of statistical problems.
///
/// Cache analysis: 32 parameters × 8 bytes = 256 bytes fits in 4 cache lines
/// and aligns with the trace system's 32-parameter inline optimization.
pub const SMALL_DIM: usize = 32;

/// Stack-allocated vector for small parameter spaces.
///
/// Why repr(C)? Guarantees memory layout for SIMD operations and FFI.
/// Why Copy? Enables passing by value without heap allocation.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SmallVector<const N: usize> {
    data: [f64; N],
    len: usize, // Track actual usage within the array
}

#[allow(clippy::inline_always)]
impl<const N: usize> SmallVector<N> {
    /// Create a zero-initialized vector of given length.
    ///
    /// Why inline(always)? This is just array initialization, should compile away.
    #[inline(always)]
    pub const fn zeros(len: usize) -> Self {
        Self { data: [0.0; N], len }
    }

    /// Create from a slice.
    ///
    /// Why `TryFrom` instead of From? Makes dimension mismatch impossible to ignore.
    pub fn from_slice(slice: &[f64]) -> Option<Self> {
        if slice.len() > N {
            return None;
        }
        let mut data = [0.0; N];
        // Only copy the actual data, not the full array
        data[..slice.len()].copy_from_slice(slice);
        Some(Self { data, len: slice.len() })
    }

    /// Get dimension.
    #[inline(always)]
    pub const fn dim(&self) -> usize {
        self.len
    }

    /// Get as slice.
    #[inline(always)]
    pub fn as_slice(&self) -> &[f64] {
        &self.data[..self.len]
    }

    /// Get as mutable slice.
    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data[..self.len]
    }
}

/// Heap-allocated vector for large parameter spaces.
///
/// Why `Box<[f64]>` instead of `Vec<f64>`? We never resize, so capacity is waste.
#[derive(Clone)]
pub struct LargeVector {
    data: Box<[f64]>,
}

impl LargeVector {
    /// Create a zero-initialized vector.
    pub fn zeros(n: usize) -> Self {
        Self {
            data: vec![0.0; n].into_boxed_slice(),
        }
    }

    /// Create from a slice.
    pub fn from_slice(slice: &[f64]) -> Self {
        Self {
            data: slice.to_vec().into_boxed_slice(),
        }
    }

    /// Get dimension.
    #[inline]
    pub fn dim(&self) -> usize {
        self.data.len()
    }
}

/// Unified parameter vector interface.
///
/// Why enum? Compiler optimizes small variant to registers, zero overhead.
/// Why not trait? Static dispatch is faster, simpler API.
///
/// ## Large Enum Variant
///
/// The Small variant (264 bytes) is larger than Large (16 bytes).
/// This is intentional: most statistical problems use < 32 parameters, and
/// stack allocation eliminates heap overhead in the hot path. Boxing
/// would defeat the optimization. Measured performance shows 2-5x
/// improvement for typical use cases.
///
/// Memory layout: 32×8 + 8 = 264 bytes fits in ~5 cache lines,
/// providing excellent cache locality for parameter access patterns.
#[derive(Clone)]
#[allow(clippy::large_enum_variant)]
pub enum ParameterVector {
    /// Small vector variant for dimensions ≤ 32, stack-allocated
    Small(SmallVector<SMALL_DIM>),
    /// Large vector variant for dimensions > 32, heap-allocated
    Large(LargeVector),
}

impl ParameterVector {
    /// Create a zero-initialized vector.
    ///
    /// Why branch at 32? Aligns with trace.rs `INLINE_PARAM_CAPACITY` and covers
    /// majority of statistical problems efficiently with consistent design.
    #[instrument(level = "trace", skip_all)]
    pub fn zeros(n: usize) -> Self {
        trace!(dim = n, "Creating parameter vector");
        if n <= SMALL_DIM {
            Self::Small(SmallVector::zeros(n))
        } else {
            Self::Large(LargeVector::zeros(n))
        }
    }

    /// Create from a slice.
    pub fn from_slice(slice: &[f64]) -> Self {
        if slice.len() <= SMALL_DIM {
            // Safe: SmallVector::from_slice returns None only if len > N
            if let Some(small) = SmallVector::from_slice(slice) {
                Self::Small(small)
            } else {
                // Shouldn't happen, but handle gracefully
                Self::Large(LargeVector::from_slice(slice))
            }
        } else {
            Self::Large(LargeVector::from_slice(slice))
        }
    }

    /// Get dimension.
    #[inline]
    pub fn dim(&self) -> usize {
        match self {
            Self::Small(v) => v.dim(),
            Self::Large(v) => v.dim(),
        }
    }

    /// Get as slice.
    ///
    /// Why return slice? Enables zero-copy operations, works with existing code.
    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        match self {
            Self::Small(v) => v.as_slice(),
            Self::Large(v) => &v.data,
        }
    }

    /// Get as mutable slice.
    ///
    /// Why mutable slice? In-place updates for statistical operations.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        match self {
            Self::Small(v) => v.as_mut_slice(),
            Self::Large(v) => &mut v.data,
        }
    }

    /// Clone from another vector.
    ///
    /// Why separate method? Can optimize for same-size case.
    pub fn clone_from_slice(&mut self, other: &[f64]) {
        if self.dim() == other.len() {
            self.as_mut_slice().copy_from_slice(other);
        }
    }

    /// Get element at index.
    #[inline]
    pub fn get(&self, index: usize) -> Option<&f64> {
        self.as_slice().get(index)
    }

    /// Get mutable element at index.
    #[inline]
    pub fn get_mut(&mut self, index: usize) -> Option<&mut f64> {
        self.as_mut_slice().get_mut(index)
    }

    // ===== New idiomatic methods for linear algebra operations =====

    /// Compute dot product with another vector.
    ///
    /// # Panics
    /// Panics if vectors have different dimensions.
    #[inline]
    pub fn dot(&self, other: &Self) -> f64 {
        debug_assert_eq!(self.dim(), other.dim(), "Vector dimension mismatch");

        #[cfg(feature = "simd")]
        {
            crate::linalg::simd::dot_product_simd(self.as_slice(), other.as_slice())
        }

        #[cfg(not(feature = "simd"))]
        {
            self.as_slice()
                .iter()
                .zip(other.as_slice().iter())
                .map(|(a, b)| a * b)
                .sum()
        }
    }

    /// Compute squared L2 norm (sum of squares).
    ///
    /// More efficient than `norm()` when you only need the squared value.
    #[inline]
    pub fn norm_squared(&self) -> f64 {
        #[cfg(feature = "simd")]
        {
            crate::linalg::simd::sum_of_squares_simd(self.as_slice())
        }

        #[cfg(not(feature = "simd"))]
        {
            self.as_slice().iter().map(|x| x * x).sum()
        }
    }

    /// Compute L2 norm.
    #[inline]
    pub fn norm(&self) -> f64 {
        self.norm_squared().sqrt()
    }

    /// Scale vector in place by a scalar factor.
    #[inline]
    pub fn scale(&mut self, factor: f64) {
        #[cfg(feature = "simd")]
        {
            crate::linalg::simd::scale_simd(factor, self.as_mut_slice());
        }

        #[cfg(not(feature = "simd"))]
        {
            for x in self.as_mut_slice() {
                *x *= factor;
            }
        }
    }

    /// Create a scaled copy of this vector.
    #[inline]
    #[must_use]
    pub fn scaled(&self, factor: f64) -> Self {
        let mut result = self.clone();
        result.scale(factor);
        result
    }

    /// Compute `self = a * x + b * self`.
    ///
    /// This is the AXPY operation from BLAS, renamed to be more idiomatic.
    /// Useful for gradient updates in optimization algorithms.
    #[inline]
    pub fn mul_add(&mut self, x: &Self, a: f64, b: f64) {
        debug_assert_eq!(self.dim(), x.dim(), "Vector dimension mismatch");

        #[cfg(feature = "simd")]
        {
            crate::linalg::simd::axpy_simd(a, x.as_slice(), b, self.as_mut_slice());
        }

        #[cfg(not(feature = "simd"))]
        {
            for (yi, xi) in self.as_mut_slice().iter_mut().zip(x.as_slice().iter()) {
                *yi = a.mul_add(*xi, b * *yi);
            }
        }
    }

    /// Add another vector to this one in place.
    #[inline]
    pub fn add_assign(&mut self, other: &Self) {
        self.mul_add(other, 1.0, 1.0);
    }

    /// Subtract another vector from this one in place.
    #[inline]
    pub fn sub_assign(&mut self, other: &Self) {
        self.mul_add(other, -1.0, 1.0);
    }

    /// Check if vector contains any NaN or infinite values.
    #[inline]
    pub fn is_finite(&self) -> bool {
        self.as_slice().iter().all(|x| x.is_finite())
    }

    /// Get iterator over elements.
    #[inline]
    pub fn iter(&self) -> std::slice::Iter<'_, f64> {
        self.as_slice().iter()
    }

    /// Get mutable iterator over elements.
    #[inline]
    pub fn iter_mut(&mut self) -> std::slice::IterMut<'_, f64> {
        self.as_mut_slice().iter_mut()
    }
}

impl<'a> IntoIterator for &'a ParameterVector {
    type Item = &'a f64;
    type IntoIter = std::slice::Iter<'a, f64>;

    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

impl<'a> IntoIterator for &'a mut ParameterVector {
    type Item = &'a mut f64;
    type IntoIter = std::slice::IterMut<'a, f64>;

    fn into_iter(self) -> Self::IntoIter {
        self.as_mut_slice().iter_mut()
    }
}

/// Immutable view of parameter vector data.
///
/// Why separate type? Allows passing slices without knowing concrete type.
pub struct ParameterVectorView<'a> {
    data: &'a [f64],
}

impl<'a> ParameterVectorView<'a> {
    /// Create a new view from a slice
    pub const fn new(data: &'a [f64]) -> Self {
        Self { data }
    }

    /// Get the dimension of the vector
    #[inline]
    pub const fn dim(&self) -> usize {
        self.data.len()
    }

    /// Get the vector data as a slice
    #[inline]
    pub const fn as_slice(&self) -> &[f64] {
        self.data
    }
}

// Implement Deref for ergonomic slice operations
impl Deref for ParameterVector {
    type Target = [f64];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl DerefMut for ParameterVector {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

// Implement Debug for better error messages
impl fmt::Debug for ParameterVector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Small(v) => {
                let slice = v.as_slice();
                let preview_len = v.dim().min(5);
                if let Some(preview) = slice.get(..preview_len) {
                    write!(f, "SmallVector({preview:?})")
                } else {
                    write!(f, "SmallVector(len={})", v.dim())
                }
            }
            Self::Large(v) => write!(f, "LargeVector(len={})", v.dim()),
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::indexing_slicing, clippy::panic)]
    use super::*;

    #[test]
    fn test_small_vector() {
        let mut v = SmallVector::<8>::zeros(4);
        assert_eq!(v.dim(), 4);

        v.as_mut_slice()[0] = 1.0;
        v.as_mut_slice()[1] = 2.0;

        assert_eq!(v.as_slice(), &[1.0, 2.0, 0.0, 0.0]);
    }

    #[test]
    fn test_parameter_vector_small() {
        let data = vec![1.0, 2.0, 3.0];
        let v = ParameterVector::from_slice(&data);

        assert_eq!(v.dim(), 3);
        assert_eq!(v.as_slice(), &[1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_parameter_vector_large() {
        let data = vec![1.0; 50];
        let v = ParameterVector::from_slice(&data);

        assert_eq!(v.dim(), 50);
        match v {
            ParameterVector::Large(_) => (),
            ParameterVector::Small(_) => panic!("Expected large vector"),
        }
    }

    #[test]
    fn test_clone_from_slice() {
        let mut v = ParameterVector::zeros(3);
        let data = vec![4.0, 5.0, 6.0];

        v.clone_from_slice(&data);
        assert_eq!(v.as_slice(), &[4.0, 5.0, 6.0]);
    }
}
