//! Pooled Value implementation for zero-allocation operations.
//!
//! This module provides an alternative Value representation that uses
//! memory pooling and inline storage optimizations inspired by game
//! development and HFT systems.

#![allow(clippy::inline_always)]
#![allow(clippy::undocumented_unsafe_blocks)] // Memory pooling requires unsafe for performance

use std::ptr;

use super::super::super::compiler::graphs::nodes::NodeId;
use super::super::super::runtime::memory::arena::ArenaScope;
use super::Value;

/// Inline storage for small expressions.
///
/// This technique from game development allows us to store small
/// expression trees directly in the Value without heap allocation.
#[repr(C, align(16))] // Cache-line aligned for performance
pub struct InlineValue {
    /// Discriminant and immediate value or node ID
    data: InlineData,
    /// Tag to distinguish immediate from node (0 = immediate, 1 = node)
    /// Using extra field as discriminant for now
    extra: *const (),
}

#[repr(C)]
union InlineData {
    immediate: f64,
    node: NodeId,
    /// Small expression inline storage (future optimization)
    expr: [u8; 8],
}

impl InlineValue {
    /// Create an immediate value with zero allocation.
    #[inline(always)]
    pub const fn immediate(val: f64) -> Self {
        Self {
            data: InlineData { immediate: val },
            extra: ptr::null(),
        }
    }

    /// Create a node value.
    #[inline(always)]
    pub const fn node(id: NodeId) -> Self {
        Self {
            data: InlineData { node: id },
            extra: ptr::without_provenance(1), // Use 1 as a tag for node
        }
    }

    /// Check if this is an immediate value.
    #[inline(always)]
    pub fn is_immediate(&self) -> bool {
        self.extra.is_null()
    }

    /// Get as f64 if immediate.
    #[inline(always)]
    pub fn as_f64(&self) -> Option<f64> {
        if self.is_immediate() {
            Some(unsafe { self.data.immediate })
        } else {
            None
        }
    }

    /// Get as `NodeId` if node.
    #[inline(always)]
    pub fn as_node(&self) -> Option<NodeId> {
        if self.is_immediate() {
            None
        } else {
            Some(unsafe { self.data.node })
        }
    }
}

/// Fast Value operations using pooling and inline storage.
pub trait FastValueOps {
    /// Add with minimal allocations.
    fn fast_add(&self, other: &Self) -> Self;

    /// Multiply with minimal allocations.
    fn fast_mul(&self, other: &Self) -> Self;

    /// Negate with zero allocations.
    fn fast_neg(&self) -> Self;
}

impl FastValueOps for Value {
    #[inline(always)]
    fn fast_add(&self, other: &Self) -> Self {
        match (self, other) {
            (Self::Immediate(a), Self::Immediate(b)) => {
                // Zero allocation - immediate values stay on stack
                Self::Immediate(a + b)
            }
            _ => {
                // For nodes, we still need to allocate but can use pool
                *self + *other
            }
        }
    }

    #[inline(always)]
    fn fast_mul(&self, other: &Self) -> Self {
        match (self, other) {
            (Self::Immediate(a), Self::Immediate(b)) => {
                // Zero allocation
                Self::Immediate(a * b)
            }
            _ => *self * *other,
        }
    }

    #[inline(always)]
    fn fast_neg(&self) -> Self {
        match self {
            Self::Immediate(a) => Self::Immediate(-a),
            Self::Node(_) => -*self,
        }
    }
}

/// Batch Value operations for SIMD optimization.
///
/// Inspired by HFT systems that process multiple values in parallel.
pub struct BatchValue {
    /// Array of values for SIMD processing
    pub values: [f64; 8],
    /// Mask indicating which values are valid
    pub mask: u8,
}

impl BatchValue {
    /// Create a batch from individual values.
    pub fn from_values(vals: &[f64]) -> Self {
        let mut values = [0.0; 8];
        let len = vals.len().min(8);
        values[..len].copy_from_slice(&vals[..len]);

        // Create mask indicating which values are valid
        // For len=8, we want all bits set (0xFF)
        // For len<8, we want the lower `len` bits set
        let mask = if len == 8 {
            u8::MAX // All 8 bits set
        } else {
            (1u8 << len) - 1 // Safe when len < 8
        };

        Self { values, mask }
    }

    /// Add two batches using SIMD.
    #[cfg(target_arch = "x86_64")]
    pub fn simd_add(&self, other: &Self) -> Self {
        use std::arch::x86_64::{_mm256_add_pd, _mm256_loadu_pd, _mm256_storeu_pd};

        unsafe {
            // Load 256-bit vectors (4 f64s at a time)
            let a_low = _mm256_loadu_pd(self.values.as_ptr());
            let a_high = _mm256_loadu_pd(self.values.as_ptr().add(4));
            let b_low = _mm256_loadu_pd(other.values.as_ptr());
            let b_high = _mm256_loadu_pd(other.values.as_ptr().add(4));

            // Add vectors
            let c_low = _mm256_add_pd(a_low, b_low);
            let c_high = _mm256_add_pd(a_high, b_high);

            // Store results
            let mut result = Self {
                values: [0.0; 8],
                mask: self.mask & other.mask,
            };
            _mm256_storeu_pd(result.values.as_mut_ptr(), c_low);
            _mm256_storeu_pd(result.values.as_mut_ptr().add(4), c_high);

            result
        }
    }

    /// Add two batches using scalar operations (fallback for non-x86_64).
    #[cfg(not(target_arch = "x86_64"))]
    pub fn simd_add(&self, other: &Self) -> Self {
        let mut result = Self {
            values: [0.0; 8],
            mask: self.mask & other.mask,
        };

        for i in 0..8 {
            result.values[i] = self.values[i] + other.values[i];
        }

        result
    }
}

/// Zero-copy Value wrapper for temporary computations.
///
/// This uses lifetime management to ensure values are only valid
/// within a computation scope.
#[derive(Clone, Copy)]
pub struct ScopedValue<'a> {
    inner: &'a Value,
}

impl<'a> ScopedValue<'a> {
    /// Wrap a Value reference.
    #[inline(always)]
    pub fn new(value: &'a Value) -> Self {
        Self { inner: value }
    }

    /// Perform operation without allocation.
    #[inline(always)]
    pub fn add_immediate(&self, val: f64) -> Value {
        match self.inner {
            Value::Immediate(a) => Value::Immediate(a + val),
            node @ Value::Node(_) => *node + Value::Immediate(val),
        }
    }
}

/// Optimized gradient computation context using memory pools.
pub struct PooledGradientContext {
    /// Arena scope for this computation
    _arena: ArenaScope,
}

impl Default for PooledGradientContext {
    fn default() -> Self {
        Self::new()
    }
}

impl PooledGradientContext {
    /// Create a new pooled context.
    pub fn new() -> Self {
        Self {
            _arena: ArenaScope::new(),
        }
    }

    /// Compute gradient with pooled memory.
    pub fn compute_with_pool<F>(f: F) -> Vec<f64>
    where
        F: FnOnce() -> Vec<f64>,
    {
        let _ctx = Self::new();
        // Arena will be reset when _ctx drops
        f()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_inline_value() {
        let v1 = InlineValue::immediate(3.1);
        assert_eq!(v1.as_f64(), Some(3.1));
        assert_eq!(v1.as_node(), None);

        let v2 = InlineValue::node(NodeId(42));
        assert_eq!(v2.as_f64(), None);
        assert_eq!(v2.as_node(), Some(NodeId(42)));
    }

    #[test]
    fn test_fast_ops() {
        let v1 = Value::Immediate(2.0);
        let v2 = Value::Immediate(3.0);

        let v3 = v1.fast_add(&v2);
        assert!(matches!(v3, Value::Immediate(5.0)));

        let v4 = v1.fast_mul(&v2);
        assert!(matches!(v4, Value::Immediate(6.0)));

        let v5 = v1.fast_neg();
        assert!(matches!(v5, Value::Immediate(-2.0)));
    }

    #[test]
    fn test_batch_value() {
        let vals1 = vec![1.0, 2.0, 3.0, 4.0];
        let vals2 = vec![5.0, 6.0, 7.0, 8.0];

        let batch1 = BatchValue::from_values(&vals1);
        let batch2 = BatchValue::from_values(&vals2);

        let result = batch1.simd_add(&batch2);

        assert_relative_eq!(result.values[0], 6.0);
        assert_relative_eq!(result.values[1], 8.0);
        assert_relative_eq!(result.values[2], 10.0);
        assert_relative_eq!(result.values[3], 12.0);
    }

    #[test]
    fn test_batch_value_edge_cases() {
        // Test with exactly 8 values (edge case that was causing overflow)
        let vals8 = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let batch8 = BatchValue::from_values(&vals8);
        assert_eq!(batch8.mask, 0xFF); // All 8 bits should be set

        // Test with 0 values
        let vals0: Vec<f64> = vec![];
        let batch0 = BatchValue::from_values(&vals0);
        assert_eq!(batch0.mask, 0x00); // No bits should be set

        // Test with 1-7 values
        for len in 1..8 {
            let vals: Vec<f64> = (0..len).map(f64::from).collect();
            let batch = BatchValue::from_values(&vals);
            let expected_mask = (1u8 << len) - 1;
            assert_eq!(batch.mask, expected_mask, "Failed for len={len}");
        }

        // Test with more than 8 values (should truncate to 8)
        let vals10 = vec![1.0; 10];
        let batch10 = BatchValue::from_values(&vals10);
        assert_eq!(batch10.mask, 0xFF); // Should only use first 8
        assert_eq!(batch10.values.len(), 8); // Array size is fixed at 8
    }

    #[test]
    fn test_scoped_value() {
        let v = Value::Immediate(10.0);
        let scoped = ScopedValue::new(&v);

        let result = scoped.add_immediate(5.0);
        assert!(matches!(result, Value::Immediate(15.0)));
    }

    #[test]
    fn test_pooled_context() {
        let result = PooledGradientContext::compute_with_pool(|| {
            // Simulate gradient computation
            vec![1.0, 2.0, 3.0]
        });

        assert_eq!(result, vec![1.0, 2.0, 3.0]);
    }
}
