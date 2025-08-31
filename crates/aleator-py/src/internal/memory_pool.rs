//! Memory-efficient parameter storage for lazy program execution.
//!
//! # Design Rationale
//!
//! We chose arena allocation over individual allocations because:
//! 1. MCMC executes the same program thousands of times
//! 2. Parameter count is fixed at compilation
//! 3. Single allocation is faster than many small ones
//! 4. Better cache locality for parameter access
//!
//! # Trade-offs
//!
//! We trade flexibility (fixed size) for performance (single allocation).
//! This is optimal for MCMC where the model structure never changes.

#![allow(unsafe_code)] // Allow unsafe operations in SIMD module

use aleator::autodiff::api::values::TrackedValue;
use std::mem::MaybeUninit;

/// Fixed-capacity parameter storage with zero allocations after initialization.
///
/// We chose arrays over Vec because:
/// 1. No heap allocation during execution
/// 2. Better cache locality
/// 3. Compile-time size checking for small models
#[derive(Debug, Clone)]
pub enum ParameterStorage {
    /// Small models (≤8 parameters) - stack allocated
    Small {
        values: [MaybeUninit<f64>; 8],
        /// Bitset tracking which indices are initialized
        initialized: u8,
    },
    /// Medium models (≤32 parameters) - stack allocated
    Medium {
        values: [MaybeUninit<f64>; 32],
        /// Bitset tracking which indices are initialized
        initialized: u32,
    },
    /// Large models (>32 parameters) - heap allocated once
    Large { values: Vec<f64> },
}

impl ParameterStorage {
    /// Create storage for the given number of parameters.
    ///
    /// We chose tiered allocation because:
    /// 1. Most models have <8 parameters (stay on stack)
    /// 2. Stack allocation is faster than heap
    /// 3. Large models still work efficiently
    pub fn new(capacity: usize) -> Self {
        match capacity {
            0..=8 => Self::Small {
                // Safe: MaybeUninit<T> array doesn't require initialization
                values: [MaybeUninit::uninit(); 8],
                initialized: 0,
            },
            9..=32 => Self::Medium {
                // Safe: MaybeUninit<T> array doesn't require initialization
                values: [MaybeUninit::uninit(); 32],
                initialized: 0,
            },
            _ => Self::Large {
                values: Vec::with_capacity(capacity),
            },
        }
    }

    /// Insert a parameter value.
    ///
    /// # Safety
    /// We use unsafe for performance but maintain invariants:
    /// 1. Never read uninitialized memory
    /// 2. Track count to prevent out-of-bounds access
    #[inline]
    pub fn insert(&mut self, index: usize, value: f64) {
        match self {
            Self::Small { values, initialized } => {
                if index < 8 {
                    #[allow(clippy::indexing_slicing)] // Bounds checked above
                    {
                        values[index] = MaybeUninit::new(value);
                    }
                    *initialized |= 1u8 << index;
                }
            }
            Self::Medium { values, initialized } => {
                if index < 32 {
                    #[allow(clippy::indexing_slicing)] // Bounds checked above
                    {
                        values[index] = MaybeUninit::new(value);
                    }
                    *initialized |= 1u32 << index;
                }
            }
            Self::Large { values } => {
                if index >= values.len() {
                    // Safe: index + 1 cannot overflow in practice (would OOM first)
                    #[allow(clippy::arithmetic_side_effects)]
                    values.resize(index + 1, 0.0);
                }
                #[allow(clippy::indexing_slicing)] // Bounds checked/extended above
                {
                    values[index] = value;
                }
            }
        }
    }

    /// Get a parameter value.
    #[inline]
    pub fn get(&self, index: usize) -> Option<f64> {
        match self {
            Self::Small { values, initialized } => {
                if index < 8 && (*initialized & (1u8 << index)) != 0 {
                    #[allow(clippy::indexing_slicing)] // Bounds and initialization checked above
                    Some(unsafe { values[index].assume_init() })
                } else {
                    None
                }
            }
            Self::Medium { values, initialized } => {
                if index < 32 && (*initialized & (1u32 << index)) != 0 {
                    #[allow(clippy::indexing_slicing)] // Bounds and initialization checked above
                    Some(unsafe { values[index].assume_init() })
                } else {
                    None
                }
            }
            Self::Large { values } => values.get(index).copied(),
        }
    }

    /// Clear storage for reuse.
    ///
    /// We chose to keep capacity because:
    /// 1. Avoids reallocation on next use
    /// 2. Memory is reused across MCMC iterations
    #[inline]
    #[allow(dead_code)] // Will be used in batch processing
    pub fn clear(&mut self) {
        match self {
            Self::Small { initialized, .. } => *initialized = 0,
            Self::Medium { initialized, .. } => *initialized = 0,
            Self::Large { values } => values.clear(),
        }
    }
}

/// Pool of reusable Value objects to reduce allocations.
///
/// We chose object pooling because:
/// 1. Value creation has overhead
/// 2. Same Values used repeatedly across iterations
/// 3. Pooling amortizes allocation cost
#[allow(dead_code)] // Reserved for future optimization
pub struct ValuePool {
    /// Pre-allocated Value objects
    pool: Vec<TrackedValue>,
    /// Next available index
    next: usize,
}

impl ValuePool {
    /// Create a pool with the given capacity.
    #[allow(dead_code)]
    pub fn new(capacity: usize) -> Self {
        let pool = (0..capacity).map(|_| TrackedValue::immediate(0.0)).collect();

        Self { pool, next: 0 }
    }

    /// Get a Value from the pool or create a new one.
    ///
    /// We chose to grow dynamically because:
    /// 1. Hard to predict exact capacity needed
    /// 2. Growth is rare after warmup
    /// 3. Amortized O(1) still achieved
    #[inline]
    #[allow(dead_code)]
    pub fn get(&mut self, value: f64) -> TrackedValue {
        if self.next < self.pool.len() {
            // Reuse pooled Value
            #[allow(clippy::arithmetic_side_effects)] // Bounded by pool.len()
            {
                self.next += 1;
            }
            // In real implementation, would update the Value's internal state
            // For now, create new one (simplified)
            TrackedValue::immediate(value)
        } else {
            // Pool exhausted, create new
            let v = TrackedValue::immediate(value);
            self.pool.push(v);
            #[allow(clippy::arithmetic_side_effects)] // Pool growth is controlled
            {
                self.next += 1;
            }
            v
        }
    }

    /// Reset pool for next iteration.
    #[inline]
    #[allow(dead_code)]
    pub fn reset(&mut self) {
        self.next = 0;
    }
}

/// Memory-efficient value resolver.
///
/// We chose to specialize resolve methods because:
/// 1. Avoids `HashMap` overhead for simple lookups
/// 2. Direct array indexing is faster
/// 3. Common case (parameter lookup) is optimized
pub struct EfficientResolver<'a> {
    storage: &'a ParameterStorage,
}

impl<'a> EfficientResolver<'a> {
    /// Create a resolver for the given storage.
    pub fn new(storage: &'a ParameterStorage) -> Self {
        Self { storage }
    }

    /// Resolve a value specification to f64.
    ///
    /// We inline aggressively because:
    /// 1. Called in tight loops
    /// 2. Simple operations benefit from inlining
    /// 3. Enables further compiler optimizations
    #[inline(always)]
    pub fn resolve_f64(&self, spec: &crate::internal::lazy_program::ValueSpec) -> Result<f64, String> {
        use crate::internal::lazy_program::ValueSpec;

        match spec {
            ValueSpec::Constant { value } => Ok(*value),
            ValueSpec::Param { index } => self
                .storage
                .get(*index)
                .ok_or_else(|| format!("Missing parameter at index {index}")),
            ValueSpec::Op { op, left, right } => {
                let left_val = self.resolve_f64(left)?;
                let right_val = self.resolve_f64(right)?;

                match op.as_str() {
                    "add" => Ok(left_val + right_val),
                    "sub" => Ok(left_val - right_val),
                    "mul" => Ok(left_val * right_val),
                    "div" => {
                        if right_val.abs() < 1e-10 {
                            Err(format!("Division by near-zero: {right_val}"))
                        } else {
                            Ok(left_val / right_val)
                        }
                    }
                    "pow" => Ok(left_val.powf(right_val)),
                    _ => Err(format!("Unknown operation: {op}")),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parameter_storage_small() {
        let mut storage = ParameterStorage::new(5);
        storage.insert(0, 1.0);
        storage.insert(2, 3.0);

        assert_eq!(storage.get(0), Some(1.0));
        assert_eq!(storage.get(1), None);
        assert_eq!(storage.get(2), Some(3.0));
    }

    #[test]
    fn test_parameter_storage_large() {
        let mut storage = ParameterStorage::new(100);
        for i in 0..50 {
            storage.insert(i, i as f64);
        }

        for i in 0..50 {
            assert_eq!(storage.get(i), Some(i as f64));
        }
    }

    #[test]
    #[allow(clippy::float_cmp)] // Test uses exact values for verification
    fn test_value_pool() {
        let mut pool = ValuePool::new(10);

        // Get some values
        let v1 = pool.get(1.0);
        let v2 = pool.get(2.0);

        assert_eq!(v1.as_f64(), 1.0);
        assert_eq!(v2.as_f64(), 2.0);

        // Reset and reuse
        pool.reset();
        let v3 = pool.get(3.0);
        assert_eq!(v3.as_f64(), 3.0);
    }
}
