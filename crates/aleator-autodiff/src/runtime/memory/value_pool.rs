//! Optimized memory pool for Value operations.
//!
//! This module provides a high-performance allocation strategy for Value
//! temporaries without changing the public Value API.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::inline_always)]

use std::cell::RefCell;

use crate::api::values::Value;
use crate::compiler::graphs::nodes::NodeId;

/// Pool of pre-allocated Values for reuse.
///
/// This pool maintains a free list of Value objects to avoid
/// repeated allocations during expression evaluation.
pub struct ValuePool {
    /// Free list of available Values
    free_values: Vec<Value>,
    /// Maximum pool size to prevent unbounded growth
    max_size: usize,
    /// Statistics for monitoring
    #[cfg(debug_assertions)]
    stats: PoolStats,
}

#[cfg(debug_assertions)]
#[derive(Debug, Default)]
struct PoolStats {
    hits: usize,      // Pool had value available
    misses: usize,    // Had to allocate new
    returns: usize,   // Values returned to pool
    peak_size: usize, // Maximum pool size reached
}

impl ValuePool {
    /// Default pool size - tuned for typical usage
    const DEFAULT_SIZE: usize = 256;
    /// Maximum pool size to prevent memory leaks
    const MAX_SIZE: usize = 4096;

    /// Create a new value pool.
    pub fn new() -> Self {
        Self::with_capacity(Self::DEFAULT_SIZE)
    }

    /// Create a pool with specified capacity.
    pub fn with_capacity(capacity: usize) -> Self {
        let capacity = capacity.min(Self::MAX_SIZE);
        let mut free_values = Vec::with_capacity(capacity);

        // Pre-allocate some Values
        for _ in 0..capacity / 4 {
            free_values.push(Value::Immediate(0.0));
        }

        Self {
            free_values,
            max_size: capacity,
            #[cfg(debug_assertions)]
            stats: PoolStats::default(),
        }
    }

    /// Get a Value from the pool or allocate a new one.
    #[inline(always)]
    pub fn acquire_immediate(&mut self, val: f64) -> Value {
        #[cfg(debug_assertions)]
        {
            if self.free_values.is_empty() {
                self.stats.misses += 1;
            } else {
                self.stats.hits += 1;
            }
        }

        if let Some(mut value) = self.free_values.pop() {
            // Reuse existing Value
            match &mut value {
                Value::Immediate(v) => *v = val,
                Value::Node(_) => value = Value::Immediate(val),
            }
            value
        } else {
            // Allocate new
            Value::Immediate(val)
        }
    }

    /// Get a Value for a node.
    #[inline(always)]
    pub fn acquire_node(&mut self, id: NodeId) -> Value {
        #[cfg(debug_assertions)]
        {
            if self.free_values.is_empty() {
                self.stats.misses += 1;
            } else {
                self.stats.hits += 1;
            }
        }

        if let Some(mut value) = self.free_values.pop() {
            // Reuse existing Value
            match &mut value {
                Value::Immediate(_) => value = Value::Node(id),
                Value::Node(n) => *n = id,
            }
            value
        } else {
            // Allocate new
            Value::Node(id)
        }
    }

    /// Return a Value to the pool for reuse.
    #[inline(always)]
    pub fn release(&mut self, value: Value) {
        #[cfg(debug_assertions)]
        {
            self.stats.returns += 1;
            self.stats.peak_size = self.stats.peak_size.max(self.free_values.len() + 1);
        }

        if self.free_values.len() < self.max_size {
            self.free_values.push(value);
        }
        // Otherwise drop the value (don't grow pool unbounded)
    }

    /// Clear the pool, releasing all cached values.
    pub fn clear(&mut self) {
        self.free_values.clear();

        #[cfg(debug_assertions)]
        if self.stats.hits + self.stats.misses > 0 {
            let hit_rate = self.stats.hits as f64 / (self.stats.hits + self.stats.misses) as f64;
            tracing::debug!(
                "ValuePool stats: {:.1}% hit rate ({} hits, {} misses), peak size: {}",
                hit_rate * 100.0,
                self.stats.hits,
                self.stats.misses,
                self.stats.peak_size
            );
        }
    }
}

impl Default for ValuePool {
    fn default() -> Self {
        Self::new()
    }
}

// Thread-local pool instance
thread_local! {
    static VALUE_POOL: RefCell<ValuePool> = RefCell::new(ValuePool::new());
}

/// Optimized Value creation using the pool.
pub struct PooledValue;

impl PooledValue {
    /// Create an immediate value, potentially from the pool.
    #[inline(always)]
    pub fn immediate(val: f64) -> Value {
        // For immediate values, pooling has minimal benefit
        // since they're already cheap to create
        Value::Immediate(val)
    }

    /// Create a node value, potentially from the pool.
    #[inline(always)]
    pub fn node(id: NodeId) -> Value {
        VALUE_POOL.with(|pool| pool.borrow_mut().acquire_node(id))
    }

    /// Return a value to the pool if possible.
    ///
    /// This should be called when a Value is no longer needed
    /// but before it goes out of scope.
    #[inline(always)]
    pub fn release(value: Value) {
        VALUE_POOL.with(|pool| pool.borrow_mut().release(value));
    }

    /// Clear the thread-local pool.
    pub fn clear_pool() {
        VALUE_POOL.with(|pool| pool.borrow_mut().clear());
    }
}

/// RAII guard that clears the pool on drop.
pub struct PoolScope {
    _private: (),
}

impl Default for PoolScope {
    fn default() -> Self {
        Self::new()
    }
}

impl PoolScope {
    /// Create a new pool scope that will clear the pool on drop.
    pub fn new() -> Self {
        Self { _private: () }
    }
}

impl Drop for PoolScope {
    fn drop(&mut self) {
        PooledValue::clear_pool();
    }
}

/// Optimized binary operation that reuses Values from the pool.
///
/// This is a demonstration of how operations could be optimized
/// to reduce allocations by reusing temporary Values.
#[inline(always)]
pub fn pooled_add(a: Value, b: Value) -> Value {
    match (&a, &b) {
        (Value::Immediate(x), Value::Immediate(y)) => {
            // Direct computation, no allocation needed
            Value::Immediate(x + y)
        }
        _ => {
            // Complex node operations are not yet pooled - fallback to regular addition
            // This is a performance optimization that can be added later without breaking API
            a + b
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pool_basic() {
        let mut pool = ValuePool::with_capacity(10);

        // Acquire and release
        let v1 = pool.acquire_immediate(1.0);
        let v2 = pool.acquire_immediate(2.0);

        pool.release(v1);
        pool.release(v2);

        // Should reuse from pool
        let v3 = pool.acquire_immediate(3.0);
        assert!(matches!(v3, Value::Immediate(3.0)));
    }

    #[test]
    fn test_pool_node_reuse() {
        let mut pool = ValuePool::with_capacity(10);

        // Create and release a node value
        let v1 = pool.acquire_node(NodeId(1));
        pool.release(v1);

        // Should reuse the same allocation
        let v2 = pool.acquire_node(NodeId(2));
        assert!(matches!(v2, Value::Node(NodeId(2))));
    }

    #[test]
    fn test_pool_max_size() {
        let mut pool = ValuePool::with_capacity(2);

        // Release more than max size
        for i in 0..10 {
            pool.release(Value::Immediate(f64::from(i)));
        }

        // Pool should not grow unbounded
        assert!(pool.free_values.len() <= 2);
    }

    #[test]
    fn test_thread_local_pool() {
        let v1 = PooledValue::node(NodeId(1));
        let v2 = PooledValue::node(NodeId(2));

        PooledValue::release(v1);
        PooledValue::release(v2);

        let v3 = PooledValue::node(NodeId(3));
        assert!(matches!(v3, Value::Node(NodeId(3))));

        PooledValue::clear_pool();
    }
}
