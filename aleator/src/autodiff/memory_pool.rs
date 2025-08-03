//! Memory pool for computation tapes to avoid allocation overhead.
//!
//! This module provides memory pooling optimization for repeated gradient
//! computations, which is critical for NUTS performance during high-frequency
//! gradient evaluations.

use crate::autodiff::tape::ComputationTape;
use std::cell::RefCell;
use std::collections::VecDeque;

/// Memory pool for computation tapes to avoid allocation overhead
///
/// Critical for NUTS performance during high-frequency gradient computation.
/// Maintains a pool of pre-allocated tapes that can be reused across
/// multiple gradient evaluations.
pub struct TapePool {
    /// Queue of available tapes
    available_tapes: VecDeque<ComputationTape>,
    /// Maximum number of tapes to keep in pool
    max_pool_size: usize,
    /// Default capacity for new tapes
    default_capacity: usize,
}

impl TapePool {
    /// Create new tape pool
    ///
    /// # Arguments
    /// * `max_size` - Maximum number of tapes to keep in pool
    /// * `default_capacity` - Default capacity for new tapes
    ///
    /// # Returns
    /// New tape pool instance
    pub fn new(max_size: usize, default_capacity: usize) -> Self {
        Self {
            available_tapes: VecDeque::with_capacity(max_size),
            max_pool_size: max_size,
            default_capacity,
        }
    }

    /// Get a tape from the pool (or create new if pool is empty)
    ///
    /// # Returns
    /// A computation tape ready for use
    pub fn acquire(&mut self) -> ComputationTape {
        self.available_tapes
            .pop_front()
            .unwrap_or_else(|| ComputationTape::with_capacity(self.default_capacity))
    }

    /// Return a tape to the pool for reuse
    ///
    /// The tape is cleared but its allocated memory is preserved.
    /// If the pool is full, the tape is dropped and deallocated.
    ///
    /// # Arguments
    /// * `tape` - Tape to return to pool
    pub fn release(&mut self, mut tape: ComputationTape) {
        if self.available_tapes.len() < self.max_pool_size {
            tape.clear(); // Reset but preserve allocated memory
            self.available_tapes.push_back(tape);
        }
        // If pool is full, let the tape drop and deallocate
    }

    /// Get current pool size
    pub fn size(&self) -> usize {
        self.available_tapes.len()
    }

    /// Check if pool is empty
    pub fn is_empty(&self) -> bool {
        self.available_tapes.is_empty()
    }

    /// Clear all tapes from pool
    pub fn clear(&mut self) {
        self.available_tapes.clear();
    }
}

impl Default for TapePool {
    fn default() -> Self {
        Self::new(8, 256) // Reasonable defaults
    }
}

// Thread-local tape pool for zero-contention access
// Using thread-local storage eliminates synchronization overhead
// in multi-threaded NUTS implementations.
thread_local! {
    static TAPE_POOL: RefCell<TapePool> = RefCell::new(TapePool::new(8, 256));
}

/// Get a tape from the thread-local pool
///
/// # Returns
/// A computation tape ready for use
pub fn acquire_tape() -> ComputationTape {
    TAPE_POOL.with(|pool| pool.borrow_mut().acquire())
}

/// Return a tape to the thread-local pool
///
/// # Arguments
/// * `tape` - Tape to return to pool
pub fn release_tape(tape: ComputationTape) {
    TAPE_POOL.with(|pool| pool.borrow_mut().release(tape));
}

/// Get current thread-local pool size (for debugging/monitoring)
///
/// # Returns
/// Number of tapes currently in the thread-local pool
pub fn pool_size() -> usize {
    TAPE_POOL.with(|pool| pool.borrow().size())
}

/// Clear the thread-local pool (for testing)
pub fn clear_pool() {
    TAPE_POOL.with(|pool| pool.borrow_mut().clear());
}

/// RAII wrapper for automatic tape management
///
/// Automatically acquires a tape on creation and returns it to the
/// pool when dropped. Ensures proper cleanup even if errors occur.
pub struct TapeGuard {
    /// The managed tape (None after tape is extracted)
    tape: Option<ComputationTape>,
}

impl TapeGuard {
    /// Create new tape guard
    ///
    /// # Returns
    /// Guard that manages a tape from the pool
    pub fn new() -> Self {
        Self {
            tape: Some(acquire_tape()),
        }
    }

    /// Get mutable reference to the tape
    ///
    /// # Returns
    /// Mutable reference to the managed tape
    ///
    /// # Panics
    /// Panics if tape has already been extracted
    #[allow(clippy::unreachable)] // Justified: represents type invariant
    pub fn tape(&mut self) -> &mut ComputationTape {
        self.tape.as_mut().unwrap_or_else(|| {
            // This should never happen due to the invariant that TapeGuard
            // always contains a tape until extract() is called
            unreachable!("TapeGuard should always contain a tape")
        })
    }

    /// Extract the tape from the guard
    ///
    /// After calling this method, the tape will not be returned to the pool
    /// when the guard is dropped. Use this when you need to transfer ownership.
    ///
    /// # Returns
    /// The managed tape
    ///
    /// # Panics
    /// Panics if tape has already been extracted
    #[allow(clippy::unreachable)] // Justified: represents type invariant
    pub fn extract(mut self) -> ComputationTape {
        self.tape.take().unwrap_or_else(|| {
            // This should never happen due to the invariant that TapeGuard
            // always contains a tape until extract() is called
            unreachable!("TapeGuard should always contain a tape")
        })
    }
}

impl Default for TapeGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for TapeGuard {
    fn drop(&mut self) {
        if let Some(tape) = self.tape.take() {
            release_tape(tape);
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing)]
    use super::*;

    #[test]
    fn test_tape_pool_basic_operations() {
        let mut pool = TapePool::new(3, 128);
        assert!(pool.is_empty());
        assert_eq!(pool.size(), 0);

        // Acquire from empty pool creates new tape
        let tape1 = pool.acquire();
        assert!(pool.is_empty());

        // Release tape back to pool
        pool.release(tape1);
        assert_eq!(pool.size(), 1);
        assert!(!pool.is_empty());

        // Acquire reuses pooled tape
        let _tape2 = pool.acquire();
        assert!(pool.is_empty());
    }

    #[test]
    fn test_tape_pool_capacity_limit() {
        let mut pool = TapePool::new(2, 128);

        // Fill pool to capacity
        let tape1 = ComputationTape::new();
        let tape2 = ComputationTape::new();
        let tape3 = ComputationTape::new(); // This one should be dropped

        pool.release(tape1);
        pool.release(tape2);
        assert_eq!(pool.size(), 2);

        // Releasing third tape shouldn't increase pool size
        pool.release(tape3);
        assert_eq!(pool.size(), 2); // Still at capacity
    }

    #[test]
    fn test_tape_guard() {
        clear_pool(); // Start with empty pool

        {
            let mut guard = TapeGuard::new();
            let tape = guard.tape();

            // Use the tape
            let _var_idx = tape.create_variable(5.0).unwrap();

            // Guard will automatically return tape to pool when dropped
        }

        // Pool should now have one tape
        assert_eq!(pool_size(), 1);
    }

    #[test]
    fn test_tape_guard_extract() {
        clear_pool();

        let guard = TapeGuard::new();
        let _tape = guard.extract(); // Extract tape, preventing auto-return

        // Pool should remain empty since tape was extracted
        assert_eq!(pool_size(), 0);
    }

    #[test]
    fn test_thread_local_pool_operations() {
        clear_pool();

        let tape1 = acquire_tape();
        let tape2 = acquire_tape();

        assert_eq!(pool_size(), 0); // Pool should be empty after acquiring

        release_tape(tape1);
        release_tape(tape2);

        assert_eq!(pool_size(), 2); // Both tapes returned to pool

        clear_pool();
        assert_eq!(pool_size(), 0);
    }

    #[test]
    fn test_pool_default() {
        let pool = TapePool::default();
        assert_eq!(pool.max_pool_size, 8);
        assert_eq!(pool.default_capacity, 256);
        assert!(pool.is_empty());
    }
}
