//! Zero-allocation memory pool for gradient computations.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::inline_always)]

use std::alloc::{Layout, alloc, dealloc};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Memory requirements for a compiled gradient function.
#[derive(Clone, Copy, Debug)]
pub struct MemoryRequirements {
    /// Maximum number of f64 values needed.
    pub max_values: usize,

    /// Maximum number of f64 adjoints (gradients) needed.
    pub max_adjoints: usize,

    /// Maximum scratch space needed (in f64s).
    pub max_scratch: usize,
}

impl MemoryRequirements {
    /// Calculate total bytes needed.
    pub const fn total_bytes(&self) -> usize {
        (self.max_values + self.max_adjoints + self.max_scratch) * std::mem::size_of::<f64>()
    }
}

impl Default for MemoryRequirements {
    fn default() -> Self {
        Self {
            // Increased defaults to handle larger models
            max_values: 4096,
            max_adjoints: 4096,
            max_scratch: 4096,
        }
    }
}

/// A pre-allocated memory pool for zero-allocation gradient computation.
pub struct MemoryPool {
    /// Raw memory pointer.
    memory: NonNull<u8>,

    /// Layout used for allocation.
    layout: Layout,

    /// Total size in bytes.
    size: usize,

    /// Current allocation offsets (in bytes).
    value_offset: AtomicUsize,
    adjoint_offset: AtomicUsize,
    scratch_offset: AtomicUsize,

    /// Boundaries for each section.
    values_end: usize,
    adjoints_end: usize,
}

impl MemoryPool {
    /// Create a new memory pool with the given requirements.
    ///
    /// # Panics
    ///
    /// Panics if memory layout is invalid or allocation fails.
    /// These are unrecoverable system-level failures.
    pub fn new(requirements: MemoryRequirements) -> Self {
        // Calculate section sizes with alignment
        const CACHE_LINE: usize = 64;
        let align_up = |size: usize| size.div_ceil(CACHE_LINE) * CACHE_LINE;

        let values_size = align_up(requirements.max_values * 8);
        let adjoints_size = align_up(requirements.max_adjoints * 8);
        let scratch_size = align_up(requirements.max_scratch * 8);

        let total_size = values_size + adjoints_size + scratch_size;

        // Allocate aligned memory
        #[allow(clippy::expect_used)] // System-level failure, panic is appropriate
        let layout = Layout::from_size_align(total_size, CACHE_LINE).expect("Invalid memory layout");

        let memory = unsafe {
            let ptr = alloc(layout);
            assert!(!ptr.is_null(), "Failed to allocate memory pool");

            // Zero-initialize
            std::ptr::write_bytes(ptr, 0, total_size);

            NonNull::new_unchecked(ptr)
        };

        Self {
            memory,
            layout,
            size: total_size,
            value_offset: AtomicUsize::new(0),
            adjoint_offset: AtomicUsize::new(values_size),
            scratch_offset: AtomicUsize::new(values_size + adjoints_size),
            values_end: values_size,
            adjoints_end: values_size + adjoints_size,
        }
    }

    /// Reset all allocation pointers without deallocating memory.
    #[inline(always)]
    pub fn reset(&self) {
        // Use SeqCst ordering to ensure all previous writes are visible
        self.value_offset.store(0, Ordering::SeqCst);
        self.adjoint_offset.store(self.values_end, Ordering::SeqCst);
        self.scratch_offset.store(self.adjoints_end, Ordering::SeqCst);

        // Clear memory to prevent stale data issues
        unsafe {
            std::ptr::write_bytes(self.memory.as_ptr(), 0, self.size);
        }
    }

    /// Get a pointer to the raw memory (for passing to compiled functions).
    #[inline(always)]
    pub const fn as_ptr(&self) -> *mut u8 {
        self.memory.as_ptr()
    }

    /// Allocate space for values.
    #[inline]
    pub fn allocate_values(&self, count: usize) -> Option<*mut f64> {
        let size = count * std::mem::size_of::<f64>();
        let offset = self.value_offset.fetch_add(size, Ordering::Relaxed);

        if offset + size > self.values_end {
            return None;
        }

        unsafe { Some(self.memory.as_ptr().add(offset).cast()) }
    }

    /// Allocate space for adjoints (gradients).
    #[inline]
    pub fn allocate_adjoints(&self, count: usize) -> Option<*mut f64> {
        let size = count * std::mem::size_of::<f64>();
        let base = self.values_end;
        let offset = self.adjoint_offset.fetch_add(size, Ordering::Relaxed) - base;

        if base + offset + size > self.adjoints_end {
            return None;
        }

        unsafe { Some(self.memory.as_ptr().add(base + offset).cast()) }
    }

    /// Allocate scratch space.
    #[inline]
    pub fn allocate_scratch(&self, count: usize) -> Option<*mut f64> {
        let size = count * std::mem::size_of::<f64>();
        let base = self.adjoints_end;
        let offset = self.scratch_offset.fetch_add(size, Ordering::Relaxed) - base;

        if base + offset + size > self.size {
            return None;
        }

        unsafe { Some(self.memory.as_ptr().add(base + offset).cast()) }
    }

    /// Get values section as a slice (for debugging).
    ///
    /// # Safety
    ///
    /// Caller must ensure `len` does not exceed allocated values capacity.
    #[cfg(test)]
    pub const unsafe fn values_slice(&self, len: usize) -> &[f64] {
        unsafe { std::slice::from_raw_parts(self.memory.as_ptr().cast(), len) }
    }

    /// Get adjoints section as a slice (for debugging).
    ///
    /// # Safety
    ///
    /// Caller must ensure `len` does not exceed allocated adjoints capacity.
    #[cfg(test)]
    pub const unsafe fn adjoints_slice(&self, len: usize) -> &[f64] {
        unsafe { std::slice::from_raw_parts(self.memory.as_ptr().add(self.values_end).cast(), len) }
    }
}

impl Drop for MemoryPool {
    fn drop(&mut self) {
        unsafe {
            dealloc(self.memory.as_ptr(), self.layout);
        }
    }
}

// Safety: MemoryPool manages its own memory and uses atomic operations for offsets
unsafe impl Send for MemoryPool {}
unsafe impl Sync for MemoryPool {}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    #[test]
    fn test_memory_pool_allocation() {
        let requirements = MemoryRequirements {
            max_values: 100,
            max_adjoints: 100,
            max_scratch: 50,
        };

        let pool = MemoryPool::new(requirements);

        // Test value allocation
        let values = pool.allocate_values(10).unwrap();
        assert!(!values.is_null());

        // Test adjoint allocation
        let adjoints = pool.allocate_adjoints(10).unwrap();
        assert!(!adjoints.is_null());

        // Test scratch allocation
        let scratch = pool.allocate_scratch(10).unwrap();
        assert!(!scratch.is_null());

        // Verify different sections don't overlap
        assert_ne!(values as usize, adjoints as usize);
        assert_ne!(values as usize, scratch as usize);
        assert_ne!(adjoints as usize, scratch as usize);
    }

    #[test]
    fn test_memory_pool_reset() {
        let requirements = MemoryRequirements {
            max_values: 10,
            max_adjoints: 10,
            max_scratch: 10,
        };

        let pool = MemoryPool::new(requirements);

        // Allocate some memory
        let ptr1 = pool.allocate_values(5).unwrap();
        pool.allocate_adjoints(5).unwrap();

        // Reset the pool
        pool.reset();

        // Should get the same pointer after reset
        let ptr2 = pool.allocate_values(5).unwrap();
        assert_eq!(ptr1, ptr2);
    }
}
