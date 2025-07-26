//! Memory usage tests to ensure distributions don't leak memory
//!
//! These tests track memory allocations and verify that distributions
//! properly clean up resources.
//!
//! Note: These tests must run serially because they use a global allocator.
//! Running them concurrently will cause flaky failures.

#![allow(clippy::many_single_char_names)]

use aleator_core::backend::{ComputeBackend, NativeBackend, TensorOps};
use aleator_core::distributions::{Distribution, beta, gamma, normal, uniform};
use aleator_core::test_utils::test_rng;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Custom allocator that tracks memory usage
struct TrackingAllocator {
    allocated: AtomicUsize,
    deallocated: AtomicUsize,
    peak: AtomicUsize,
}

impl TrackingAllocator {
    const fn new() -> Self {
        Self {
            allocated: AtomicUsize::new(0),
            deallocated: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
        }
    }

    fn reset(&self) {
        self.allocated.store(0, Ordering::Relaxed);
        self.deallocated.store(0, Ordering::Relaxed);
        self.peak.store(0, Ordering::Relaxed);
    }

    fn current_usage(&self) -> usize {
        let allocated = self.allocated.load(Ordering::Relaxed);
        let deallocated = self.deallocated.load(Ordering::Relaxed);
        allocated.saturating_sub(deallocated)
    }

    fn update_peak(&self, current: usize) {
        let mut peak = self.peak.load(Ordering::Relaxed);
        while current > peak {
            match self
                .peak
                .compare_exchange_weak(peak, current, Ordering::Relaxed, Ordering::Relaxed)
            {
                Ok(_) => break,
                Err(new_peak) => peak = new_peak,
            }
        }
    }
}

unsafe impl GlobalAlloc for TrackingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            let size = layout.size();
            let allocated = self.allocated.fetch_add(size, Ordering::Relaxed).saturating_add(size);
            let deallocated = self.deallocated.load(Ordering::Relaxed);
            let current = allocated.saturating_sub(deallocated);
            self.update_peak(current);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        self.deallocated.fetch_add(layout.size(), Ordering::Relaxed);
    }
}

#[global_allocator]
static ALLOCATOR: TrackingAllocator = TrackingAllocator::new();

// Mutex to serialize memory tests
static MEMORY_TEST_LOCK: Mutex<()> = Mutex::new(());

#[test]
#[ignore = "Must be run serially due to global allocator"]
fn test_no_memory_leaks_in_operations() {
    // Handle poisoned mutex gracefully
    let _guard = match MEMORY_TEST_LOCK.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    ALLOCATOR.reset();
    let initial_usage = ALLOCATOR.current_usage();

    let backend = NativeBackend::<f64>::new();

    // Perform various operations
    {
        let dist = normal(&backend, 0.0, 1.0);
        let mut rng = test_rng(42);

        // Sample multiple times
        for _ in 0..100 {
            let _ = dist.sample(&mut rng);
        }
    } // dist should be dropped here

    // Allow some variance for global state, but should be roughly the same
    let final_usage = ALLOCATOR.current_usage();
    let leak_threshold = 50_000; // 50KB tolerance for global state

    assert!(
        final_usage <= initial_usage + leak_threshold,
        "Memory leak detected: initial={}, final={}, diff={}",
        initial_usage,
        final_usage,
        final_usage.saturating_sub(initial_usage)
    );
}

#[test]
#[ignore = "Must be run serially due to global allocator"]
fn test_distribution_memory_usage() {
    // Handle poisoned mutex gracefully
    let _guard = match MEMORY_TEST_LOCK.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    ALLOCATOR.reset();
    let backend = NativeBackend::<f64>::new();

    // Test that distributions don't use excessive memory
    let initial = ALLOCATOR.current_usage();

    let _normal = normal(&backend, 0.0, 1.0);
    let _uniform = uniform(&backend, 0.0, 1.0);
    let _beta = beta(&backend, 2.0, 2.0);
    let _gamma = gamma(&backend, 2.0, 1.0);

    let after_creation = ALLOCATOR.current_usage();
    let used = after_creation.saturating_sub(initial);

    // Each distribution should use less than 1KB
    assert!(used < 4_000, "Distributions using too much memory: {used} bytes");
}

#[test]
#[ignore = "Must be run serially due to global allocator"]
fn test_distribution_batch_operations_memory() {
    // Handle poisoned mutex gracefully
    let _guard = match MEMORY_TEST_LOCK.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    ALLOCATOR.reset();
    let backend = NativeBackend::<f64>::new();

    let initial = ALLOCATOR.current_usage();
    let dist = normal(&backend, 0.0, 1.0);

    // Test batch sampling memory usage
    {
        let mut rng = test_rng(42);
        let samples = dist.sample_n(&mut rng, 1000);
        assert_eq!(samples.len(), 1000);

        // Check memory usage during batch operation
        let during = ALLOCATOR.current_usage();
        let batch_memory = during.saturating_sub(initial);

        // Should be reasonable for 1000 samples (each tensor is small)
        assert!(
            batch_memory < 100_000,
            "Batch operation using too much memory: {batch_memory} bytes",
        );
    }

    // Memory should be mostly freed after batch
    let final_usage = ALLOCATOR.current_usage();
    assert!(final_usage < initial + 10_000, "Memory not freed after batch operation");
}

#[test]
#[ignore = "Must be run serially due to global allocator"]
fn test_chain_operations_memory() {
    // This test verifies that chained operations don't leak memory
    // by checking that memory usage stays bounded
    // Handle poisoned mutex gracefully
    let _guard = match MEMORY_TEST_LOCK.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };

    // Run the operations twice and compare memory usage
    // The second run should use similar or less memory (no accumulation)

    ALLOCATOR.reset();
    let backend = NativeBackend::<f64>::new();

    // First run to warm up
    let a = backend.scalar(2.0);
    let b = backend.scalar(3.0);

    for _ in 0..50 {
        let c = backend.add(&a, &b);
        let d = backend.mul(&c, &a);
        let e = backend.exp(&d);
        let _ = backend.log(&e);
    }

    let memory_after_first = ALLOCATOR.current_usage();

    // Second run - should reuse memory, not accumulate
    for _ in 0..50 {
        let c = backend.add(&a, &b);
        let d = backend.mul(&c, &a);
        let e = backend.exp(&d);
        let _ = backend.log(&e);
    }

    let memory_after_second = ALLOCATOR.current_usage();

    // Memory should not have grown significantly
    let growth = memory_after_second.saturating_sub(memory_after_first);

    assert!(
        growth < 10_000,
        "Memory grew by {growth} bytes between runs (first: {memory_after_first}, second: {memory_after_second}), indicating a leak",
    );
}

#[test]
#[ignore = "Must be run serially due to global allocator"]
fn test_tensor_operations_memory() {
    // Handle poisoned mutex gracefully
    let _guard = match MEMORY_TEST_LOCK.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    ALLOCATOR.reset();
    let backend = NativeBackend::<f64>::new();

    let initial = ALLOCATOR.current_usage();

    // Create and manipulate tensors
    {
        let data = vec![1.0; 1000];
        let tensor = backend.create_from_slice(&data, &[10, 100]);

        let reshaped = backend.reshape(&tensor, &[1000]);
        let broadcasted = backend.broadcast(&backend.scalar(2.0), &[1000]);
        let result = backend.mul(&reshaped, &broadcasted);

        assert_eq!(result.shape(), &[1000]);
    }

    let final_usage = ALLOCATOR.current_usage();
    let leak_threshold = 20_000; // 20KB tolerance

    assert!(
        final_usage <= initial + leak_threshold,
        "Tensor operations leaked memory: {} bytes",
        final_usage.saturating_sub(initial)
    );
}

#[test]
#[ignore = "Must be run serially due to global allocator"]
fn test_long_running_operations() {
    // Handle poisoned mutex gracefully
    let _guard = match MEMORY_TEST_LOCK.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    ALLOCATOR.reset();
    let backend = NativeBackend::<f64>::new();

    let initial = ALLOCATOR.current_usage();
    let dist = uniform(&backend, 0.0, 1.0);
    let mut rng = test_rng(42);

    // Simulate long-running operation
    for _ in 0..10_000 {
        let sample = dist.sample(&mut rng);
        let _ = dist.log_prob(&sample);
    }

    let final_usage = ALLOCATOR.current_usage();
    let memory_growth = final_usage.saturating_sub(initial);

    // Memory usage should not grow significantly over time
    assert!(
        memory_growth < 50_000,
        "Memory usage grew too much during long operation: {memory_growth} bytes",
    );
}
