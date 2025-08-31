//! Memory usage tests to ensure distributions don't leak memory
//!
//! These tests track memory allocations and verify that distributions
//! properly clean up resources.
//!
//! Note: These tests must run serially because they use a global allocator.
//! Running them concurrently will cause flaky failures.

#![allow(clippy::many_single_char_names)]
#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::panic)]
#![allow(clippy::unwrap_used)]

use aleator_distributions::test_utils::test_rng;
use aleator_distributions::{Distribution, beta, categorical, gamma, normal, uniform};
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
                Err(actual) => peak = actual,
            }
        }
    }
}

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for TrackingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            self.allocated.fetch_add(layout.size(), Ordering::Relaxed);
            let current = self.current_usage();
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

/// Mutex to ensure tests run serially
static TEST_MUTEX: Mutex<()> = Mutex::new(());

/// Helper to run a test with memory tracking
fn with_memory_tracking<F: FnOnce()>(f: F) -> (usize, usize) {
    let _guard = TEST_MUTEX.lock().unwrap();

    // Reset allocator stats
    ALLOCATOR.reset();

    // Run the test
    f();

    // Get final stats
    let final_usage = ALLOCATOR.current_usage();
    let peak_usage = ALLOCATOR.peak.load(Ordering::Relaxed);

    (final_usage, peak_usage)
}

#[test]
fn test_normal_distribution_memory() {
    let (final_usage, peak_usage) = with_memory_tracking(|| {
        let mut rng = test_rng(42);

        // Create and sample from normal distribution
        let dist = normal(0.0, 1.0);
        for _ in 0..10_000 {
            let _ = dist.sample(&mut rng);
        }

        // Distribution should be dropped here
    });

    // Normal distribution is simple and shouldn't leak
    assert!(
        final_usage < 12_000,
        "Normal distribution leaked memory: {final_usage} bytes"
    );
    assert!(
        peak_usage < 60_000,
        "Normal distribution used too much peak memory: {peak_usage} bytes"
    );
}

#[test]
fn test_categorical_distribution_memory() {
    let (final_usage, peak_usage) = with_memory_tracking(|| {
        let mut rng = test_rng(42);

        // Create categorical with many categories
        let probs: Vec<f64> = (0..100).map(|i| f64::from(i + 1)).collect();
        let dist = categorical(&probs);

        for _ in 0..10_000 {
            let _ = dist.sample(&mut rng);
        }

        // Distribution should be dropped here
    });

    // Categorical may allocate for normalized probabilities
    // But should clean up after itself
    assert!(
        final_usage < 12_000,
        "Categorical distribution leaked memory: {final_usage} bytes"
    );
    assert!(
        peak_usage < 60_000,
        "Categorical distribution used too much peak memory: {peak_usage} bytes"
    );
}

#[test]
fn test_multiple_distributions_memory() {
    let (final_usage, peak_usage) = with_memory_tracking(|| {
        let mut rng = test_rng(42);

        // Create multiple distributions
        let n = normal(0.0, 1.0);
        let u = uniform(0.0, 1.0);
        let b = beta(2.0, 2.0);
        let g = gamma(2.0, 1.0);

        // Sample from all
        for _ in 0..1_000 {
            let _ = n.sample(&mut rng);
            let _ = u.sample(&mut rng);
            let _ = b.sample(&mut rng);
            let _ = g.sample(&mut rng);
        }

        // All distributions should be dropped here
    });

    // Should clean up all allocations
    assert!(
        final_usage < 12_000,
        "Multiple distributions leaked memory: {final_usage} bytes"
    );
    assert!(
        peak_usage < 60_000,
        "Multiple distributions used too much peak memory: {peak_usage} bytes"
    );
}

#[test]
fn test_distribution_cloning_memory() {
    let (final_usage, peak_usage) = with_memory_tracking(|| {
        let mut rng = test_rng(42);

        // Create and clone distributions
        let original = categorical(&[0.2, 0.3, 0.5]);
        let cloned = original.clone();

        // Sample from both
        for _ in 0..1_000 {
            let _ = original.sample(&mut rng);
            let _ = cloned.sample(&mut rng);
        }

        // Both should be dropped here
    });

    // Cloning should properly manage memory
    assert!(
        final_usage < 12_000,
        "Cloned distributions leaked memory: {final_usage} bytes"
    );
    assert!(
        peak_usage < 60_000,
        "Cloned distributions used too much peak memory: {peak_usage} bytes"
    );
}

#[test]
fn test_repeated_creation_memory() {
    let (final_usage, peak_usage) = with_memory_tracking(|| {
        let mut rng = test_rng(42);

        // Repeatedly create and drop distributions
        for _ in 0..1_000 {
            let dist = normal(0.0, 1.0);
            let _ = dist.sample(&mut rng);
            // dist dropped here
        }
    });

    // Should not accumulate memory over iterations
    assert!(
        final_usage < 12_000,
        "Repeated creation leaked memory: {final_usage} bytes"
    );
    assert!(
        peak_usage < 60_000,
        "Repeated creation used too much peak memory: {peak_usage} bytes"
    );
}
