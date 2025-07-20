//! Memory usage tests for unified tensor backend
//!
//! These tests ensure that the unified architecture doesn't
//! introduce memory leaks or excessive allocations.

use aleator_core::backend::{ComputeBackend, NativeBackend};
use aleator_core::distributions::*;
use aleator_core::prelude::*;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

// Custom allocator to track memory usage
struct TrackingAllocator {
    allocated: AtomicUsize,
    deallocated: AtomicUsize,
    peak_usage: AtomicUsize,
}

impl TrackingAllocator {
    const fn new() -> Self {
        Self {
            allocated: AtomicUsize::new(0),
            deallocated: AtomicUsize::new(0),
            peak_usage: AtomicUsize::new(0),
        }
    }
    
    fn current_usage(&self) -> usize {
        self.allocated.load(Ordering::Relaxed) - self.deallocated.load(Ordering::Relaxed)
    }
    
    fn peak_usage(&self) -> usize {
        self.peak_usage.load(Ordering::Relaxed)
    }
    
    fn reset(&self) {
        self.allocated.store(0, Ordering::Relaxed);
        self.deallocated.store(0, Ordering::Relaxed);
        self.peak_usage.store(0, Ordering::Relaxed);
    }
    
    fn update_peak(&self, current: usize) {
        let mut peak = self.peak_usage.load(Ordering::Relaxed);
        while current > peak {
            match self.peak_usage.compare_exchange_weak(
                peak,
                current,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(new_peak) => peak = new_peak,
            }
        }
    }
}

unsafe impl GlobalAlloc for TrackingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = System.alloc(layout);
        if !ptr.is_null() {
            let allocated = self.allocated.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            let current = allocated - self.deallocated.load(Ordering::Relaxed);
            self.update_peak(current);
        }
        ptr
    }
    
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout);
        self.deallocated.fetch_add(layout.size(), Ordering::Relaxed);
    }
}

#[global_allocator]
static ALLOCATOR: TrackingAllocator = TrackingAllocator::new();

#[test]
fn test_no_memory_leaks_in_operations() {
    ALLOCATOR.reset();
    let initial_usage = ALLOCATOR.current_usage();
    
    {
        let backend = NativeBackend::<f64>::new();
        
        // Perform many operations
        for _ in 0..1000 {
            let a = backend.scalar(2.0);
            let b = backend.scalar(3.0);
            let _sum = backend.add(&a, &b);
            let _prod = backend.mul(&a, &b);
            let _exp_a = backend.exp(&a);
            let _log_b = backend.log(&b);
            let _sqrt_a = backend.sqrt(&a);
        }
    } // backend and all tensors should be dropped here
    
    // Force garbage collection
    std::hint::black_box(());
    
    let final_usage = ALLOCATOR.current_usage();
    let leaked = final_usage.saturating_sub(initial_usage);
    
    // Allow some slack for allocator overhead and static data
    assert!(leaked < 4096, "Memory leak detected: {} bytes", leaked);
}

#[test]
fn test_tensor_memory_efficiency() {
    let backend = NativeBackend::<f64>::new();
    
    ALLOCATOR.reset();
    let initial_usage = ALLOCATOR.current_usage();
    
    // Create a tensor
    let data: Vec<f64> = (0..1000).map(|i| i as f64).collect();
    let tensor = backend.create_from_slice(&data, &[1000]);
    
    let after_creation = ALLOCATOR.current_usage();
    let creation_overhead = after_creation - initial_usage;
    
    // Should not use significantly more memory than the data itself
    // Allow for Vec overhead, tensor metadata, etc.
    let data_size = data.len() * std::mem::size_of::<f64>();
    assert!(creation_overhead < data_size * 3, 
           "Tensor overhead too high: {} bytes for {} data bytes", 
           creation_overhead, data_size);
    
    drop(tensor);
    
    // Give allocator time to clean up
    std::hint::black_box(());
    
    // Memory should be largely freed (some allocator fragmentation is acceptable)
    let after_drop = ALLOCATOR.current_usage();
    let remaining = after_drop.saturating_sub(initial_usage);
    assert!(remaining < data_size / 2, "Too much tensor memory not freed: {} bytes", remaining);
}

#[test]
fn test_distribution_memory_usage() {
    let backend = NativeBackend::<f64>::new();
    let mut rng = rand::thread_rng();
    
    ALLOCATOR.reset();
    let initial_usage = ALLOCATOR.current_usage();
    
    {
        let normal_dist = normal(&backend, 0.0, 1.0);
        
        // Sample many times - should not accumulate memory
        for _ in 0..10000 {
            let _sample = normal_dist.sample(&mut rng);
        }
        
        // Log prob many times - should not accumulate memory  
        let test_value = backend.scalar(0.5);
        for _ in 0..10000 {
            let _log_prob = normal_dist.log_prob(&test_value);
        }
    }
    
    let final_usage = ALLOCATOR.current_usage();
    let growth = final_usage.saturating_sub(initial_usage);
    
    // Should not accumulate significant memory from sampling/log_prob
    assert!(growth < 4096, "Memory growth from distribution operations: {} bytes", growth);
}

#[test]
fn test_large_tensor_operations() {
    let backend = NativeBackend::<f64>::new();
    
    ALLOCATOR.reset();
    let initial_usage = ALLOCATOR.current_usage();
    
    {
        // Create large tensors
        let size = 100_000;
        let data: Vec<f64> = (0..size).map(|i| i as f64).collect();
        let tensor1 = backend.create_from_slice(&data, &[size]);
        let tensor2 = backend.create_from_slice(&data, &[size]);
        
        // Perform operations that create intermediate results
        let _sum = backend.add(&tensor1, &tensor2);
        let _product = backend.mul(&tensor1, &tensor2);
        let _exp_tensor = backend.exp(&tensor1);
        
        let peak = ALLOCATOR.peak_usage();
        let data_size = size * std::mem::size_of::<f64>();
        
        // Peak usage should be reasonable (multiple tensors + intermediate results)
        // Allow for ~10 tensor copies in memory at peak
        assert!(peak < data_size * 15, 
               "Peak memory usage too high: {} bytes for {} data bytes", 
               peak, data_size);
    }
    
    let final_usage = ALLOCATOR.current_usage();
    let leaked = final_usage.saturating_sub(initial_usage);
    
    // Should not leak significant memory
    assert!(leaked < 8192, "Memory leak from large tensor operations: {} bytes", leaked);
}

#[test]
fn test_repeated_tensor_creation() {
    let backend = NativeBackend::<f64>::new();
    
    ALLOCATOR.reset();
    let initial_usage = ALLOCATOR.current_usage();
    
    {
        // Create and drop many tensors
        for i in 0..1000 {
            let data = vec![i as f64; 100];
            let _tensor = backend.create_from_slice(&data, &[10, 10]);
            // tensor is immediately dropped
        }
    }
    
    let final_usage = ALLOCATOR.current_usage();
    let growth = final_usage.saturating_sub(initial_usage);
    
    // Should not accumulate memory from repeated creation/destruction
    assert!(growth < 4096, "Memory growth from repeated tensor creation: {} bytes", growth);
}

#[test]
fn test_chain_operations_memory() {
    let backend = NativeBackend::<f64>::new();
    
    ALLOCATOR.reset();
    let initial_usage = ALLOCATOR.current_usage();
    
    {
        let initial_tensor = backend.create_from_slice(&[1.0, 2.0, 3.0, 4.0], &[4]);
        
        // Chain many operations
        let mut current = initial_tensor;
        for _ in 0..100 {
            let temp1 = backend.add(&current, &backend.scalar(1.0));
            let temp2 = backend.mul(&temp1, &backend.scalar(0.99));
            current = backend.sqrt(&temp2);
            // temp1 and temp2 should be dropped each iteration
        }
        
        let _final_result = current;
    }
    
    let final_usage = ALLOCATOR.current_usage();
    let growth = final_usage.saturating_sub(initial_usage);
    
    // Should not accumulate memory from chained operations
    assert!(growth < 2048, "Memory growth from chained operations: {} bytes", growth);
}

#[test]
fn test_broadcasting_memory_efficiency() {
    let backend = NativeBackend::<f64>::new();
    
    ALLOCATOR.reset();
    let initial_usage = ALLOCATOR.current_usage();
    
    {
        let scalar = backend.scalar(5.0);
        let large_vector = backend.create_from_slice(
            &(0..10000).map(|i| i as f64).collect::<Vec<_>>(),
            &[10000]
        );
        
        // Broadcasting operations should be memory efficient
        let _result1 = backend.add(&scalar, &large_vector);
        let _result2 = backend.mul(&scalar, &large_vector);
        let _result3 = backend.sub(&large_vector, &scalar);
        
        let peak = ALLOCATOR.peak_usage();
        let vector_size = 10000 * std::mem::size_of::<f64>();
        
        // Peak should not be excessive (original vector + a few results)
        assert!(peak < vector_size * 6, 
               "Peak memory usage too high for broadcasting: {} bytes", peak);
    }
    
    let final_usage = ALLOCATOR.current_usage();
    let leaked = final_usage.saturating_sub(initial_usage);
    
    assert!(leaked < 2048, "Memory leak from broadcasting operations: {} bytes", leaked);
}

#[test]
fn test_reduction_operations_memory() {
    let backend = NativeBackend::<f64>::new();
    
    ALLOCATOR.reset();
    let initial_usage = ALLOCATOR.current_usage();
    
    {
        let large_tensor = backend.create_from_slice(
            &(0..100000).map(|i| i as f64).collect::<Vec<_>>(),
            &[100000]
        );
        
        // Reduction operations should produce small results
        let _sum = backend.sum(&large_tensor, None);
        let _mean = backend.mean(&large_tensor, None);
        let _max = backend.max(&large_tensor, None);
        let _min = backend.min(&large_tensor, None);
        
        // All results are scalars, so memory usage should be minimal
    }
    
    let final_usage = ALLOCATOR.current_usage();
    let growth = final_usage.saturating_sub(initial_usage);
    
    // Reduction operations should not use much additional memory
    assert!(growth < 1024, "Memory growth from reduction operations: {} bytes", growth);
}

#[test]
fn test_shape_operations_memory() {
    let backend = NativeBackend::<f64>::new();
    
    ALLOCATOR.reset();
    let initial_usage = ALLOCATOR.current_usage();
    
    {
        let data: Vec<f64> = (0..10000).map(|i| i as f64).collect();
        let original = backend.create_from_slice(&data, &[100, 100]);
        
        // Shape operations should be efficient
        let _reshaped = backend.reshape(&original, &[10000]);
        let _transposed = backend.transpose(&original);
        let _unsqueezed = backend.unsqueeze(&original, 0);
        let _squeezed = backend.squeeze(&_unsqueezed, Some(0));
        
        let peak = ALLOCATOR.peak_usage();
        let data_size = data.len() * std::mem::size_of::<f64>();
        
        // Shape operations might need to copy data, but should be reasonable
        assert!(peak < data_size * 4, 
               "Peak memory usage too high for shape operations: {} bytes", peak);
    }
    
    let final_usage = ALLOCATOR.current_usage();
    let leaked = final_usage.saturating_sub(initial_usage);
    
    assert!(leaked < 2048, "Memory leak from shape operations: {} bytes", leaked);
}

#[test]
fn test_distribution_batch_operations_memory() {
    let backend = NativeBackend::<f64>::new();
    let mut rng = rand::thread_rng();
    
    ALLOCATOR.reset();
    let initial_usage = ALLOCATOR.current_usage();
    
    {
        let normal_dist = normal(&backend, 0.0, 1.0);
        
        // Batch operations should be more memory efficient than individual operations
        let _batch_samples = normal_dist.sample_n(&mut rng, 10000);
        
        let test_values = backend.create_from_slice(
            &(0..10000).map(|i| i as f64 * 0.001).collect::<Vec<_>>(),
            &[10000]
        );
        let _batch_log_probs = normal_dist.log_prob(&test_values);
    }
    
    let final_usage = ALLOCATOR.current_usage();
    let growth = final_usage.saturating_sub(initial_usage);
    
    // Should not use excessive memory for batch operations
    let expected_size = 10000 * std::mem::size_of::<f64>();
    assert!(growth < expected_size * 4, 
           "Memory growth from batch operations too high: {} bytes", growth);
}

#[test]
fn test_long_running_operations() {
    let backend = NativeBackend::<f64>::new();
    let mut rng = rand::thread_rng();
    
    ALLOCATOR.reset();
    let baseline_usage = ALLOCATOR.current_usage();
    
    // Simulate long-running computation
    for iteration in 0..100 {
        {
            let dist = normal(&backend, 0.0, 1.0);
            
            // Do some work in each iteration
            for _ in 0..100 {
                let _sample = dist.sample(&mut rng);
                let value = backend.scalar(_sample.as_scalar());
                let _log_prob = dist.log_prob(&value);
            }
            
            // Create and manipulate some tensors
            let data: Vec<f64> = (0..100).map(|i| (iteration * 100 + i) as f64).collect();
            let tensor = backend.create_from_slice(&data, &[100]);
            let _sum = backend.sum(&tensor, None);
            let _mean = backend.mean(&tensor, None);
        } // Everything should be dropped here
        
        // Check memory usage periodically
        if iteration % 10 == 0 {
            let current_usage = ALLOCATOR.current_usage();
            let growth = current_usage.saturating_sub(baseline_usage);
            
            // Memory usage should not grow continuously
            assert!(growth < 16384, 
                   "Continuous memory growth detected at iteration {}: {} bytes", 
                   iteration, growth);
        }
    }
    
    let final_usage = ALLOCATOR.current_usage();
    let total_growth = final_usage.saturating_sub(baseline_usage);
    
    // Total growth should be bounded
    assert!(total_growth < 8192, 
           "Excessive memory growth in long-running operations: {} bytes", total_growth);
}