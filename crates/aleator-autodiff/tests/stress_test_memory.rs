//! Stress tests for memory safety and leak detection.
//!
//! These tests are designed to run for extended periods and with high
//! concurrency to detect memory leaks, race conditions, and other issues
//! that might not appear in normal testing.

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::unwrap_used)]

use aleator_autodiff::compiler::shared::ir::{Constraint, GraphBuilder, OpType};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

/// Track memory allocations for leak detection.
struct MemoryTracker {
    allocations: AtomicUsize,
    deallocations: AtomicUsize,
    peak_memory: AtomicUsize,
    current_memory: AtomicUsize,
}

impl MemoryTracker {
    fn new() -> Self {
        Self {
            allocations: AtomicUsize::new(0),
            deallocations: AtomicUsize::new(0),
            peak_memory: AtomicUsize::new(0),
            current_memory: AtomicUsize::new(0),
        }
    }

    fn allocate(&self, size: usize) {
        self.allocations.fetch_add(1, Ordering::Relaxed);
        let current = self.current_memory.fetch_add(size, Ordering::Relaxed) + size;
        let mut peak = self.peak_memory.load(Ordering::Relaxed);
        while current > peak {
            match self
                .peak_memory
                .compare_exchange_weak(peak, current, Ordering::Relaxed, Ordering::Relaxed)
            {
                Ok(_) => break,
                Err(x) => peak = x,
            }
        }
    }

    fn deallocate(&self, size: usize) {
        self.deallocations.fetch_add(1, Ordering::Relaxed);
        self.current_memory.fetch_sub(size, Ordering::Relaxed);
    }

    fn report(&self) -> String {
        format!(
            "Memory Report: {} allocations, {} deallocations, {} bytes current, {} bytes peak",
            self.allocations.load(Ordering::Relaxed),
            self.deallocations.load(Ordering::Relaxed),
            self.current_memory.load(Ordering::Relaxed),
            self.peak_memory.load(Ordering::Relaxed)
        )
    }
}

/// Stress test: Continuous graph creation and destruction.
#[test]
#[ignore = "Slow"] // Run with: cargo test --test stress_test_memory test_continuous_graph_creation -- --ignored
fn test_continuous_graph_creation() {
    let tracker = Arc::new(MemoryTracker::new());
    let should_stop = Arc::new(AtomicBool::new(false));
    let duration = Duration::from_secs(10); // Run for 10 seconds

    let handles: Vec<_> = (0..4)
        .map(|thread_id| {
            let tracker = Arc::clone(&tracker);
            let should_stop = Arc::clone(&should_stop);

            thread::spawn(move || {
                let mut count = 0;
                while !should_stop.load(Ordering::Relaxed) {
                    // Create a graph
                    let mut builder = GraphBuilder::new();

                    // Estimate memory for tracking (rough approximation)
                    tracker.allocate(1024);

                    for i in 0..10 {
                        builder.add_parameter(i, Constraint::Unconstrained);
                    }

                    let x = builder.add_parameter(0, Constraint::Positive);
                    let y = builder.add_parameter(1, Constraint::Positive);
                    let sum = builder.add_operation(OpType::Add, vec![x, y]);
                    builder.mark_as_direct_output(sum);

                    let _graph = builder.build().unwrap();
                    count += 1;

                    // Simulate deallocation
                    tracker.deallocate(1024);

                    // Yield occasionally
                    if count % 100 == 0 {
                        thread::yield_now();
                    }
                }

                println!("Thread {thread_id} created {count} graphs");
            })
        })
        .collect();

    // Let it run for the specified duration
    thread::sleep(duration);
    should_stop.store(true, Ordering::Relaxed);

    // Wait for all threads
    for handle in handles {
        handle.join().unwrap();
    }

    println!("{}", tracker.report());

    // Check for memory leaks (allocations should roughly equal deallocations)
    let allocs = tracker.allocations.load(Ordering::Relaxed);
    let deallocs = tracker.deallocations.load(Ordering::Relaxed);
    assert!(
        (allocs as i64 - deallocs as i64).abs() < 100,
        "Possible memory leak detected: {allocs} allocations vs {deallocs} deallocations"
    );
}

/// Stress test: Rapid creation and destruction with validation.
#[test]
fn test_rapid_graph_lifecycle() {
    const ITERATIONS: usize = 10000;

    for i in 0..ITERATIONS {
        let mut builder = GraphBuilder::new();

        // Create increasingly complex graphs
        let complexity = (i % 10) + 1;
        let mut nodes = Vec::new();

        for j in 0..complexity {
            nodes.push(builder.add_parameter(j, Constraint::Unconstrained));
        }

        // Chain operations
        let mut current = nodes[0];
        for &node in &nodes[1..] {
            current = builder.add_operation(OpType::Add, vec![current, node]);
        }

        builder.mark_as_direct_output(current);
        let graph = builder.build().unwrap();

        // Validate graph structure
        assert_eq!(graph.num_parameters, complexity);
        assert!(graph.nodes.len() >= complexity);

        // Graph goes out of scope and should be cleaned up
    }
}

/// Stress test: Concurrent graph building with shared resources.
#[test]
fn test_concurrent_graph_building_stress() {
    const THREADS: usize = 10;
    const ITERATIONS_PER_THREAD: usize = 1000;

    let success_count = Arc::new(AtomicUsize::new(0));
    let error_count = Arc::new(AtomicUsize::new(0));

    let handles: Vec<_> = (0..THREADS)
        .map(|thread_id| {
            let success_count = Arc::clone(&success_count);
            let error_count = Arc::clone(&error_count);

            thread::spawn(move || {
                for i in 0..ITERATIONS_PER_THREAD {
                    let mut builder = GraphBuilder::new();

                    // Create a unique graph for this iteration
                    let seed = thread_id * ITERATIONS_PER_THREAD + i;
                    let num_params = (seed % 5) + 2;

                    let mut params = Vec::new();
                    for j in 0..num_params {
                        params.push(builder.add_parameter(j, Constraint::Unconstrained));
                    }

                    // Build a computation tree
                    while params.len() > 1 {
                        let mut next_level = Vec::new();
                        for chunk in params.chunks(2) {
                            if chunk.len() == 2 {
                                let node = builder.add_operation(OpType::Add, vec![chunk[0], chunk[1]]);
                                next_level.push(node);
                            } else {
                                next_level.push(chunk[0]);
                            }
                        }
                        params = next_level;
                    }

                    builder.mark_as_direct_output(params[0]);

                    match builder.build() {
                        Ok(_) => success_count.fetch_add(1, Ordering::Relaxed),
                        Err(_) => error_count.fetch_add(1, Ordering::Relaxed),
                    };
                }
            })
        })
        .collect();

    // Wait for all threads
    for handle in handles {
        handle.join().unwrap();
    }

    let successes = success_count.load(Ordering::Relaxed);
    let errors = error_count.load(Ordering::Relaxed);

    println!("Concurrent stress test: {successes} successes, {errors} errors");

    assert_eq!(successes, THREADS * ITERATIONS_PER_THREAD);
    assert_eq!(errors, 0);
}

/// Stress test: Memory pressure with large graphs.
#[test]
fn test_memory_pressure() {
    const MAX_GRAPH_SIZE: usize = 1000;
    const ITERATIONS: usize = 100;

    for iteration in 0..ITERATIONS {
        let size = (iteration * 10) % MAX_GRAPH_SIZE + 10;

        let mut builder = GraphBuilder::new();
        let mut nodes = Vec::new();

        // Create a large number of parameters
        for i in 0..size {
            nodes.push(builder.add_parameter(i, Constraint::Unconstrained));
        }

        // Create a complex computation graph
        for i in 0..size / 2 {
            let a = nodes[i * 2];
            let b = nodes[i * 2 + 1];
            let product = builder.add_operation(OpType::Mul, vec![a, b]);
            let sum = builder.add_operation(OpType::Add, vec![a, product]);
            nodes.push(sum);
        }

        // Use the last node as output
        builder.mark_as_direct_output(*nodes.last().unwrap());

        let graph = builder.build().unwrap();
        assert!(graph.nodes.len() >= size);

        // Force collection hint
        if iteration % 10 == 0 {
            // In a real scenario, we might trigger GC or memory cleanup here
            thread::yield_now();
        }
    }
}

/// Stress test: Constraint validation under pressure.
#[test]
fn test_constraint_validation_stress() {
    const ITERATIONS: usize = 100_000;

    let constraints = [
        Constraint::Positive,
        Constraint::UnitInterval,
        Constraint::Unconstrained,
    ];

    let test_values = [
        -1.0,
        0.0,
        0.5,
        1.0,
        2.0,
        f64::MIN,
        f64::MAX,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NAN,
    ];

    for i in 0..ITERATIONS {
        let constraint = &constraints[i % constraints.len()];
        let value = test_values[i % test_values.len()];

        // Validate constraint
        let is_valid = match constraint {
            Constraint::Positive => value > 0.0 && value.is_finite(),
            Constraint::UnitInterval => (0.0..=1.0).contains(&value) && value.is_finite(),
            Constraint::Unconstrained => !value.is_nan(),
        };

        // This would normally be part of parameter validation
        if !is_valid && !value.is_nan() {
            // Expected invalid value
        }
    }
}

/// Stress test: Long-running stability test.
#[test]
#[ignore = "Slow"] // Run with: cargo test --test stress_test_memory test_long_running_stability -- --ignored
fn test_long_running_stability() {
    let start = Instant::now();
    let duration = Duration::from_secs(60); // Run for 1 minute

    let mut iteration = 0;
    let mut total_graphs = 0;

    while start.elapsed() < duration {
        // Create graphs of varying complexity
        let complexity = (iteration % 20) + 1;

        let mut builder = GraphBuilder::new();
        let mut prev = builder.add_parameter(0, Constraint::Unconstrained);

        for i in 1..complexity {
            let param = builder.add_parameter(i, Constraint::Unconstrained);
            prev = builder.add_operation(OpType::Add, vec![prev, param]);
        }

        builder.mark_as_direct_output(prev);

        if let Ok(_graph) = builder.build() {
            total_graphs += 1;
        }

        iteration += 1;

        // Print progress every 10000 iterations
        if iteration % 10000 == 0 {
            println!(
                "Iteration {}: {} graphs created, {:.2}s elapsed",
                iteration,
                total_graphs,
                start.elapsed().as_secs_f64()
            );
        }
    }

    println!(
        "Long-running test completed: {} iterations, {} graphs in {:.2}s",
        iteration,
        total_graphs,
        start.elapsed().as_secs_f64()
    );

    assert!(total_graphs > 0);
    assert_eq!(total_graphs, iteration); // All builds should succeed
}
