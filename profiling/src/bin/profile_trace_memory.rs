//! Profile memory usage of the SMC trace implementation
//!
//! This profiler measures memory allocation patterns, heap usage, and
//! cache efficiency for the particle filtering trace implementation.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects
)]

use aleator::prelude::*;
use aleator::smc::SMCContext;
use aleator::smc::engine::trace::{SMCTrace, TraceArena, initialize_trace_pool};
use aleator::{Context, IntoAddress, auto_indexed};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

/// Custom allocator to track memory usage
struct TrackingAllocator;

static ALLOCATED: AtomicUsize = AtomicUsize::new(0);
static DEALLOCATED: AtomicUsize = AtomicUsize::new(0);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for TrackingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let size = layout.size();
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            ALLOCATED.fetch_add(size, Ordering::SeqCst);
            ALLOCATIONS.fetch_add(1, Ordering::SeqCst);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let size = layout.size();
        unsafe { System.dealloc(ptr, layout) };
        DEALLOCATED.fetch_add(size, Ordering::SeqCst);
    }
}

#[global_allocator]
static GLOBAL: TrackingAllocator = TrackingAllocator;

fn reset_stats() {
    ALLOCATED.store(0, Ordering::SeqCst);
    DEALLOCATED.store(0, Ordering::SeqCst);
    ALLOCATIONS.store(0, Ordering::SeqCst);
}

fn get_stats() -> (usize, usize, usize) {
    let allocated = ALLOCATED.load(Ordering::SeqCst);
    let deallocated = DEALLOCATED.load(Ordering::SeqCst);
    let allocations = ALLOCATIONS.load(Ordering::SeqCst);
    (allocated, deallocated, allocations)
}

fn format_bytes(bytes: usize) -> String {
    if bytes < 1024 {
        format!("{bytes} B")
    } else if bytes < 1024 * 1024 {
        format!("{:.2} KB", bytes as f64 / 1024.0)
    } else {
        format!("{:.2} MB", bytes as f64 / (1024.0 * 1024.0))
    }
}

fn profile_trace_creation() {
    println!("\n=== Trace Creation Memory Usage ===\n");

    // SMCTrace with default allocation
    reset_stats();
    let trace = SMCTrace::new();
    let (allocated, _, allocations) = get_stats();
    println!("SMCTrace::new() (default)");
    println!("  Allocated: {}", format_bytes(allocated));
    println!("  Allocations: {allocations}");
    println!("  Size of trace: {} bytes", std::mem::size_of_val(&trace));
    drop(trace);

    // SMCTrace with arena
    reset_stats();
    let arena = Arc::new(TraceArena::new());
    let (arena_allocated, _, _arena_allocations) = get_stats();
    let trace = SMCTrace::with_arena(Arc::clone(&arena));
    let (total_allocated, _, total_allocations) = get_stats();
    println!("\nSMCTrace::with_arena()");
    println!("  Arena allocated: {}", format_bytes(arena_allocated));
    println!("  Trace allocated: {}", format_bytes(total_allocated - arena_allocated));
    println!("  Total allocations: {total_allocations}");
    println!("  Size of trace: {} bytes", std::mem::size_of_val(&trace));
    drop(trace);

    // SMCTrace with pool (if available)
    initialize_trace_pool(100);
    reset_stats();
    let trace = SMCTrace::new();
    let (allocated, _, allocations) = get_stats();
    println!("\nSMCTrace::new() (with pool)");
    println!("  Allocated: {}", format_bytes(allocated));
    println!("  Allocations: {allocations}");
    println!("  Size of trace: {} bytes", std::mem::size_of_val(&trace));
}

fn profile_trace_insertion(n_sites: usize) {
    println!("\n=== Trace Insertion Memory Usage ({n_sites} sites) ===\n");

    // SMCTrace in building mode
    reset_stats();
    let mut trace = SMCTrace::new();
    for i in 0..n_sites {
        trace
            .add_sample(auto_indexed(i).into_address(), i as f64, -(i as f64).powi(2) / 2.0)
            .unwrap();
    }
    let (allocated, deallocated, allocations) = get_stats();
    println!("SMCTrace (building mode) with {n_sites} sites");
    println!("  Allocated: {}", format_bytes(allocated));
    println!("  Deallocated: {}", format_bytes(deallocated));
    println!("  Net usage: {}", format_bytes(allocated.saturating_sub(deallocated)));
    println!("  Allocations: {allocations}");
    println!("  Size of trace: {} bytes", std::mem::size_of_val(&trace));
    drop(trace);

    // SMCTrace with arena
    reset_stats();
    let arena = Arc::new(TraceArena::new());
    let mut trace = SMCTrace::with_arena(Arc::clone(&arena));
    for i in 0..n_sites {
        trace
            .add_sample(auto_indexed(i).into_address(), i as f64, -(i as f64).powi(2) / 2.0)
            .unwrap();
    }
    let (allocated, deallocated, allocations) = get_stats();
    println!("\nSMCTrace (with arena) with {n_sites} sites");
    println!("  Allocated: {}", format_bytes(allocated));
    println!("  Deallocated: {}", format_bytes(deallocated));
    println!("  Net usage: {}", format_bytes(allocated.saturating_sub(deallocated)));
    println!("  Allocations: {allocations}");
    println!("  Size of trace: {} bytes", std::mem::size_of_val(&trace));
    drop(trace);

    // SMCTrace with pool mode
    initialize_trace_pool(10);
    reset_stats();
    let mut trace = SMCTrace::new();
    for i in 0..n_sites {
        trace
            .add_sample(auto_indexed(i).into_address(), i as f64, -(i as f64).powi(2) / 2.0)
            .unwrap();
    }
    let (allocated, deallocated, allocations) = get_stats();
    println!("\nSMCTrace (pool mode) with {n_sites} sites");
    println!("  Allocated: {}", format_bytes(allocated));
    println!("  Deallocated: {}", format_bytes(deallocated));
    println!("  Net usage: {}", format_bytes(allocated.saturating_sub(deallocated)));
    println!("  Allocations: {allocations}");
    println!("  Size of trace: {} bytes", std::mem::size_of_val(&trace));
}

fn profile_trace_cloning(n_sites: usize) {
    println!("\n=== Trace Cloning Memory Usage ({n_sites} sites) ===\n");

    // SMCTrace in building state
    let mut trace = SMCTrace::new();
    for i in 0..n_sites {
        trace
            .add_sample(auto_indexed(i).into_address(), i as f64, -(i as f64).powi(2) / 2.0)
            .unwrap();
    }

    reset_stats();
    let cloned = trace.clone();
    let (allocated, _, allocations) = get_stats();
    println!("SMCTrace clone (building state)");
    println!("  Additional memory: {}", format_bytes(allocated));
    println!("  Allocations: {allocations}");
    drop(cloned);

    // SMCTrace (consolidated for O(1) cloning)
    let consolidated = trace.consolidate();
    reset_stats();
    let _cloned1 = consolidated.clone();
    let (allocated1, _, allocations1) = get_stats();
    println!("\nSMCTrace clone (consolidated - first clone)");
    println!("  Additional memory: {}", format_bytes(allocated1));
    println!("  Allocations: {allocations1}");

    // Test multiple clones to show O(1) behavior
    reset_stats();
    let _cloned2 = consolidated.clone();
    let _cloned3 = consolidated.clone();
    let _cloned4 = consolidated.clone();
    let (allocated_multi, _, allocations_multi) = get_stats();
    println!("\nSMCTrace clone (consolidated - 3 additional clones)");
    println!("  Additional memory: {}", format_bytes(allocated_multi));
    println!("  Allocations: {allocations_multi}");
    println!("  Memory per clone: {}", format_bytes(allocated_multi / 3));

    // Test copy-on-write behavior
    let mut cow_trace = consolidated;
    reset_stats();
    cow_trace.add_sample("new_site".into_address(), 42.0, -1.0).unwrap();
    let (cow_allocated, _, cow_allocations) = get_stats();
    println!("\nSMCTrace CoW modification");
    println!("  Additional memory: {}", format_bytes(cow_allocated));
    println!("  Allocations: {cow_allocations}");
}

fn profile_smc_resampling_workload() {
    println!("\n=== SMC Resampling Workload Memory Usage ===\n");

    let n_particles = 100;
    let n_sites = 50;

    // Create initial particles
    let mut particles = Vec::with_capacity(n_particles);
    for p in 0..n_particles {
        let mut ctx = SMCContext::new();
        for i in 0..n_sites {
            ctx.sample(auto_indexed(i), &normal(p as f64, 1.0)).unwrap();
        }
        particles.push(ctx.clone_trace());
    }

    // Measure resampling memory overhead
    reset_stats();
    let start = Instant::now();

    // Simulate resampling
    let mut new_particles = Vec::with_capacity(n_particles);
    for i in 0..n_particles {
        let idx = (i * 7) % n_particles; // Deterministic but non-uniform
        new_particles.push(particles[idx].clone());
    }
    let _: Vec<_> = new_particles.iter().collect();

    let duration = start.elapsed();
    let (allocated, deallocated, allocations) = get_stats();

    println!("Resampling {n_particles} particles with {n_sites} sites each");
    println!("  Time: {duration:?}");
    println!("  Allocated: {}", format_bytes(allocated));
    println!("  Deallocated: {}", format_bytes(deallocated));
    println!("  Net usage: {}", format_bytes(allocated.saturating_sub(deallocated)));
    println!("  Allocations: {allocations}");
    println!("  Memory per particle: {}", format_bytes(allocated / n_particles));
}

fn main() {
    println!("SMC Trace Memory Profiling");
    println!("==========================");

    // Profile different aspects
    profile_trace_creation();

    for n_sites in [10, 100, 1000] {
        profile_trace_insertion(n_sites);
    }

    for n_sites in [10, 100, 1000] {
        profile_trace_cloning(n_sites);
    }

    profile_smc_resampling_workload();

    println!("\n=== Summary ===");
    println!("\nKey findings:");
    println!("- SMCTrace automatically adapts between pool, building, and consolidated modes");
    println!("- Pool mode provides minimal allocation overhead for small traces");
    println!("- Consolidated traces enable O(1) cloning via Arc reference counting");
    println!("- Copy-on-write allows efficient modification of consolidated traces");
    println!("- Memory usage scales linearly with number of sites");
    println!("- Arena storage allows efficient management of consolidated traces");
}
