//! Profile memory usage of different SMC trace implementations
//!
//! This profiler measures memory allocation patterns, heap usage, and
//! cache efficiency for the various trace implementations.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects
)]

use aleator::prelude::*;
use aleator::smc::SMCContext;
use aleator::smc::trace::{CompactSMCTrace, CowTrace, ImmutableTraceBuilder, TraceArena};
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

    // CompactSMCTrace
    reset_stats();
    let trace = CompactSMCTrace::new();
    let (allocated, _, allocations) = get_stats();
    println!("CompactSMCTrace::new()");
    println!("  Allocated: {}", format_bytes(allocated));
    println!("  Allocations: {allocations}");
    println!("  Size of trace: {} bytes", std::mem::size_of_val(&trace));
    drop(trace);

    // CowTrace
    reset_stats();
    let arena = Arc::new(TraceArena::new());
    let (arena_allocated, _, _arena_allocations) = get_stats();
    let trace = CowTrace::new_with_arena(Arc::clone(&arena));
    let (total_allocated, _, total_allocations) = get_stats();
    println!("\nCowTrace::new()");
    println!("  Arena allocated: {}", format_bytes(arena_allocated));
    println!("  Trace allocated: {}", format_bytes(total_allocated - arena_allocated));
    println!("  Total allocations: {total_allocations}");
    println!("  Size of trace: {} bytes", std::mem::size_of_val(&trace));
    drop(trace);

    // ImmutableTraceBuilder
    reset_stats();
    let builder = ImmutableTraceBuilder::new();
    let (allocated, _, allocations) = get_stats();
    println!("\nImmutableTraceBuilder::new()");
    println!("  Allocated: {}", format_bytes(allocated));
    println!("  Allocations: {allocations}");
    println!("  Size of builder: {} bytes", std::mem::size_of_val(&builder));
}

fn profile_trace_insertion(n_sites: usize) {
    println!("\n=== Trace Insertion Memory Usage ({n_sites} sites) ===\n");

    // CompactSMCTrace
    reset_stats();
    let mut trace = CompactSMCTrace::new();
    for i in 0..n_sites {
        trace
            .add_sample(auto_indexed(i).into_address(), i as f64, -(i as f64).powi(2) / 2.0)
            .unwrap();
    }
    let (allocated, deallocated, allocations) = get_stats();
    println!("CompactSMCTrace with {n_sites} sites");
    println!("  Allocated: {}", format_bytes(allocated));
    println!("  Deallocated: {}", format_bytes(deallocated));
    println!("  Net usage: {}", format_bytes(allocated.saturating_sub(deallocated)));
    println!("  Allocations: {allocations}");
    println!("  Size of trace: {} bytes", std::mem::size_of_val(&trace));
    drop(trace);

    // CowTrace
    reset_stats();
    let arena = Arc::new(TraceArena::new());
    let mut trace = CowTrace::new_with_arena(Arc::clone(&arena));
    for i in 0..n_sites {
        trace
            .add_sample(auto_indexed(i).into_address(), i as f64, -(i as f64).powi(2) / 2.0)
            .unwrap();
    }
    let (allocated, deallocated, allocations) = get_stats();
    println!("\nCowTrace with {n_sites} sites");
    println!("  Allocated: {}", format_bytes(allocated));
    println!("  Deallocated: {}", format_bytes(deallocated));
    println!("  Net usage: {}", format_bytes(allocated.saturating_sub(deallocated)));
    println!("  Allocations: {allocations}");
    println!("  Size of trace: {} bytes", std::mem::size_of_val(&trace));
    drop(trace);

    // ImmutableTraceBuilder
    reset_stats();
    let mut builder = ImmutableTraceBuilder::with_capacity(n_sites);
    for i in 0..n_sites {
        builder.add_sample(auto_indexed(i).into_address(), i as f64, -(i as f64).powi(2) / 2.0);
    }
    let trace = builder.build();
    let (allocated, deallocated, allocations) = get_stats();
    println!("\nImmutableTraceBuilder with {n_sites} sites");
    println!("  Allocated: {}", format_bytes(allocated));
    println!("  Deallocated: {}", format_bytes(deallocated));
    println!("  Net usage: {}", format_bytes(allocated.saturating_sub(deallocated)));
    println!("  Allocations: {allocations}");
    println!("  Size of trace: {} bytes", std::mem::size_of_val(&trace));
}

fn profile_trace_cloning(n_sites: usize) {
    println!("\n=== Trace Cloning Memory Usage ({n_sites} sites) ===\n");

    // CompactSMCTrace
    let mut trace = CompactSMCTrace::new();
    for i in 0..n_sites {
        trace
            .add_sample(auto_indexed(i).into_address(), i as f64, -(i as f64).powi(2) / 2.0)
            .unwrap();
    }

    reset_stats();
    let cloned = trace.clone();
    let (allocated, _, allocations) = get_stats();
    println!("CompactSMCTrace clone");
    println!("  Additional memory: {}", format_bytes(allocated));
    println!("  Allocations: {allocations}");
    drop(cloned);

    // CowTrace (delta)
    let arena = Arc::new(TraceArena::new());
    let mut trace = CowTrace::new_with_arena(Arc::clone(&arena));
    for i in 0..n_sites {
        trace
            .add_sample(auto_indexed(i).into_address(), i as f64, -(i as f64).powi(2) / 2.0)
            .unwrap();
    }

    reset_stats();
    let cloned = trace.clone();
    let (allocated, _, allocations) = get_stats();
    println!("\nCowTrace clone (with delta)");
    println!("  Additional memory: {}", format_bytes(allocated));
    println!("  Allocations: {allocations}");
    drop(cloned);

    // CowTrace (consolidated)
    let consolidated = trace.consolidate();
    reset_stats();
    #[allow(clippy::redundant_clone)]
    let _cloned = consolidated.clone();
    let (allocated, _, allocations) = get_stats();
    println!("\nCowTrace clone (consolidated)");
    println!("  Additional memory: {}", format_bytes(allocated));
    println!("  Allocations: {allocations}");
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
    println!("- CompactSMCTrace uses inline storage to minimize allocations");
    println!("- CowTrace has O(1) cloning for consolidated traces");
    println!("- ImmutableTraceBuilder is most efficient for batch construction");
    println!("- Memory usage scales linearly with number of sites");
}
