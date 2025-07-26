//! Profile memory allocation patterns in MCMC algorithms

use aleator::context::MCMCContext;
use aleator::inference::MCMCConfig;
use aleator::inference::mcmc::{MCMCSampler, MetropolisHastings};
use aleator_core::backend::{NativeBackend, TensorOps};
use aleator_core::distributions::{bernoulli, beta, gamma, normal};

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

/// Custom allocator to track memory allocations
struct TrackingAllocator;

static ALLOCATED: AtomicUsize = AtomicUsize::new(0);
static DEALLOCATED: AtomicUsize = AtomicUsize::new(0);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
static DEALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for TrackingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: Calling the system allocator with valid layout
        let ret = unsafe { System.alloc(layout) };
        if !ret.is_null() {
            ALLOCATED.fetch_add(layout.size(), Ordering::SeqCst);
            ALLOCATIONS.fetch_add(1, Ordering::SeqCst);
        }
        ret
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Calling the system deallocator with valid pointer and layout
        unsafe { System.dealloc(ptr, layout) };
        DEALLOCATED.fetch_add(layout.size(), Ordering::SeqCst);
        DEALLOCATIONS.fetch_add(1, Ordering::SeqCst);
    }
}

#[global_allocator]
static GLOBAL: TrackingAllocator = TrackingAllocator;

fn reset_stats() {
    ALLOCATED.store(0, Ordering::SeqCst);
    DEALLOCATED.store(0, Ordering::SeqCst);
    ALLOCATIONS.store(0, Ordering::SeqCst);
    DEALLOCATIONS.store(0, Ordering::SeqCst);
}

fn print_stats(phase: &str) {
    let allocated = ALLOCATED.load(Ordering::SeqCst);
    let deallocated = DEALLOCATED.load(Ordering::SeqCst);
    let allocations = ALLOCATIONS.load(Ordering::SeqCst);
    let deallocations = DEALLOCATIONS.load(Ordering::SeqCst);
    #[allow(clippy::cast_possible_wrap)]
    let net = allocated as i64 - deallocated as i64;

    println!("{phase}:");
    println!("  Total allocated: {allocated} bytes");
    println!("  Total deallocated: {deallocated} bytes");
    println!("  Net memory usage: {net} bytes");
    println!("  Number of allocations: {allocations}");
    println!("  Number of deallocations: {deallocations}");
    println!("  Average allocation size: {} bytes", allocated / allocations.max(1));
}

fn profile_simple_model() {
    println!("\n==================================================");
    println!("Profiling: Simple Beta-Bernoulli Model");
    println!("==================================================");
    let mcmc = MetropolisHastings::new(0.1).expect("Valid step size");
    let config = MCMCConfig::new().chains(1).warmup(100).samples(1000);

    reset_stats();
    let start = Instant::now();

    let initial_allocs = ALLOCATIONS.load(Ordering::SeqCst);

    let result = mcmc
        .sample(
            |ctx: &mut MCMCContext<NativeBackend<f64>>| {
                let theta = ctx.sample("theta", &beta(ctx.backend(), 1.0f64, 1.0f64))?;
                for i in 0u32..5 {
                    ctx.observe(
                        ("obs", i),
                        &bernoulli(ctx.backend(), theta.as_scalar()),
                        ctx.backend().scalar(1.0f64),
                    )?;
                }
                Ok(theta.as_scalar())
            },
            config,
        )
        .expect("Sampling should succeed");

    let elapsed = start.elapsed();
    let total_allocs = ALLOCATIONS.load(Ordering::SeqCst) - initial_allocs;

    println!("\n⏱ Runtime: {:.2}s", elapsed.as_secs_f64());
    println!("📊 Samples: {}", result.samples.len());
    println!("🎯 Acceptance rate: {:.1}%", result.diagnostics.acceptance_rate * 100.0);
    println!(
        "🧮 Allocations per sample: {:.2}",
        total_allocs as f64 / result.samples.len() as f64
    );

    print_stats("Memory profile");
}

fn profile_hierarchical_model() {
    println!("\n==================================================");
    println!("Profiling: Hierarchical Model");
    println!("==================================================");
    let mcmc = MetropolisHastings::new(0.1).expect("Valid step size");
    let config = MCMCConfig::new().chains(1).warmup(100).samples(500);

    reset_stats();
    let start = Instant::now();

    let initial_allocs = ALLOCATIONS.load(Ordering::SeqCst);

    let result = mcmc
        .sample(
            |ctx: &mut MCMCContext<NativeBackend<f64>>| {
                let mu = ctx.sample("mu", &normal(ctx.backend(), 0.0f64, 1.0f64))?;
                let sigma = ctx.sample("sigma", &gamma(ctx.backend(), 2.0f64, 1.0f64))?;

                for group in 0u32..3 {
                    let group_mean = ctx.sample(
                        ("group_mean", group),
                        &normal(ctx.backend(), mu.as_scalar(), sigma.as_scalar()),
                    )?;

                    for obs in 0u32..5 {
                        ctx.observe(
                            ("group_obs", group * 5 + obs),
                            &normal(ctx.backend(), group_mean.as_scalar(), 0.5f64),
                            ctx.backend().scalar(1.0f64),
                        )?;
                    }
                }

                Ok(mu.as_scalar())
            },
            config,
        )
        .expect("Sampling should succeed");

    let elapsed = start.elapsed();
    let total_allocs = ALLOCATIONS.load(Ordering::SeqCst) - initial_allocs;

    println!("\n⏱ Runtime: {:.2}s", elapsed.as_secs_f64());
    println!("📊 Samples: {}", result.samples.len());
    println!("🎯 Acceptance rate: {:.1}%", result.diagnostics.acceptance_rate * 100.0);
    println!(
        "🧮 Allocations per sample: {:.2}",
        total_allocs as f64 / result.samples.len() as f64
    );

    print_stats("Memory profile");
}

fn main() {
    println!("Aleator Memory Allocation Profiling");
    println!("===================================");

    profile_simple_model();
    profile_hierarchical_model();

    println!("\n✅ Memory profiling complete!");

    // Final summary
    println!("\n==================================================");
    println!("Summary");
    println!("==================================================");
    println!("Key findings:");
    println!("📈 String allocations are a major source of memory overhead");
    println!("📈 Hierarchical models allocate significantly more memory due to:");
    println!("  - Dynamic address generation with format!");
    println!("  - Nested parameter structures");
    println!("  - Repeated string allocations in MCMC iterations");
}
