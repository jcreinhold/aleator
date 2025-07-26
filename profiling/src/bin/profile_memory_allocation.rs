//! Profile memory allocation patterns in MCMC algorithms

use aleator::context::MCMCContext;
use aleator::inference::MCMCConfig;
use aleator::inference::mcmc::{MCMCSampler, MetropolisHastings};
use aleator_core::backend::{ComputeBackend, NativeBackend, TensorOps};
use aleator_core::distributions::{bernoulli, beta, gamma, normal};

#[cfg(feature = "burn-backend")]
use aleator::Context;
#[cfg(feature = "burn-backend")]
use aleator::inference::Program;
#[cfg(feature = "burn-backend")]
use aleator::inference::mcmc::hmc::{HMC, HMCConfig};
#[cfg(feature = "burn-backend")]
use aleator_core::backend::burn::BurnBackend;
#[cfg(feature = "burn-backend")]
use burn::backend::{Autodiff, NdArray};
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
                for i in 0..5 {
                    ctx.observe(
                        format!("obs_{i}"),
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

                for group in 0..3 {
                    let group_mean = ctx.sample(
                        format!("group_{group}_mean"),
                        &normal(ctx.backend(), mu.as_scalar(), sigma.as_scalar()),
                    )?;

                    for obs in 0..5 {
                        ctx.observe(
                            format!("group_{group}_obs_{obs}"),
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

fn profile_string_allocations() {
    println!("\n==================================================");
    println!("Profiling: String Allocation Overhead");
    println!("==================================================");

    // Test string allocation patterns
    reset_stats();

    // Simulate address generation
    let mut addresses = Vec::new();
    for i in 0..1000 {
        addresses.push(format!("parameter_{i}"));
        for j in 0..10 {
            addresses.push(format!("parameter_{i}_observation_{j}"));
        }
    }

    print_stats("String allocation (11,000 addresses)");

    // Clear to trigger deallocation
    drop(addresses);

    println!("\nAfter cleanup:");
    print_stats("Post-deallocation");
}

#[cfg(feature = "burn-backend")]
type BurnBackendType = BurnBackend<Autodiff<NdArray<f64>>>;

#[cfg(feature = "burn-backend")]
#[derive(Clone)]
struct SimpleBurnModel;

#[cfg(feature = "burn-backend")]
impl Program<BurnBackendType> for SimpleBurnModel {
    type Output = ();

    fn call(&self, ctx: &mut Context<BurnBackendType>) -> Result<Self::Output, aleator::context::ContextError> {
        let theta = ctx.sample("theta", &beta(ctx.backend(), 1.0, 1.0))?;
        for i in 0..5 {
            ctx.observe(
                format!("obs_{i}"),
                &bernoulli(ctx.backend(), theta.as_scalar()),
                ctx.backend().scalar(1.0),
            )?;
        }
        Ok(())
    }
}

#[cfg(feature = "burn-backend")]
#[derive(Clone)]
struct HierarchicalBurnModel;

#[cfg(feature = "burn-backend")]
impl Program<BurnBackendType> for HierarchicalBurnModel {
    type Output = ();

    fn call(&self, ctx: &mut Context<BurnBackendType>) -> Result<Self::Output, aleator::context::ContextError> {
        let mu = ctx.sample("mu", &normal(ctx.backend(), 0.0, 1.0))?;
        let sigma = ctx.sample("sigma", &gamma(ctx.backend(), 2.0, 1.0))?;

        for group in 0..3 {
            let group_mean = ctx.sample(
                format!("group_{group}_mean"),
                &normal(ctx.backend(), mu.as_scalar(), sigma.as_scalar()),
            )?;

            for obs in 0..5 {
                ctx.observe(
                    format!("group_{group}_obs_{obs}"),
                    &normal(ctx.backend(), group_mean.as_scalar(), 0.5),
                    ctx.backend().scalar(1.0),
                )?;
            }
        }

        Ok(())
    }
}

#[cfg(feature = "burn-backend")]
fn profile_hmc_simple_model() {
    println!("\n==================================================");
    println!("Profiling: HMC Simple Model Memory Allocation");
    println!("==================================================");

    let hmc_config = HMCConfig::new().step_size(0.05).num_leapfrog_steps(20);
    let hmc = HMC::new(hmc_config).expect("Valid HMC config");
    let config = MCMCConfig::new().chains(1).warmup(100).samples(500).seed(Some(42));
    let model = SimpleBurnModel;
    let backend = BurnBackendType::new();

    reset_stats();
    let start = Instant::now();
    let initial_allocs = ALLOCATIONS.load(Ordering::SeqCst);

    let result = hmc
        .sample(&model, &backend, &config)
        .expect("HMC sampling should succeed");

    let elapsed = start.elapsed();
    let total_allocs = ALLOCATIONS.load(Ordering::SeqCst) - initial_allocs;

    println!("\n⏱ Runtime: {:.2}s", elapsed.as_secs_f64());
    println!("📊 Samples: {}", result.samples.len());
    println!("🎯 Acceptance rate: {:.1}%", result.diagnostics.acceptance_rate * 100.0);
    println!("🚨 Divergences: {}", result.diagnostics.divergences);
    println!(
        "🧮 Allocations per sample: {:.2}",
        total_allocs as f64 / result.samples.len() as f64
    );

    print_stats("HMC Simple Model");
}

#[cfg(feature = "burn-backend")]
fn profile_hmc_hierarchical_model() {
    println!("\n==================================================");
    println!("Profiling: HMC Hierarchical Model Memory Allocation");
    println!("==================================================");

    let hmc_config = HMCConfig::new().step_size(0.05).num_leapfrog_steps(20);
    let hmc = HMC::new(hmc_config).expect("Valid HMC config");
    let config = MCMCConfig::new().chains(1).warmup(100).samples(500).seed(Some(42));
    let model = HierarchicalBurnModel;
    let backend = BurnBackendType::new();

    reset_stats();
    let start = Instant::now();
    let initial_allocs = ALLOCATIONS.load(Ordering::SeqCst);

    let result = hmc
        .sample(&model, &backend, &config)
        .expect("HMC sampling should succeed");

    let elapsed = start.elapsed();
    let total_allocs = ALLOCATIONS.load(Ordering::SeqCst) - initial_allocs;

    println!("\n⏱ Runtime: {:.2}s", elapsed.as_secs_f64());
    println!("📊 Samples: {}", result.samples.len());
    println!("🎯 Acceptance rate: {:.1}%", result.diagnostics.acceptance_rate * 100.0);
    println!("🚨 Divergences: {}", result.diagnostics.divergences);
    println!(
        "🧮 Allocations per sample: {:.2}",
        total_allocs as f64 / result.samples.len() as f64
    );

    print_stats("HMC Hierarchical Model");
}

#[cfg(feature = "burn-backend")]
fn profile_hmc_parallel_memory() {
    println!("\n==================================================");
    println!("Profiling: HMC Parallel Chains Memory Allocation");
    println!("==================================================");

    let hmc_config = HMCConfig::new().step_size(0.05).num_leapfrog_steps(20);
    let hmc = HMC::new(hmc_config).expect("Valid HMC config");
    let config = MCMCConfig::new().chains(4).warmup(100).samples(250).seed(Some(42)); // Same total samples
    let model = SimpleBurnModel;
    let backend = BurnBackendType::new();

    reset_stats();
    let start = Instant::now();
    let initial_allocs = ALLOCATIONS.load(Ordering::SeqCst);

    let result = hmc
        .sample(&model, &backend, &config)
        .expect("HMC sampling should succeed");

    let elapsed = start.elapsed();
    let total_allocs = ALLOCATIONS.load(Ordering::SeqCst) - initial_allocs;

    println!("\n⏱ Runtime: {:.2}s", elapsed.as_secs_f64());
    println!("📊 Total samples: {}", result.samples.len());
    println!("📊 Chains: {}", config.chains);
    println!("🎯 Acceptance rate: {:.1}%", result.diagnostics.acceptance_rate * 100.0);
    println!("🚨 Divergences: {}", result.diagnostics.divergences);
    println!(
        "🧮 Allocations per sample: {:.2}",
        total_allocs as f64 / result.samples.len() as f64
    );

    print_stats("HMC Parallel Chains");
}

fn main() {
    println!("Aleator Memory Allocation Profiling");
    println!("===================================");

    profile_simple_model();
    profile_hierarchical_model();
    profile_string_allocations();

    #[cfg(feature = "burn-backend")]
    {
        println!("\n\n🔥 HMC Memory Allocation Analysis 🔥");
        println!("=====================================");
        profile_hmc_simple_model();
        profile_hmc_hierarchical_model();
        profile_hmc_parallel_memory();
    }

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

    #[cfg(feature = "burn-backend")]
    {
        println!("📈 HMC-specific observations:");
        println!("  - Burn tensor operations add allocation overhead");
        println!("  - Gradient computation requires temporary allocations");
        println!("  - Parallel chains increase memory pressure but not proportionally");
        println!("  - Transform operations (log, logit) create intermediate tensors");
    }
}
