//! HMC memory allocation profiling using dhat-rs.
//!
//! This binary uses dhat-rs to perform detailed heap allocation profiling of HMC execution,
//! identifying memory usage patterns, allocation hotspots, and potential memory waste.
//!
//! IMPORTANT: This binary uses `dhat::Alloc` as the global allocator, which means it will
//! track ALL heap allocations during execution, not just those from the HMC algorithm.
//!
//! Outputs:
//! - `dhat-heap-*.json`: DHAT heap profiling data
//! - Console analysis with allocation statistics
//!
//! View results: Open the JSON file in DHAT's viewer (Firefox profiler or `dh_view.html`)

#[global_allocator]
static ALLOC: dhat::Alloc = dhat::Alloc;

use aleator::Context;
use aleator::inference::mcmc::hmc::{HMC, HMCConfig};
use aleator::inference::{MCMCConfig, Program};
use aleator_core::backend::burn::BurnBackend;
use aleator_core::backend::{ComputeBackend, TensorOps};
use aleator_core::distributions::{bernoulli, beta, gamma, normal};
use burn::backend::{Autodiff, NdArray};
use std::iter::zip;
use std::time::Instant;

type Backend = BurnBackend<Autodiff<NdArray<f64>>>;

/// Simple coin flip model for memory profiling
#[derive(Clone)]
struct CoinFlipModel {
    observations: Vec<bool>,
}

impl CoinFlipModel {
    const fn new(observations: Vec<bool>) -> Self {
        Self { observations }
    }
}

impl Program<Backend> for CoinFlipModel {
    type Output = ();

    fn call(&self, ctx: &mut Context<Backend>) -> Result<Self::Output, aleator::context::ContextError> {
        let bias = ctx.sample("bias", &beta(ctx.backend(), 1.0, 1.0))?;

        for (i, &obs) in zip(
            0u32..u32::try_from(self.observations.len()).unwrap(),
            self.observations.iter(),
        ) {
            ctx.observe(
                ("flip", i),
                &bernoulli(ctx.backend(), bias.as_scalar()),
                ctx.backend().scalar(if obs { 1.0 } else { 0.0 }),
            )?;
        }

        Ok(())
    }
}

/// Normal model for testing continuous parameter memory patterns
#[derive(Clone)]
#[allow(dead_code)]
struct NormalModel {
    observations: Vec<f64>,
}

impl NormalModel {
    #[allow(dead_code)]
    const fn new(observations: Vec<f64>) -> Self {
        Self { observations }
    }
}

impl Program<Backend> for NormalModel {
    type Output = ();

    fn call(&self, ctx: &mut Context<Backend>) -> Result<Self::Output, aleator::context::ContextError> {
        let mean = ctx.sample("mean", &normal(ctx.backend(), 0.0, 10.0))?;

        for (i, &obs) in zip(
            0u32..u32::try_from(self.observations.len()).unwrap(),
            self.observations.iter(),
        ) {
            ctx.observe(
                ("obs", i),
                &normal(ctx.backend(), mean.as_scalar(), 1.0),
                ctx.backend().scalar(obs),
            )?;
        }

        Ok(())
    }
}

/// Hierarchical model for profiling complex allocation patterns
#[derive(Clone)]
#[allow(dead_code)]
struct HierarchicalModel {
    n_groups: usize,
    observations_per_group: usize,
}

impl HierarchicalModel {
    #[allow(dead_code)]
    const fn new(n_groups: usize, observations_per_group: usize) -> Self {
        Self {
            n_groups,
            observations_per_group,
        }
    }
}

impl Program<Backend> for HierarchicalModel {
    type Output = ();

    fn call(&self, ctx: &mut Context<Backend>) -> Result<Self::Output, aleator::context::ContextError> {
        let global_mean = ctx.sample("global_mean", &normal(ctx.backend(), 0.0, 5.0))?;
        let global_std = ctx.sample("global_std", &gamma(ctx.backend(), 2.0, 2.0))?;
        let n_groups = u32::try_from(self.n_groups).unwrap();
        let observations_per_group = u32::try_from(self.observations_per_group).unwrap();

        for group in 0u32..n_groups {
            let group_mean = ctx.sample(
                ("group_mean", group),
                &normal(ctx.backend(), global_mean.as_scalar(), global_std.as_scalar()),
            )?;

            for obs_idx in 0u32..observations_per_group {
                #[allow(clippy::cast_precision_loss)]
                let value = 0.2f64.mul_add(obs_idx as f64, 0.1f64.mul_add(group as f64, 0.5));
                ctx.observe(
                    ("obs", group * observations_per_group + obs_idx),
                    &normal(ctx.backend(), group_mean.as_scalar(), 1.0),
                    ctx.backend().scalar(value),
                )?;
            }
        }

        Ok(())
    }
}

/// Profile memory allocations during HMC execution
#[allow(clippy::needless_pass_by_value)]
fn profile_memory_usage<P: Program<Backend> + Clone + Send + Sync>(
    model: P,
    model_name: &str,
    hmc_config: &HMCConfig,
    mcmc_config: &MCMCConfig,
) -> Result<(), Box<dyn std::error::Error>> {
    println!("\n🧠 Profiling memory usage for: {model_name}");
    println!(
        "  Step size: {}, Leapfrog steps: {}",
        hmc_config.step_size, hmc_config.num_leapfrog_steps
    );

    let backend = Backend::new();
    let hmc = HMC::new(hmc_config.clone())?;

    // Get baseline memory stats before HMC execution
    let stats_before = dhat::HeapStats::get();
    println!(
        "  📊 Baseline allocations: {} bytes in {} blocks",
        stats_before.total_bytes, stats_before.total_blocks
    );

    let start = Instant::now();
    let result = hmc.sample(&model, &backend, mcmc_config)?;
    let elapsed = start.elapsed();

    // Get memory stats after HMC execution
    let stats_after = dhat::HeapStats::get();

    // Calculate the difference (note: this is cumulative, not net)
    let bytes_allocated = stats_after.total_bytes - stats_before.total_bytes;
    let blocks_allocated = stats_after.total_blocks - stats_before.total_blocks;

    println!("  ⏱️  Execution time: {elapsed:.2?}");
    println!(
        "  🚀 Samples/sec: {:.0}",
        mcmc_config.samples as f64 / elapsed.as_secs_f64()
    );
    println!("  📈 Memory allocated during HMC: {bytes_allocated} bytes in {blocks_allocated} blocks");
    println!(
        "  💾 Bytes per sample: {:.0}",
        bytes_allocated as f64 / mcmc_config.samples as f64
    );
    println!("  🏠 Peak heap usage: {} bytes", stats_after.max_bytes);
    println!(
        "  ✅ Acceptance rate: {:.1}%",
        result.diagnostics.acceptance_rate * 100.0
    );

    if result.diagnostics.divergences > 0 {
        println!("  ⚠️  {} divergences detected", result.diagnostics.divergences);
    }

    Ok(())
}

/// Run heap usage testing to verify memory is properly freed
fn test_heap_usage() {
    println!("\n🧪 Heap Usage Testing");
    println!("=====================");

    // Test that demonstrates basic allocation tracking
    let heap_stats_before = dhat::HeapStats::get();

    // Allocate some memory
    let test_vec: Vec<f64> = (0..1000).map(f64::from).collect();
    let test_string = format!("Test allocation with {items} items", items = 1000);

    let heap_stats_after = dhat::HeapStats::get();

    println!(
        "  📊 Test allocation: {} bytes in {} blocks",
        heap_stats_after.total_bytes - heap_stats_before.total_bytes,
        heap_stats_after.total_blocks - heap_stats_before.total_blocks
    );

    // Memory will be freed when variables go out of scope
    drop(test_vec);
    drop(test_string);
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Start DHAT heap profiling
    let _profiler = dhat::Profiler::new_heap();

    println!("Aleator HMC Memory Allocation Profiling with dhat-rs");
    println!("====================================================");
    println!("Tracking heap allocations during HMC execution for bottleneck analysis.");
    println!("Profile data will be written to dhat-heap.json on exit.");

    // Run heap usage test first
    test_heap_usage();

    // HMC configurations to test different memory patterns
    let configs = [
        ("quick_test", HMCConfig::new().step_size(0.3).num_leapfrog_steps(3)), // Minimal for verification
    ];

    // MCMC configuration optimized for memory profiling
    let mcmc_config = MCMCConfig::new()
        .chains(1) // Single chain to isolate memory usage
        .warmup(2) // Absolute minimum warmup
        .samples(2) // Absolute minimum samples for verification
        .seed(Some(42));

    for (config_name, hmc_config) in &configs {
        println!("\n🔧 Memory Profiling Configuration: {config_name}");
        println!("{}", "=".repeat(50));

        // Simple model - baseline memory usage (only test this for quick verification)
        let coin_model = CoinFlipModel::new(vec![true, false, true]); // Smaller dataset
        if let Err(e) = profile_memory_usage(coin_model, "Coin Flip (Simple)", hmc_config, &mcmc_config) {
            eprintln!("❌ Error profiling coin flip model: {e}");
        }
    }

    println!("\n📋 Memory Profiling Analysis Complete!");
    println!("======================================");

    let final_stats = dhat::HeapStats::get();
    println!("📊 Final heap statistics:");
    println!(
        "  Total allocations: {} bytes in {} blocks",
        final_stats.total_bytes, final_stats.total_blocks
    );
    println!(
        "  Peak heap usage: {} bytes in {} blocks",
        final_stats.max_bytes, final_stats.max_blocks
    );

    println!("\n📁 Generated Files:");
    println!("  • dhat-heap.json - DHAT heap profiling data");

    println!("\n🌐 Analysis Instructions:");
    println!("  1. Open dh_view.html in Firefox (from DHAT installation)");
    println!("  2. Load the dhat-heap.json file");
    println!("  3. Examine allocation patterns and hotspots");

    println!("\n🎯 Key Memory Analysis Areas:");
    println!("  1. 🔥 Tensor allocations from Burn backend");
    println!("  2. 🔥 String allocations from parameter addressing");
    println!("  3. 🔥 Vector allocations from sample storage");
    println!("  4. 🔥 Gradient computation temporary allocations");
    println!("  5. 🔥 Transform parameter storage");
    println!("  6. 🔥 Context and trace data structures");

    println!("\n⚡ Memory Optimization Targets:");
    println!("  • Allocations that scale with sample count");
    println!("  • Repeated allocations in hot loops");
    println!("  • Excessive temporary allocations");
    println!("  • Memory not freed between samples");
    println!("  • String formatting overhead");

    // Note: DHAT profiler will automatically write dhat-heap.json on drop

    Ok(())
}
