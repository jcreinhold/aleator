//! Direct comparison of sequential, standard parallel, and isolated parallel HMC
//!
//! This test demonstrates the performance characteristics of each approach.

#![cfg(feature = "burn-backend")]

use aleator::Context;
use aleator::inference::mcmc::hmc::{DefaultBackendFactory, HMC, HMCConfig, ProgramFactory};
use aleator::inference::{MCMCConfig, Program};
use aleator_core::backend::burn::BurnBackend;
use aleator_core::backend::{ComputeBackend, TensorOps};
use aleator_core::distributions::{gamma, normal};
use burn::backend::{Autodiff, NdArray};
use std::time::Instant;

type TestBackend = BurnBackend<Autodiff<NdArray<f64>>>;

/// Hierarchical model with enough complexity to show performance differences
#[derive(Clone)]
struct HierarchicalModel {
    n_groups: usize,
    observations_per_group: usize,
}

impl Program<TestBackend> for HierarchicalModel {
    type Output = ();

    fn call(&self, ctx: &mut Context<TestBackend>) -> Result<Self::Output, aleator::context::ContextError> {
        // Global hyperparameters
        let global_mean = ctx.sample("global_mean", &normal(ctx.backend(), 0.0, 5.0))?;
        let global_std = ctx.sample("global_std", &gamma(ctx.backend(), 2.0, 2.0))?;

        // Group-level parameters
        for group in 0u32..u32::try_from(self.n_groups).unwrap() {
            let group_mean = ctx.sample(
                ("group_mean", group),
                &normal(ctx.backend(), global_mean.as_scalar(), global_std.as_scalar()),
            )?;

            let group_std = ctx.sample(("group_std", group), &gamma(ctx.backend(), 2.0, 1.0))?;

            // Observations within group
            for obs in 0u32..u32::try_from(self.observations_per_group).unwrap() {
                // Create synthetic observation
                let value = 0.1f64.mul_add(f64::from(group), 0.01 * f64::from(obs));
                ctx.observe(
                    ("obs", group * u32::try_from(self.observations_per_group).unwrap() + obs),
                    &normal(ctx.backend(), group_mean.as_scalar(), group_std.as_scalar()),
                    ctx.backend().scalar(value),
                )?;
            }
        }

        Ok(())
    }
}

/// Factory for creating HierarchicalModel instances
struct HierarchicalModelFactory {
    n_groups: usize,
    observations_per_group: usize,
}

impl ProgramFactory<Autodiff<NdArray<f64>>> for HierarchicalModelFactory {
    type Program = HierarchicalModel;

    fn create(&self) -> Self::Program {
        HierarchicalModel {
            n_groups: self.n_groups,
            observations_per_group: self.observations_per_group,
        }
    }
}

#[test]
#[ignore = "Performance comparison test - run manually"]
fn test_three_way_performance_comparison() {
    // Model configuration
    let n_groups = 3;
    let observations_per_group = 5;

    let model = HierarchicalModel {
        n_groups,
        observations_per_group,
    };

    let backend_factory = DefaultBackendFactory::<Autodiff<NdArray<f64>>>::new();
    let program_factory = HierarchicalModelFactory {
        n_groups,
        observations_per_group,
    };

    let hmc_config = HMCConfig::new().step_size(0.05).num_leapfrog_steps(20);

    // Test configuration
    let chains = 4;
    let warmup = 200;
    let samples = 200;
    let seed = Some(42);

    println!("\n🔬 Three-Way Performance Comparison");
    println!("===================================");
    println!(
        "Model: {} groups × {} observations = {} parameters",
        n_groups,
        observations_per_group,
        2 + 2 * n_groups
    );
    println!("Chains: {}, Warmup: {}, Samples: {}\n", chains, warmup, samples);

    // 1. Sequential execution (baseline)
    println!("1️⃣  Running SEQUENTIAL execution (4 chains one after another)...");
    let sequential_start = Instant::now();

    let backend = TestBackend::new();
    let hmc = HMC::new(hmc_config.clone()).unwrap();

    for chain_id in 0..chains {
        let chain_seed = seed.map(|s| s + chain_id as u64);
        let config = MCMCConfig::new()
            .chains(1)
            .warmup(warmup)
            .samples(samples)
            .seed(chain_seed);

        let _result = hmc.sample(&model, &backend, &config).unwrap();
    }
    let sequential_time = sequential_start.elapsed();
    println!("   ✓ Sequential completed in {:.2}s\n", sequential_time.as_secs_f64());

    // 2. Standard parallel (with Arc contention)
    println!("2️⃣  Running STANDARD PARALLEL execution (shared Arc<Backend>)...");
    let parallel_config = MCMCConfig::new()
        .chains(chains)
        .warmup(warmup)
        .samples(samples)
        .seed(seed);

    let parallel_start = Instant::now();
    let _parallel_result = hmc.sample(&model, &backend, &parallel_config).unwrap();
    let parallel_time = parallel_start.elapsed();
    println!(
        "   ✓ Standard parallel completed in {:.2}s\n",
        parallel_time.as_secs_f64()
    );

    // 3. Isolated parallel (no contention)
    println!("3️⃣  Running ISOLATED PARALLEL execution (thread-local everything)...");
    let isolated_config = MCMCConfig::new()
        .chains(chains)
        .warmup(warmup)
        .samples(samples)
        .seed(seed);

    let isolated_start = Instant::now();
    let _isolated_result = hmc
        .sample_parallel_isolated(&program_factory, &backend_factory, &isolated_config)
        .unwrap();
    let isolated_time = isolated_start.elapsed();
    println!(
        "   ✓ Isolated parallel completed in {:.2}s\n",
        isolated_time.as_secs_f64()
    );

    // Calculate speedups
    let standard_speedup = sequential_time.as_secs_f64() / parallel_time.as_secs_f64();
    let isolated_speedup = sequential_time.as_secs_f64() / isolated_time.as_secs_f64();
    let improvement = isolated_time.as_secs_f64() / parallel_time.as_secs_f64();

    // Display results
    println!("📊 RESULTS");
    println!("==========");
    println!("Sequential (baseline):     {:.2}s", sequential_time.as_secs_f64());
    println!(
        "Standard parallel:         {:.2}s (speedup: {:.2}x)",
        parallel_time.as_secs_f64(),
        standard_speedup
    );
    println!(
        "Isolated parallel:         {:.2}s (speedup: {:.2}x)",
        isolated_time.as_secs_f64(),
        isolated_speedup
    );
    println!();

    // Analysis
    println!("📈 ANALYSIS");
    println!("===========");

    if standard_speedup < 1.0 {
        println!(
            "❌ Standard parallel is SLOWER than sequential by {:.0}%",
            (1.0 - standard_speedup) * 100.0
        );
        println!("   This confirms severe contention in the Arc<Backend> approach");
    } else {
        println!("✅ Standard parallel speedup: {:.2}x", standard_speedup);
    }

    if isolated_speedup > standard_speedup {
        println!(
            "✅ Isolated parallel is {:.1}x FASTER than standard parallel!",
            isolated_speedup / standard_speedup
        );
        println!("   Thread isolation successfully eliminates contention");
    } else if (isolated_speedup - standard_speedup).abs() < 0.1 {
        println!("⚠️  Isolated parallel shows similar performance to standard");
        println!("   The model may be too simple to benefit from isolation");
    } else {
        println!("❌ Isolated parallel is slower than expected");
        println!("   Further investigation needed");
    }

    println!();
    println!("🎯 EFFICIENCY");
    println!("=============");
    println!("Perfect linear speedup:    {:.2}x", chains as f64);
    println!(
        "Standard efficiency:       {:.0}%",
        (standard_speedup / chains as f64) * 100.0
    );
    println!(
        "Isolated efficiency:       {:.0}%",
        (isolated_speedup / chains as f64) * 100.0
    );

    if improvement < 1.0 {
        println!(
            "\n⏱️  Isolated takes {:.0}% MORE time than standard parallel",
            (1.0 / improvement - 1.0) * 100.0
        );
    } else {
        println!(
            "\n⏱️  Isolated takes {:.0}% LESS time than standard parallel",
            (1.0 - 1.0 / improvement) * 100.0
        );
    }
}
