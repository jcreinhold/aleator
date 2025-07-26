//! Realistic parallel HMC performance test
//!
//! This test uses a more complex model to ensure there's enough computational
//! work per chain to overcome parallelization overhead.

#![cfg(feature = "burn-backend")]

use aleator::Context;
use aleator::inference::mcmc::hmc::{HMC, HMCConfig};
use aleator::inference::{MCMCConfig, Program};
use aleator_core::backend::burn::BurnBackend;
use aleator_core::backend::{ComputeBackend, TensorOps};
use aleator_core::distributions::{bernoulli, beta, gamma, normal};
use burn::backend::{Autodiff, NdArray};
use std::time::Instant;

type TestBackend = BurnBackend<Autodiff<NdArray<f64>>>;

/// More complex hierarchical model to ensure sufficient computation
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
        for group in 0..self.n_groups {
            let group_mean = ctx.sample(
                format!("group_{}_mean", group),
                &normal(ctx.backend(), global_mean.as_scalar(), global_std.as_scalar()),
            )?;
            
            let group_std = ctx.sample(
                format!("group_{}_std", group),
                &gamma(ctx.backend(), 2.0, 1.0),
            )?;

            // Observations within group
            for obs in 0..self.observations_per_group {
                // Create synthetic observation
                let value = 0.1 * group as f64 + 0.01 * obs as f64 + 0.5;
                ctx.observe(
                    format!("obs_{}_{}", group, obs),
                    &normal(ctx.backend(), group_mean.as_scalar(), group_std.as_scalar()),
                    ctx.backend().scalar(value),
                )?;
            }
        }

        Ok(())
    }
}

#[test]
#[ignore = "Performance test - run manually"]
fn test_realistic_parallel_performance() {
    // Use a model with more parameters to ensure enough work
    let model = HierarchicalModel {
        n_groups: 3,
        observations_per_group: 5,
    };
    
    let backend = TestBackend::new();
    let hmc_config = HMCConfig::new()
        .step_size(0.05)  // Reasonable step size
        .num_leapfrog_steps(20); // Moderate computation
    let hmc = HMC::new(hmc_config).unwrap();

    // Test configuration
    let chains = 4;
    let warmup = 200;
    let samples = 200;
    let seed = Some(42);

    println!("Realistic Performance Test: {} chains, {} warmup, {} samples", chains, warmup, samples);
    println!("Model: {} groups × {} observations = {} parameters", 
             model.n_groups, model.observations_per_group, 
             2 + 2 * model.n_groups); // global_mean, global_std + group means and stds
    println!("==============================================================");

    // Sequential execution (1 chain × 4 times)
    println!("\nRunning sequential chains...");
    let sequential_start = Instant::now();

    for chain_id in 0..chains {
        let chain_seed = seed.map(|s| s + chain_id as u64);
        let config = MCMCConfig::new()
            .chains(1)
            .warmup(warmup)
            .samples(samples)
            .seed(chain_seed);
        
        let _result = hmc.sample(&model, &backend, &config).unwrap();
        println!("  Chain {} completed", chain_id);
    }
    let sequential_time = sequential_start.elapsed();

    // Parallel execution (4 chains simultaneously)
    println!("\nRunning parallel chains...");
    let parallel_start = Instant::now();
    let parallel_config = MCMCConfig::new()
        .chains(chains)
        .warmup(warmup)
        .samples(samples)
        .seed(seed);

    let _result = hmc.sample(&model, &backend, &parallel_config).unwrap();
    let parallel_time = parallel_start.elapsed();

    // Calculate speedup
    let speedup = sequential_time.as_secs_f64() / parallel_time.as_secs_f64();

    println!("\n📊 Results:");
    println!("==========");
    println!("Sequential time: {:.2}s", sequential_time.as_secs_f64());
    println!("Parallel time:   {:.2}s", parallel_time.as_secs_f64());
    println!("Speedup:         {:.2}x", speedup);
    println!("Efficiency:      {:.1}%", (speedup / chains as f64) * 100.0);
    println!();

    // Analysis
    if speedup >= 3.0 {
        println!("✅ Excellent speedup achieved! (>= 3.0x)");
        println!("   Near-linear scaling indicates minimal contention");
    } else if speedup >= 2.0 {
        println!("⚠️  Good speedup achieved (>= 2.0x but < 3.0x)");
        println!("   Some overhead from memory contention or synchronization");
    } else if speedup >= 1.5 {
        println!("⚠️  Moderate speedup achieved (>= 1.5x but < 2.0x)");
        println!("   Significant overhead - possible causes:");
        println!("   - Memory bandwidth saturation");
        println!("   - False sharing in cache lines");
        println!("   - Lock contention in random number generation");
    } else {
        println!("❌ Poor speedup (< 1.5x)");
        println!("   Parallelization overhead dominates - possible causes:");
        println!("   - Model too simple (not enough work per chain)");
        println!("   - Severe memory contention");
        println!("   - Thread synchronization overhead");
    }

    println!("\n💡 Insights:");
    println!("- Perfect linear speedup: {}x", chains);
    println!("- Actual speedup: {:.2}x", speedup);
    println!("- Parallel efficiency: {:.1}%", (speedup / chains as f64) * 100.0);
    println!("- Lost to overhead: {:.1}%", (1.0 - speedup / chains as f64) * 100.0);
}

#[test]
fn test_verify_model_works() {
    // Quick test to ensure the model is valid
    let model = HierarchicalModel {
        n_groups: 2,
        observations_per_group: 3,
    };
    
    let backend = TestBackend::new();
    let hmc = HMC::new(HMCConfig::default()).unwrap();
    let config = MCMCConfig::new()
        .chains(1)
        .warmup(10)
        .samples(10)
        .seed(Some(42));

    let result = hmc.sample(&model, &backend, &config).unwrap();
    
    assert_eq!(result.samples.len(), 10);
    assert!(result.diagnostics.acceptance_rate > 0.0);
    
    println!("✅ Model validation passed");
}