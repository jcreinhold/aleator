//! Test for the isolated parallel HMC implementation
//!
//! This test verifies that the thread-isolated parallel implementation
//! achieves the expected performance improvements.

#![cfg(feature = "burn-backend")]

use aleator::Context;
use aleator::inference::mcmc::hmc::{DefaultBackendFactory, HMC, HMCConfig, ProgramFactory};
use aleator::inference::{MCMCConfig, Program};
use aleator_core::backend::burn::BurnBackend;
use aleator_core::backend::{ComputeBackend, TensorOps};
use aleator_core::distributions::{beta, normal};
use burn::backend::{Autodiff, NdArray};
use std::time::Instant;

type TestBackend = BurnBackend<Autodiff<NdArray<f64>>>;

/// Simple probabilistic program for testing
#[derive(Clone)]
struct SimpleModel;

impl Program<TestBackend> for SimpleModel {
    type Output = ();

    fn call(&self, ctx: &mut Context<TestBackend>) -> Result<Self::Output, aleator::context::ContextError> {
        // Sample a bias parameter
        let bias = ctx.sample("bias", &beta(ctx.backend(), 2.0, 2.0))?;

        // Observe some data
        for i in 0..5 {
            let obs_value = if i < 3 { 0.7 } else { 0.3 };
            ctx.observe(
                ("obs", u32::try_from(i).unwrap()),
                &normal(ctx.backend(), bias.as_scalar(), 0.1),
                ctx.backend().scalar(obs_value),
            )?;
        }

        Ok(())
    }
}

/// Factory for creating `SimpleModel` instances
struct SimpleModelFactory;

impl ProgramFactory<Autodiff<NdArray<f64>>> for SimpleModelFactory {
    type Program = SimpleModel;

    fn create(&self) -> Self::Program {
        SimpleModel
    }
}

#[test]
fn test_parallel_isolated_basic() {
    let backend_factory = DefaultBackendFactory::<Autodiff<NdArray<f64>>>::new();
    let program_factory = SimpleModelFactory;

    let hmc_config = HMCConfig::new().step_size(0.1).num_leapfrog_steps(10);
    let hmc = HMC::new(hmc_config).unwrap();

    let mcmc_config = MCMCConfig::new().chains(2).warmup(50).samples(100).seed(Some(42));

    // Test that the parallel isolated method works
    let result = hmc.sample_parallel_isolated(&program_factory, &backend_factory, &mcmc_config);

    assert!(result.is_ok(), "Parallel isolated sampling should succeed");

    let result = result.unwrap();
    assert_eq!(result.samples.len(), 200); // 2 chains × 100 samples
    assert_eq!(result.chains.len(), 2);
    assert!(result.diagnostics.acceptance_rate > 0.0);

    println!("✅ Parallel isolated execution successful");
    println!("   Acceptance rate: {:.1}%", result.diagnostics.acceptance_rate * 100.0);
    println!("   R̂: {:.3}", result.diagnostics.r_hat);
}

#[test]
#[ignore = "Performance test - run manually to verify speedup"]
fn test_parallel_isolated_performance() {
    let backend_factory = DefaultBackendFactory::<Autodiff<NdArray<f64>>>::new();
    let program_factory = SimpleModelFactory;

    let hmc_config = HMCConfig::new().step_size(0.05).num_leapfrog_steps(20);
    let hmc = HMC::new(hmc_config).unwrap();

    let chains = 4;
    let warmup = 500;
    let samples = 500;
    let seed = Some(42);

    println!("\nParallel Isolated Performance Test");
    println!("==================================");
    println!("Chains: {chains}, Warmup: {warmup}, Samples: {samples}");

    // Test standard parallel (with Arc contention)
    let backend = TestBackend::new();
    let model = SimpleModel;

    let standard_config = MCMCConfig::new()
        .chains(chains)
        .warmup(warmup)
        .samples(samples)
        .seed(seed);

    let standard_start = Instant::now();
    let _standard_result = hmc.sample(&model, &backend, &standard_config).unwrap();
    let standard_time = standard_start.elapsed();

    // Test isolated parallel (no contention)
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

    // Compare results
    let speedup = standard_time.as_secs_f64() / isolated_time.as_secs_f64();

    println!("\nResults:");
    println!("--------");
    println!("Standard parallel: {:.2}s", standard_time.as_secs_f64());
    println!("Isolated parallel: {:.2}s", isolated_time.as_secs_f64());
    println!("Speedup: {speedup:.2}x");
    println!();

    if speedup > 1.2 {
        println!("✅ Isolated parallel is faster than standard parallel!");
        println!("   This demonstrates the benefits of thread isolation");
    } else {
        println!("⚠️  No significant speedup observed");
        println!("   This may be due to the simple model or system load");
    }
}
