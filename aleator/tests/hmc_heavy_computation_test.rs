//! Test with computationally heavy model to ensure parallelization overhead
//! doesn't dominate the actual computation.

#![cfg(feature = "burn-backend")]

use aleator::Context;
use aleator::inference::mcmc::hmc::{DefaultBackendFactory, HMC, HMCConfig, ProgramFactory};
use aleator::inference::{MCMCConfig, Program};
use aleator_core::backend::burn::BurnBackend;
use aleator_core::backend::{ComputeBackend, TensorOps};
use aleator_core::distributions::normal;
use burn::backend::{Autodiff, NdArray};
use std::iter::zip;
use std::time::Instant;

type TestBackend = BurnBackend<Autodiff<NdArray<f64>>>;

/// Heavy computational model with many parameters and expensive operations
#[derive(Clone)]
struct HeavyModel {
    n_parameters: usize,
    n_observations: usize,
}

impl Program<TestBackend> for HeavyModel {
    type Output = ();

    fn call(&self, ctx: &mut Context<TestBackend>) -> Result<Self::Output, aleator::context::ContextError> {
        // Many parameters to increase autodiff cost
        let mut params = Vec::new();

        for i in 0u32..u32::try_from(self.n_parameters).unwrap() {
            let param = ctx.sample(("param", i), &normal(ctx.backend(), 0.0, 1.0))?;
            params.push(param);
        }

        // Complex computation involving all parameters
        for obs_idx in 0u32..u32::try_from(self.n_observations).unwrap() {
            // Compute weighted sum of parameters (expensive due to autodiff)
            let mut sum = ctx.backend().scalar(0.0);
            for (i, param) in zip(0u32..u32::try_from(params.len()).unwrap(), params.iter()) {
                let weight = f64::from((i + obs_idx) % 7) / 7.0;
                let weight_tensor = ctx.backend().scalar(weight);
                let weighted = ctx.backend().mul(param, &weight_tensor);
                sum = ctx.backend().add(&sum, &weighted);
            }

            // Add non-linearity
            let scale = ctx.backend().scalar(0.1);
            let scaled = ctx.backend().mul(&sum, &scale);
            let mean = ctx.backend().exp(&scaled);

            // Observe with tight precision (makes gradient computation more sensitive)
            let obs_value = f64::from(obs_idx).mul_add(0.01, 0.5);
            ctx.observe(
                ("obs", obs_idx),
                &normal(ctx.backend(), mean.as_scalar(), 0.01),
                ctx.backend().scalar(obs_value),
            )?;
        }

        Ok(())
    }
}

struct HeavyModelFactory {
    n_parameters: usize,
    n_observations: usize,
}

impl ProgramFactory<Autodiff<NdArray<f64>>> for HeavyModelFactory {
    type Program = HeavyModel;

    fn create(&self) -> Self::Program {
        HeavyModel {
            n_parameters: self.n_parameters,
            n_observations: self.n_observations,
        }
    }
}

#[test]
#[ignore = "Heavy computation test - run manually"]
fn test_heavy_model_parallelization() {
    // Create a model with significant computational cost
    let n_parameters = 50; // Many parameters for autodiff
    let n_observations = 20; // Enough observations to make gradient expensive

    let model = HeavyModel {
        n_parameters,
        n_observations,
    };

    let backend_factory = DefaultBackendFactory::<Autodiff<NdArray<f64>>>::new();
    let program_factory = HeavyModelFactory {
        n_parameters,
        n_observations,
    };

    // Smaller step size for stability with many parameters
    let hmc_config = HMCConfig::new().step_size(0.001).num_leapfrog_steps(10);

    // Fewer iterations since each is expensive
    let chains = 4;
    let warmup = 50;
    let samples = 50;
    let seed = Some(42);

    println!("\n🏋️  Heavy Computation Parallelization Test");
    println!("==========================================");
    println!("Model: {n_parameters} parameters, {n_observations} observations");
    println!(
        "Computational cost: ~{} autodiff operations per gradient",
        n_parameters * n_observations
    );
    println!("Chains: {chains}, Warmup: {warmup}, Samples: {samples}\n");

    // 1. Sequential execution
    println!("Running SEQUENTIAL execution...");
    let sequential_start = Instant::now();

    let backend = TestBackend::new();
    let hmc = HMC::new(hmc_config).unwrap();

    for chain_id in 0..chains {
        println!("  Chain {chain_id} starting...");
        let chain_start = Instant::now();

        let chain_seed = seed.map(|s| s + chain_id as u64);
        let config = MCMCConfig::new()
            .chains(1)
            .warmup(warmup)
            .samples(samples)
            .seed(chain_seed);

        let _result = hmc.sample(&model, &backend, &config).unwrap();

        println!(
            "  Chain {} completed in {:.2}s",
            chain_id,
            chain_start.elapsed().as_secs_f64()
        );
    }
    let sequential_time = sequential_start.elapsed();
    println!("Sequential total: {:.2}s\n", sequential_time.as_secs_f64());

    // 2. Standard parallel
    println!("Running STANDARD PARALLEL execution...");
    let parallel_config = MCMCConfig::new()
        .chains(chains)
        .warmup(warmup)
        .samples(samples)
        .seed(seed);

    let parallel_start = Instant::now();
    let _parallel_result = hmc.sample(&model, &backend, &parallel_config).unwrap();
    let parallel_time = parallel_start.elapsed();
    println!("Standard parallel: {:.2}s\n", parallel_time.as_secs_f64());

    // 3. Isolated parallel
    println!("Running ISOLATED PARALLEL execution...");
    let isolated_start = Instant::now();
    let _isolated_result = hmc
        .sample_parallel_isolated(&program_factory, &backend_factory, &parallel_config)
        .unwrap();
    let isolated_time = isolated_start.elapsed();
    println!("Isolated parallel: {:.2}s\n", isolated_time.as_secs_f64());

    // Results
    let standard_speedup = sequential_time.as_secs_f64() / parallel_time.as_secs_f64();
    let isolated_speedup = sequential_time.as_secs_f64() / isolated_time.as_secs_f64();

    println!("📊 RESULTS");
    println!("==========");
    println!("Sequential:        {:.2}s (baseline)", sequential_time.as_secs_f64());
    println!(
        "Standard parallel: {:.2}s (speedup: {:.2}x, efficiency: {:.0}%)",
        parallel_time.as_secs_f64(),
        standard_speedup,
        (standard_speedup / chains as f64) * 100.0
    );
    println!(
        "Isolated parallel: {:.2}s (speedup: {:.2}x, efficiency: {:.0}%)",
        isolated_time.as_secs_f64(),
        isolated_speedup,
        (isolated_speedup / chains as f64) * 100.0
    );

    println!("\n💡 INSIGHTS");
    println!("============");

    if standard_speedup > 2.0 && isolated_speedup > 2.0 {
        println!("✅ Both approaches show good speedup with heavy computation!");
        println!("   The parallelization overhead is amortized by expensive gradients.");

        if isolated_speedup > standard_speedup * 1.1 {
            println!(
                "✅ Isolated is {:.0}% faster than standard!",
                ((isolated_speedup / standard_speedup) - 1.0) * 100.0
            );
            println!("   Thread isolation provides benefits even with heavy computation.");
        }
    } else if standard_speedup < 1.5 {
        println!("❌ Poor speedup even with heavy computation.");
        println!("   This suggests a fundamental bottleneck beyond Arc contention:");
        println!("   - Random number generation synchronization");
        println!("   - Memory bandwidth limitations");
        println!("   - CPU thermal throttling");
        println!("   - OS scheduling issues");
    }

    let avg_chain_time = sequential_time.as_secs_f64() / chains as f64;
    println!("\n📈 Per-chain timing:");
    println!("   Average sequential chain: {avg_chain_time:.2}s");
    println!(
        "   Parallel overhead: ~{:.2}s",
        parallel_time.as_secs_f64() - avg_chain_time
    );
}
