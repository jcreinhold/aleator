//! Single-chain HMC profiling binary.
//!
//! This binary profiles single-chain HMC execution to identify performance bottlenecks
//! in the core HMC algorithm. Focuses on understanding where time is spent during
//! leapfrog integration, gradient computation, and parameter transforms.
//!
//! Use with samply: `samply record cargo run --profile profiling --bin profile_hmc_single`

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

/// Simple coin flip model with Beta-Bernoulli conjugacy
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
        // Prior: uniform belief about coin bias
        let bias = ctx.sample("bias", &beta(ctx.backend(), 1.0, 1.0))?;

        // Likelihood: observe coin flips
        for (i, &obs) in self.observations.iter().enumerate() {
            ctx.observe(
                ("flip", i),
                &bernoulli(ctx.backend(), bias.as_scalar()),
                ctx.backend().scalar(if obs { 1.0 } else { 0.0 }),
            )?;
        }

        Ok(())
    }
}

/// Normal-Normal conjugate model
#[derive(Clone)]
struct NormalModel {
    observations: Vec<f64>,
}

impl NormalModel {
    const fn new(observations: Vec<f64>) -> Self {
        Self { observations }
    }
}

impl Program<Backend> for NormalModel {
    type Output = ();

    fn call(&self, ctx: &mut Context<Backend>) -> Result<Self::Output, aleator::context::ContextError> {
        // Prior on mean
        let mean = ctx.sample("mean", &normal(ctx.backend(), 0.0, 10.0))?;

        // Observe data points with known variance
        for (i, &obs) in self.observations.iter().enumerate() {
            ctx.observe(
                ("obs", i),
                &normal(ctx.backend(), mean.as_scalar(), 1.0),
                ctx.backend().scalar(obs),
            )?;
        }

        Ok(())
    }
}

/// Gamma model (tests log transform performance)
#[derive(Clone)]
struct GammaModel {
    observations: Vec<f64>,
}

impl GammaModel {
    const fn new(observations: Vec<f64>) -> Self {
        Self { observations }
    }
}

impl Program<Backend> for GammaModel {
    type Output = ();

    fn call(&self, ctx: &mut Context<Backend>) -> Result<Self::Output, aleator::context::ContextError> {
        // Prior on rate parameter (requires log transform)
        let rate = ctx.sample("rate", &gamma(ctx.backend(), 2.0, 1.0))?;

        // Approximate Poisson likelihood with Normal
        // This tests the log transform on Gamma parameters
        for (i, &obs) in self.observations.iter().enumerate() {
            ctx.observe(
                format!("count_{i}"),
                &normal(ctx.backend(), rate.as_scalar(), rate.as_scalar().sqrt()),
                ctx.backend().scalar(obs),
            )?;
        }

        Ok(())
    }
}

/// Hierarchical model for testing complex parameter interactions
#[derive(Clone)]
struct HierarchicalModel {
    n_groups: usize,
    observations_per_group: usize,
}

impl HierarchicalModel {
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
        // Hyperpriors
        let global_mean = ctx.sample("global_mean", &normal(ctx.backend(), 0.0, 5.0))?;
        let global_std = ctx.sample("global_std", &gamma(ctx.backend(), 2.0, 2.0))?;

        // Group-level parameters and observations
        for group in 0..self.n_groups {
            let group_mean = ctx.sample(
                format!("group_{group}_mean"),
                &normal(ctx.backend(), global_mean.as_scalar(), global_std.as_scalar()),
            )?;

            // Observations per group
            for obs_idx in 0..self.observations_per_group {
                #[allow(clippy::cast_precision_loss)]
                let value = 0.2f64.mul_add(obs_idx as f64, 0.1f64.mul_add(group as f64, 0.5));
                ctx.observe(
                    format!("obs_{group}_{obs_idx}"),
                    &normal(ctx.backend(), group_mean.as_scalar(), 1.0),
                    ctx.backend().scalar(value),
                )?;
            }
        }

        Ok(())
    }
}

/// Profile a model with HMC
#[allow(clippy::needless_pass_by_value)]
fn profile_model<P: Program<Backend> + Clone + Send + Sync>(
    model: P,
    model_name: &str,
    hmc_config: &HMCConfig,
    warmup: usize,
    samples: usize,
) {
    println!("\n--- {model_name} Model ---");

    let backend = Backend::new();
    let mcmc_config = MCMCConfig::new()
        .chains(1) // Single chain for bottleneck analysis
        .warmup(warmup)
        .samples(samples)
        .seed(Some(42));

    let hmc = HMC::new(hmc_config.clone()).expect("Valid HMC config");

    // Run the model
    let start = Instant::now();
    let result = hmc
        .sample(&model, &backend, &mcmc_config)
        .expect("HMC sampling should succeed");
    let elapsed = start.elapsed();

    // Extract statistics
    let values: Vec<f64> = result.samples.iter().map(|sample| sample[0]).collect();
    let mean_value = values.iter().sum::<f64>() / values.len() as f64;
    let variance = values.iter().map(|&x| (x - mean_value).powi(2)).sum::<f64>() / values.len() as f64;

    println!("Performance Metrics:");
    println!("  Total time: {elapsed:.2?}");
    println!("  Samples/sec: {:.0}", samples as f64 / elapsed.as_secs_f64());
    println!("  Acceptance rate: {:.1}%", result.diagnostics.acceptance_rate * 100.0);
    println!("  Divergences: {}", result.diagnostics.divergences);
    println!("  ESS: {:.0}", result.diagnostics.ess);
    println!("  ESS/sec: {:.0}", result.diagnostics.ess_per_second);

    println!("Statistical Results:");
    println!("  Mean: {mean_value:.4}");
    println!("  Std: {:.4}", variance.sqrt());

    if result.diagnostics.divergences > 0 {
        println!("  ⚠️  Divergences detected - consider reducing step size");
    }
}

fn main() {
    println!("HMC Single-Chain Profiling");
    println!("===========================");
    println!("This profiles single-chain HMC execution to identify bottlenecks.");
    println!("Use samply to analyze where time is spent during execution.");

    // HMC configurations to test different aspects
    let configs = [
        ("Conservative", HMCConfig::new().step_size(0.01).num_leapfrog_steps(10)),
        ("Standard", HMCConfig::new().step_size(0.05).num_leapfrog_steps(20)),
        ("Aggressive", HMCConfig::new().step_size(0.1).num_leapfrog_steps(50)),
    ];

    let warmup = 1000;
    let samples = 2000;

    for (config_name, hmc_config) in &configs {
        println!(
            "\n\n🔧 Configuration: {} (step_size={}, leapfrog_steps={})",
            config_name, hmc_config.step_size, hmc_config.num_leapfrog_steps
        );
        println!("{}", "=".repeat(60));

        // Coin flip model - simple conjugate case
        let coin_model = CoinFlipModel::new(vec![true, true, false, true, true, false, true, true, true, false]);
        profile_model(coin_model, "Coin Flip (Beta-Bernoulli)", hmc_config, warmup, samples);

        // Normal model - tests gradient computation
        let normal_model = NormalModel::new(vec![1.2, 0.8, 1.5, 0.9, 1.1, 1.3, 0.7, 1.4, 1.0, 1.2]);
        profile_model(normal_model, "Normal-Normal", hmc_config, warmup, samples);

        // Gamma model - tests log transform performance
        let gamma_model = GammaModel::new(vec![3.0, 5.0, 2.0, 4.0, 6.0, 3.0, 4.0, 5.0]);
        profile_model(gamma_model, "Gamma (Log Transform)", hmc_config, warmup, samples);

        // Hierarchical model - tests complex parameter interactions
        let hierarchical_model = HierarchicalModel::new(5, 10);
        profile_model(hierarchical_model, "Hierarchical", hmc_config, warmup, samples);
    }

    println!("\n\n📊 Profiling Complete!");
    println!("======================");
    println!("Key areas to examine in the samply flame graph:");
    println!("1. 🔥 Gradient computation (GradientComputer)");
    println!("2. 🔥 Leapfrog integration (LeapfrogIntegrator)");
    println!("3. 🔥 Parameter transforms (LogTransform, LogitTransform)");
    println!("4. 🔥 Distribution sampling and log_prob computation");
    println!("5. 🔥 Tensor operations (Backend arithmetic)");
    println!("6. 🔥 Memory allocations (String::format!, Vec allocations)");

    println!("\nOptimization targets:");
    println!("• Functions taking >5% of total time");
    println!("• Unexpected memory allocations");
    println!("• Repeated computations in hot loops");
    println!("• Transform overhead vs computation time");
}
