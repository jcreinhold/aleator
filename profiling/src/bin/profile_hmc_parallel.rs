//! HMC parallel execution profiling binary.
//!
//! This binary benchmarks HMC parallel chain execution to identify performance
//! characteristics and bottlenecks. Compares sequential vs parallel execution
//! across different model complexities and chain counts.
//!
//! Use with samply: `samply record cargo run --profile profiling --bin profile_hmc_parallel`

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

/// Benchmark result for a single HMC run
#[derive(Debug)]
struct HMCBenchmarkResult {
    execution_mode: String,
    model: String,
    chains: usize,
    total_time_ms: u128,
    samples_per_sec: f64,
    acceptance_rate: f64,
    r_hat: f64,
    divergences: usize,
    mean_value: f64,
}

impl HMCBenchmarkResult {
    fn print_header() {
        println!(
            "\n{:<15} | {:<20} | {:>6} | {:>10} | {:>12} | {:>8} | {:>6} | {:>5} | {:>10}",
            "Mode", "Model", "Chains", "Time(ms)", "Samples/sec", "Accept%", "R-hat", "Div", "Mean"
        );
        println!("{}", "-".repeat(105));
    }

    fn print(&self) {
        println!(
            "{:<15} | {:<20} | {:>6} | {:>10} | {:>12.0} | {:>8.1} | {:>6.3} | {:>5} | {:>10.4}",
            self.execution_mode,
            self.model,
            self.chains,
            self.total_time_ms,
            self.samples_per_sec,
            self.acceptance_rate * 100.0,
            self.r_hat,
            self.divergences,
            self.mean_value
        );
    }
}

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
        for (i, &obs) in zip(
            0..u32::try_from(self.observations.len()).unwrap(),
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

        // Observe data points
        for (i, &obs) in zip(
            0..u32::try_from(self.observations.len()).unwrap(),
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
        let n_groups = u32::try_from(self.n_groups).unwrap();
        let observations_per_group = u32::try_from(self.observations_per_group).unwrap();

        // Group-level parameters and observations
        for group in 0u32..n_groups {
            let group_mean = ctx.sample(
                ("group_mean", group),
                &normal(ctx.backend(), global_mean.as_scalar(), global_std.as_scalar()),
            )?;

            // Observations per group
            for obs_idx in 0..observations_per_group {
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

/// Benchmark a model with different execution modes
fn benchmark_model<P: Program<Backend> + Clone + Send + Sync>(
    model: &P,
    model_name: &str,
    hmc_config: &HMCConfig,
    chain_counts: &[usize],
    warmup: usize,
    samples: usize,
) -> Vec<HMCBenchmarkResult> {
    let mut results = Vec::new();
    let backend = Backend::new();

    for &chains in chain_counts {
        let mcmc_config = MCMCConfig::new()
            .chains(chains)
            .warmup(warmup)
            .samples(samples)
            .seed(Some(42));

        let hmc = HMC::new(hmc_config.clone()).expect("Valid HMC config");

        // Always use the regular sample method - it will automatically
        // choose parallel execution for multiple chains
        let start = Instant::now();
        let result = hmc
            .sample(model, &backend, &mcmc_config)
            .expect("HMC sampling should succeed");
        let elapsed = start.elapsed();

        // Determine execution mode based on chains
        let execution_mode = if chains == 1 {
            "Sequential".to_string()
        } else {
            "Parallel".to_string()
        };

        // Extract first parameter for analysis
        let values: Vec<f64> = result.samples.iter().map(|sample| sample[0]).collect();
        let mean_value = values.iter().sum::<f64>() / values.len() as f64;

        let total_samples = samples * chains;
        results.push(HMCBenchmarkResult {
            execution_mode,
            model: model_name.to_string(),
            chains,
            total_time_ms: elapsed.as_millis(),
            samples_per_sec: total_samples as f64 / elapsed.as_secs_f64(),
            acceptance_rate: result.diagnostics.acceptance_rate,
            r_hat: result.diagnostics.r_hat,
            divergences: result.diagnostics.divergences,
            mean_value,
        });
    }

    results
}

fn main() {
    println!("HMC Parallel Execution Profiling");
    println!("=================================");

    // HMC configuration optimized for profiling
    let hmc_config = HMCConfig::new().step_size(0.05).num_leapfrog_steps(20);

    let warmup = 500;
    let samples = 1000;
    let chain_counts = &[1, 2, 4, 8]; // Test scaling

    let mut all_results = Vec::new();

    println!("\nBenchmarking Coin Flip Model (Beta-Bernoulli)...");
    let coin_model = CoinFlipModel::new(vec![true, true, false, true, true, false, true, true, true, false]);
    let coin_results = benchmark_model(&coin_model, "Coin Flip", &hmc_config, chain_counts, warmup, samples);
    all_results.extend(coin_results);

    println!("Benchmarking Normal Model...");
    let normal_model = NormalModel::new(vec![1.2, 0.8, 1.5, 0.9, 1.1, 1.3, 0.7, 1.4, 1.0, 1.2]);
    let normal_results = benchmark_model(&normal_model, "Normal", &hmc_config, chain_counts, warmup, samples);
    all_results.extend(normal_results);

    println!("Benchmarking Hierarchical Model...");
    let hierarchical_model = HierarchicalModel::new(3, 5); // Smaller for profiling
    let hierarchical_results = benchmark_model(
        &hierarchical_model,
        "Hierarchical",
        &hmc_config,
        chain_counts,
        warmup,
        samples,
    );
    all_results.extend(hierarchical_results);

    // Print comprehensive results
    HMCBenchmarkResult::print_header();
    for result in &all_results {
        result.print();
    }

    // Performance analysis
    println!("\n\nPerformance Analysis:");
    println!("====================");

    // Analyze speedup for each model
    for model_name in &["Coin Flip", "Normal", "Hierarchical"] {
        let model_results: Vec<_> = all_results.iter().filter(|r| r.model == *model_name).collect();

        if let Some(sequential) = model_results.iter().find(|r| r.chains == 1) {
            println!("\n{model_name} Model Speedup Analysis:");

            for chains in &[2, 4, 8] {
                if let Some(parallel) = model_results.iter().find(|r| r.chains == *chains) {
                    let speedup = sequential.total_time_ms as f64 / parallel.total_time_ms as f64;
                    let efficiency = speedup / *chains as f64;
                    println!(
                        "  {} chains: {:.2}x speedup ({:.1}% efficiency)",
                        chains,
                        speedup,
                        efficiency * 100.0
                    );
                }
            }
        }
    }

    // Overall statistics
    let sequential_results: Vec<_> = all_results.iter().filter(|r| r.chains == 1).collect();
    let parallel_results: Vec<_> = all_results.iter().filter(|r| r.chains > 1).collect();

    if !sequential_results.is_empty() && !parallel_results.is_empty() {
        let avg_sequential_rate =
            sequential_results.iter().map(|r| r.samples_per_sec).sum::<f64>() / sequential_results.len() as f64;

        let avg_parallel_rate =
            parallel_results.iter().map(|r| r.samples_per_sec).sum::<f64>() / parallel_results.len() as f64;

        println!("\nOverall Performance:");
        println!("  Average sequential rate: {avg_sequential_rate:.0} samples/sec");
        println!("  Average parallel rate: {avg_parallel_rate:.0} samples/sec");
        println!("  Overall improvement: {:.2}x", avg_parallel_rate / avg_sequential_rate);
    }

    let total_divergences: usize = all_results.iter().map(|r| r.divergences).sum();
    if total_divergences > 0 {
        println!("\nWarning: {total_divergences} total divergences detected across all runs");
        println!("Consider reducing step size or increasing target acceptance rate");
    }

    println!("\nProfiling complete! Use samply to analyze performance bottlenecks.");
}
