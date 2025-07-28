//! Benchmark tests for multi-parameter MCMC performance.

use aleator::context::MCMCContext;
use aleator::inference::MCMCConfig;
use aleator::inference::mcmc::{MCMCSampler, MetropolisHastings};
use aleator_core::distributions::{bernoulli, beta, gamma, normal};
use std::time::Instant;

/// Benchmark result for a single model
struct BenchmarkResult {
    model_name: &'static str,
    num_parameters: usize,
    elapsed_secs: f64,
    iterations_per_sec: f64,
    acceptance_rate: f64,
    posterior_mean: f64,
}

/// Run a benchmark on a model
fn benchmark_model<F>(name: &'static str, num_params: usize, model: F, config: &MCMCConfig) -> BenchmarkResult
where
    F: Fn(&mut MCMCContext) -> Result<f64, aleator::context::ContextError> + Send + Sync,
{
    println!("\nBenchmarking {name} ({num_params} parameters)...");

    let mcmc = MetropolisHastings::new(0.3).unwrap();
    let start = Instant::now();

    let result = mcmc.sample(model, config.clone()).unwrap();

    let elapsed = start.elapsed();
    let total_iterations = (config.chains * (config.warmup + config.samples)) as f64;
    let iterations_per_sec = total_iterations / elapsed.as_secs_f64();

    let posterior_mean = result.samples.iter().sum::<f64>() / result.samples.len() as f64;

    BenchmarkResult {
        model_name: name,
        num_parameters: num_params,
        elapsed_secs: elapsed.as_secs_f64(),
        iterations_per_sec,
        acceptance_rate: result.diagnostics.acceptance_rate,
        posterior_mean,
    }
}

#[test]
fn benchmark_multiparameter_models() {
    println!("\n=== Aleator Multi-Parameter MCMC Performance Benchmark ===\n");

    let config = MCMCConfig::new().chains(2).warmup(500).samples(1000).seed(Some(42));

    let mut results = Vec::new();

    // 1. Single parameter baseline: Beta-Bernoulli
    results.push(benchmark_model(
        "Beta-Bernoulli",
        1,
        |ctx: &mut MCMCContext| {
            let theta = ctx.sample("theta", &beta(2.0, 2.0))?;
            for i in 0..10 {
                ctx.observe(format!("obs_{i}"), &bernoulli(theta), 1.0)?;
            }
            Ok(theta)
        },
        &config,
    ));

    // 2. Two parameters: Simple regression
    results.push(benchmark_model(
        "Simple Regression",
        2,
        |ctx: &mut MCMCContext| {
            let alpha = ctx.sample("alpha", &normal(0.0, 10.0))?;
            let beta = ctx.sample("beta", &normal(0.0, 5.0))?;
            let sigma = ctx.sample("sigma", &gamma(2.0, 2.0))?;

            // Observe some data points
            let x_values = [1.0, 2.0, 3.0, 4.0, 5.0];
            let y_values = [2.8, 4.1, 6.2, 7.9, 10.1];

            for i in 0..5 {
                let mu = beta.mul_add(x_values[i], alpha);
                ctx.observe(format!("y_{i}"), &normal(mu, sigma), y_values[i])?;
            }

            Ok(alpha)
        },
        &config,
    ));

    // 3. Five parameters: Multiple regression
    results.push(benchmark_model(
        "Multiple Regression",
        5,
        |ctx: &mut MCMCContext| {
            let alpha = ctx.sample("alpha", &normal(0.0, 10.0))?;
            let beta1 = ctx.sample("beta1", &normal(0.0, 5.0))?;
            let beta2 = ctx.sample("beta2", &normal(0.0, 5.0))?;
            let beta3 = ctx.sample("beta3", &normal(0.0, 5.0))?;
            let sigma = ctx.sample("sigma", &gamma(2.0, 2.0))?;

            // Synthetic data
            for i in 0..10 {
                let i_ = f64::from(i);
                let x1 = i_ * 0.5;
                let x2 = i_.mul_add(0.3, 1.0);
                let x3 = i_.mul_add(-0.2, 2.0);
                let mu = beta3.mul_add(x3, beta2.mul_add(x2, beta1.mul_add(x1, alpha)));
                let y = mu + 0.5; // Synthetic observation
                ctx.observe(format!("y_{i}"), &normal(mu, sigma), y)?;
            }

            Ok(alpha)
        },
        &config,
    ));

    // 4. Ten parameters: Hierarchical model
    results.push(benchmark_model(
        "Hierarchical Model",
        10,
        |ctx: &mut MCMCContext| {
            // Global parameters
            let mu = ctx.sample("mu", &normal(0.0, 10.0))?;
            let tau = ctx.sample("tau", &gamma(2.0, 2.0))?;

            // Group-specific parameters (8 groups)
            let mut theta = Vec::new();
            for j in 0..8 {
                let theta_j = ctx.sample(format!("theta_{j}"), &normal(mu, tau))?;
                theta.push(theta_j);
            }

            // Observations
            let group_means = [2.8, 0.8, -0.3, 0.7, -0.1, 0.1, 1.8, 1.2];
            let group_sds = [1.5, 1.0, 1.6, 1.1, 0.9, 1.1, 1.0, 1.8];

            for j in 0..8 {
                ctx.observe(format!("obs_{j}"), &normal(theta[j], group_sds[j]), group_means[j])?;
            }

            Ok(mu)
        },
        &config,
    ));

    // Print results table
    println!("\n=== RESULTS ===\n");
    println!(
        "{:<25} {:>10} {:>12} {:>15} {:>15} {:>15}",
        "Model", "Parameters", "Time (s)", "Iter/sec", "Accept Rate", "Mean"
    );
    println!("{}", "-".repeat(95));

    for r in &results {
        println!(
            "{:<25} {:>10} {:>12.2} {:>15.0} {:>15.1}% {:>15.3}",
            r.model_name,
            r.num_parameters,
            r.elapsed_secs,
            r.iterations_per_sec,
            r.acceptance_rate * 100.0,
            r.posterior_mean,
        );
    }

    // Performance analysis
    println!("\n=== PERFORMANCE ANALYSIS ===\n");

    let single_param_speed = results[0].iterations_per_sec;
    let multi_param_speeds: Vec<f64> = results[1..].iter().map(|r| r.iterations_per_sec).collect();
    let avg_multi_speed = multi_param_speeds.iter().sum::<f64>() / multi_param_speeds.len() as f64;

    println!("Single-parameter speed: {single_param_speed:.0} iterations/sec");
    println!("Average multi-parameter speed: {avg_multi_speed:.0} iterations/sec");
    println!("Multi-parameter overhead: {:.1}x", single_param_speed / avg_multi_speed);

    // Verify all models converged (acceptance rate between 5% and 95%)
    let all_converged = results
        .iter()
        .all(|r| r.acceptance_rate > 0.05 && r.acceptance_rate < 0.95);
    assert!(all_converged, "Some models had poor acceptance rates");

    println!("\n✅ All benchmarks completed successfully!");
}
