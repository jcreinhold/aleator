//! Compare Random Scan vs Adaptive MCMC performance.

#![allow(clippy::unwrap_used)]

use aleator::metropolis_hastings::{MCMCConfig, MCMCContext, MCMCSampler, MetropolisHastings};
use aleator_core::distributions::normal;
use std::time::Instant;

fn main() {
    println!("Comparing Random Scan vs Adaptive MCMC\n");

    // Model with strong correlations (challenging for Random Scan)
    let model = |ctx: &mut MCMCContext| {
        // Correlated bivariate normal
        let x = ctx.sample("x", &normal(0.0, 1.0))?;
        let y = ctx.sample("y", &normal(0.9 * x, 0.1))?; // Strong correlation!

        // Observe data that creates posterior correlation
        ctx.observe("obs_x", &normal(x + y, 0.5), 2.0)?;
        ctx.observe("obs_y", &normal(x - y, 0.5), 0.0)?;

        Ok(x)
    };

    let config = MCMCConfig::new().chains(4).warmup(5000).samples(10000).seed(Some(42));

    // Run Random Scan
    println!("Running Random Scan Metropolis-Hastings...");
    let start = Instant::now();

    let sampler_random = MetropolisHastings::new(0.1).unwrap().with_adaptive(false);

    let result_random = sampler_random.sample(model, config.clone()).unwrap();
    let time_random = start.elapsed();

    println!("Random Scan Results:");
    println!("  Time: {:.2}s", time_random.as_secs_f64());
    println!("  ESS: {:.1}", result_random.diagnostics.ess);
    println!(
        "  ESS/sec: {:.1}",
        result_random.diagnostics.ess / time_random.as_secs_f64()
    );
    println!("  R-hat: {:.4}", result_random.diagnostics.r_hat);
    println!(
        "  Mean acceptance rate: {:.1}%\n",
        result_random.diagnostics.acceptance_rate * 100.0
    );

    // Run Adaptive
    println!("Running Adaptive Metropolis-Hastings...");
    let start = Instant::now();

    let sampler_adaptive = MetropolisHastings::new(0.1).unwrap().with_adaptive(true);

    let result_adaptive = sampler_adaptive.sample(model, config).unwrap();
    let time_adaptive = start.elapsed();

    println!("Adaptive Results:");
    println!("  Time: {:.2}s", time_adaptive.as_secs_f64());
    println!("  ESS: {:.1}", result_adaptive.diagnostics.ess);
    println!(
        "  ESS/sec: {:.1}",
        result_adaptive.diagnostics.ess / time_adaptive.as_secs_f64()
    );
    println!("  R-hat: {:.4}", result_adaptive.diagnostics.r_hat);
    println!(
        "  Mean acceptance rate: {:.1}%\n",
        result_adaptive.diagnostics.acceptance_rate * 100.0
    );

    // Compare
    let ess_improvement = result_adaptive.diagnostics.ess / result_random.diagnostics.ess;
    let efficiency_improvement = (result_adaptive.diagnostics.ess / time_adaptive.as_secs_f64())
        / (result_random.diagnostics.ess / time_random.as_secs_f64());

    println!("Comparison:");
    println!("  ESS improvement: {ess_improvement:.1}x");
    println!("  Efficiency improvement: {efficiency_improvement:.1}x");

    if ess_improvement > 1.5 {
        println!("\n✅ Adaptive MCMC shows significant improvement!");
    } else {
        println!("\n⚠️  Adaptive MCMC needs more tuning.");
    }
}
