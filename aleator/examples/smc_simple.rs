//! Simple Sequential Monte Carlo example
//!
//! This example demonstrates SMC on a basic model where we observe
//! a sequence of binary outcomes from a coin with unknown bias.

use aleator::smc::{SMC, SMCConfig, SMCContext};
use aleator::{Context, ContextError, auto};
use aleator_core::distributions::{bernoulli, beta};

/// Model for coin flips with unknown bias
#[allow(clippy::trivially_copy_pass_by_ref)]
fn coin_flip_model(
    ctx: &mut SMCContext,
    observation: &f64,
    _prev_state: Option<&f64>,
    _t: usize,
) -> Result<f64, ContextError> {
    // Sample coin bias from prior (same parameter at each time step)
    let bias = ctx.sample(auto(), &beta(1.0, 1.0))?;

    // Condition on observation (0.0 or 1.0)
    ctx.observe(auto(), &bernoulli(bias), *observation)?;

    Ok(bias)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Initialize tracing for progress logs
    // Note: Set RUST_LOG=info environment variable to see progress
    aleator::inference::init_tracing();

    // Generate synthetic observations from a biased coin
    let true_bias = 0.7;
    let mut rng = fastrand::Rng::with_seed(42);
    let observations: Vec<f64> = (0..20).map(|_| if rng.f64() < true_bias { 1.0 } else { 0.0 }).collect();

    let num_heads = observations.iter().filter(|&&x| (x - 1.0).abs() < f64::EPSILON).count();
    println!("True bias: {true_bias:.3}");
    println!("Observed: {} heads out of {} flips", num_heads, observations.len());

    // Configure SMC
    let config = SMCConfig::default().particles(500).resampling_threshold(0.5).seed(42);

    // Run SMC
    let smc = SMC::new();
    let result = smc.run(coin_flip_model, &observations, &config)?;

    // Display results
    println!("\nSMC Results:");
    println!("============");
    println!("Log marginal likelihood: {:.4}", result.log_marginal_likelihood);
    println!("Final ESS: {:.1}/{}", result.final_ess(), result.particles.len());

    // Extract bias estimates
    let mean_bias = result.mean();
    let variance = result.variance();

    println!("\nBias estimate: {:.3} ± {:.3}", mean_bias, variance.sqrt());
    println!("True bias: {true_bias:.3}");
    println!("Estimation error: {:.3}", (mean_bias - true_bias).abs());

    // Show credible interval
    if let Some((lower, upper)) = result.credible_interval_95() {
        println!("95% credible interval: [{lower:.3}, {upper:.3}]");
    }

    // Show how estimate evolved
    println!("\nResampling occurred at observations: {:?}", result.resampling_times);

    Ok(())
}
