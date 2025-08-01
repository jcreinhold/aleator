//! Sequential Monte Carlo example: Parameter Learning
//!
//! This example demonstrates using SMC for learning an unknown parameter
//! from a sequence of noisy observations. This is a simple example where
//! we try to estimate a constant value from multiple measurements.

use aleator::smc::{SMC, SMCConfig, SMCContext};
use aleator::{Context, ContextError, auto};
use aleator_core::distributions::normal;

/// Parameter estimation model where we estimate a constant parameter
/// from a sequence of noisy observations.
///
/// This demonstrates the new SMC API with previous state access.
/// For parameter estimation, the "state" is the parameter value which
/// doesn't change over time, so we ignore the previous state.
#[allow(clippy::trivially_copy_pass_by_ref)]
fn filtering_model(
    ctx: &mut SMCContext,
    observation: &f64,
    _prev_state: Option<&f64>,
    _t: usize,
) -> Result<f64, ContextError> {
    // Sample the unknown parameter from prior (same at each time step)
    // In a true filtering model, we sample the same parameter each time
    let true_value = ctx.sample(auto(), &normal(0.0, 2.0))?;

    // Condition on observation with measurement noise
    ctx.observe(auto(), &normal(true_value, 0.5), *observation)?;

    Ok(true_value)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Initialize tracing for progress logs
    aleator::inference::init_tracing();

    // Generate synthetic observations from a true parameter value
    let true_parameter = 1.5;
    let mut rng = fastrand::Rng::with_seed(123);
    let observations: Vec<f64> = (0..10)
        .map(|_| (rng.f64() - 0.5).mul_add(1.0, true_parameter)) // Add noise
        .collect();

    println!("True parameter: {true_parameter:.3}");
    println!("Running SMC on {} observations", observations.len());

    // Configure SMC
    let config = SMCConfig::default()
        .particles(1000)
        .resampling_threshold(0.5)
        .seed(42)
        .progress(true);

    // Run SMC
    let smc = SMC::new();
    let result = smc.run(filtering_model, &observations, &config)?;

    // Display results
    println!("\nSMC Results:");
    println!("============");
    println!("Log marginal likelihood: {:.4}", result.log_marginal_likelihood);
    println!("Final ESS: {:.1}/{}", result.final_ess(), result.particles.len());
    println!("Resampling rate: {:.1}%", 100.0 * result.resampling_rate());
    println!("Elapsed time: {:.3}s", result.elapsed_seconds);

    // Extract parameter estimates
    let _final_values = result.values();
    let mean_estimate = result.mean();
    let variance = result.variance();

    println!("\nParameter estimate: {:.3} ± {:.3}", mean_estimate, variance.sqrt());
    println!("True parameter: {true_parameter:.3}");
    println!("Estimation error: {:.3}", (mean_estimate - true_parameter).abs());

    // Show credible interval
    if let Some((lower, upper)) = result.credible_interval_95() {
        println!("95% credible interval: [{lower:.3}, {upper:.3}]");
    }

    // Display ESS history
    println!("\nESS history:");
    for (t, &ess) in result.effective_sample_sizes.iter().enumerate() {
        let resampled = result.resampling_times.contains(&t);
        println!(
            "  t={}: ESS={:.1} {}",
            t,
            ess,
            if resampled { "(resampled)" } else { "" }
        );
    }

    Ok(())
}
