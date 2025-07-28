//! Comprehensive test to verify trace randomization across chains.
//! This test inspects trace values during execution to ensure each chain
//! maintains independent random states.

use aleator::context::MCMCContext;
use aleator::inference::MCMCConfig;
use aleator::inference::mcmc::{MCMCSampler, MetropolisHastings};
use aleator_core::distributions::{bernoulli, beta, gamma, normal};
use std::sync::{Arc, Mutex};
use tracing::{Level, info};
use tracing_subscriber::EnvFilter;

/// Structure to capture trace values during execution
#[derive(Debug, Clone)]
struct TraceSnapshot {
    chain_id: usize,
    iteration: usize,
    parameters: Vec<(String, f64)>,
}

#[test]
fn test_trace_randomization_throughout_execution() {
    // Initialize tracing at INFO level to capture chain execution
    let _ = tracing_subscriber::fmt()
        .with_max_level(Level::INFO)
        .with_env_filter(EnvFilter::from_default_env())
        .try_init();

    // Shared storage for trace snapshots
    let snapshots = Arc::new(Mutex::new(Vec::new()));
    let snapshots_clone = Arc::clone(&snapshots);

    // Model with multiple parameter types to verify comprehensive randomization
    let model = move |ctx: &mut MCMCContext| -> Result<f64, _> {
        // Continuous parameters
        let mu = ctx.sample("mu", &normal(0.0, 10.0))?;
        let tau = ctx.sample("tau", &gamma(2.0, 2.0))?;

        // Constrained parameter (0-1)
        let prob = ctx.sample("prob", &beta(2.0, 5.0))?;

        // Discrete parameter
        let flag = ctx.sample("flag", &bernoulli(prob))?;

        // Hierarchical structure
        let theta1 = ctx.sample("theta1", &normal(mu, tau))?;
        let theta2 = ctx.sample("theta2", &normal(mu, tau))?;

        // Capture current trace state (first 10 iterations only)
        if let Ok(mut snaps) = snapshots_clone.try_lock() {
            if snaps.len() < 40 {
                // 10 iterations × 4 chains
                let params = vec![
                    ("mu".to_string(), mu),
                    ("tau".to_string(), tau),
                    ("prob".to_string(), prob),
                    ("flag".to_string(), flag),
                    ("theta1".to_string(), theta1),
                    ("theta2".to_string(), theta2),
                ];

                // Try to infer chain_id from thread name or use a counter
                let chain_id = snaps.len() / 10; // Rough approximation
                let iteration = snaps.len() % 10;

                snaps.push(TraceSnapshot {
                    chain_id,
                    iteration,
                    parameters: params,
                });
            }
        }

        // Observations
        ctx.observe("obs1", &normal(theta1, 0.5), 1.0)?;
        ctx.observe("obs2", &normal(theta2, 0.5), -0.5)?;
        ctx.observe("binary_obs", &bernoulli(prob), 1.0)?;

        Ok(mu)
    };

    let mcmc = MetropolisHastings::new(0.3).unwrap();

    // Run with 4 chains
    let config = MCMCConfig::new()
        .chains(4)
        .warmup(5) // Short warmup to capture early iterations
        .samples(20) // Small sample size for focused analysis
        .seed(Some(12345))
        .compute_diagnostics(true);

    info!("Starting MCMC with 4 chains");
    let result = mcmc.sample(model, config).unwrap();

    // Analyze the captured snapshots
    let snaps = snapshots.lock().unwrap();

    println!("\n=== Trace Values Across Chains and Iterations ===");
    println!("Total snapshots captured: {}\n", snaps.len());

    // Group by iteration to compare across chains
    for iter in 0..5 {
        println!("Iteration {iter}:");
        println!("------------");

        for chain in 0..4 {
            // Find snapshot for this chain/iteration
            if let Some(snap) = snaps.iter().find(|s| s.chain_id == chain && s.iteration == iter) {
                println!("  Chain {chain}:");
                for (param, value) in &snap.parameters {
                    println!("    {param}: {value:.6}");
                }
            }
        }
        println!();
    }

    // Verify initial values are different across chains
    println!("\n=== Initial Parameter Values (Iteration 0) ===");
    let mut initial_values: Vec<Vec<f64>> = vec![vec![]; 4];

    for (chain, initial_value) in initial_values.iter_mut().enumerate().take(4) {
        if let Some(snap) = snaps.iter().find(|s| s.chain_id == chain && s.iteration == 0) {
            for (param, value) in &snap.parameters {
                initial_value.push(*value);
                println!("Chain {chain} - {param}: {value:.6}");
            }
        }
    }

    // Check that chains have different initial values
    let all_same = (0..3).all(|i| {
        initial_values[i]
            .iter()
            .zip(&initial_values[i + 1])
            .all(|(a, b)| (a - b).abs() < 1e-10)
    });

    assert!(
        !all_same,
        "All chains have identical initial values - randomization failed!"
    );

    // Analyze actual MCMC results
    println!("\n=== MCMC Results Analysis ===");

    // Get samples for each parameter across chains
    let params = ["mu", "tau", "prob", "flag", "theta1", "theta2"];

    for param in &params {
        if let Some(chains) = result.get_parameter_chain_samples_static(param) {
            println!("\nParameter: {param}");
            println!("First 5 samples from each chain:");

            for (chain_id, chain) in chains.iter().enumerate() {
                let first_5: Vec<f64> = chain.iter().take(5).copied().collect();
                println!("  Chain {chain_id}: {first_5:?}");

                // Calculate chain statistics
                let mean = chain.iter().sum::<f64>() / chain.len() as f64;
                let min = chain.iter().fold(f64::INFINITY, |a, &b| a.min(b));
                let max = chain.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));

                println!("    Stats: mean={mean:.4}, min={min:.4}, max={max:.4}");
            }
        }
    }

    // Verify chains are exploring different regions initially
    println!("\n=== Chain Independence Verification ===");

    let mu_chains = result.get_parameter_chain_samples_static("mu").unwrap();

    // Compare first 10 samples across chains
    let mut different_count = 0;
    let samples_to_compare = 10.min(mu_chains[0].len());

    for i in 0..samples_to_compare {
        let values: Vec<f64> = mu_chains.iter().map(|chain| chain[i]).collect();

        // Check if values are different across chains
        let all_same = values.windows(2).all(|w| (w[0] - w[1]).abs() < 1e-10);
        if !all_same {
            different_count += 1;
        }

        println!("Sample {i}: {values:?} (same: {all_same})");
    }

    println!("\nSamples with different values across chains: {different_count}/{samples_to_compare}");

    assert!(
        different_count > samples_to_compare / 2,
        "Chains are too similar - expected more variation"
    );

    // Final diagnostics
    println!("\n=== Convergence Diagnostics ===");
    println!("R-hat: {:.4}", result.diagnostics.r_hat);
    println!("ESS: {:.0}", result.diagnostics.ess);
    println!("Acceptance rate: {:.2}%", result.diagnostics.acceptance_rate * 100.0);

    println!("\n✓ Trace randomization verified: Each chain maintains independent random state");
}

#[test]
fn test_trace_replay_randomization() {
    // Test specifically for trace replay to ensure parameter updates are randomized
    let _ = tracing_subscriber::fmt()
        .with_max_level(Level::DEBUG)
        .with_env_filter(EnvFilter::from_default_env())
        .try_init();

    let model = |ctx: &mut MCMCContext| -> Result<f64, _> {
        let alpha = ctx.sample("alpha", &normal(0.0, 5.0))?;
        let beta = ctx.sample("beta", &gamma(2.0, 1.0))?;

        ctx.observe("y", &normal(alpha * beta, 0.1), 2.0)?;

        Ok(alpha)
    };

    let mcmc = MetropolisHastings::new(0.5).unwrap();

    // Run with 2 chains for simpler analysis
    let config = MCMCConfig::new().chains(2).warmup(10).samples(50).seed(Some(99999));

    info!("Testing trace replay randomization");
    let result = mcmc.sample(model, config).unwrap();

    // Analyze parameter trajectories
    let alpha_chains = result.get_parameter_chain_samples_static("alpha").unwrap();
    let beta_chains = result.get_parameter_chain_samples_static("beta").unwrap();

    println!("\n=== Trace Replay Analysis ===");
    println!("Comparing parameter trajectories between chains:\n");

    // Check that parameters follow different trajectories
    let mut alpha_diffs = 0;
    let mut beta_diffs = 0;

    for i in 0..alpha_chains[0].len() {
        let alpha_diff = (alpha_chains[0][i] - alpha_chains[1][i]).abs();
        let beta_diff = (beta_chains[0][i] - beta_chains[1][i]).abs();

        if alpha_diff > 1e-6 {
            alpha_diffs += 1;
        }
        if beta_diff > 1e-6 {
            beta_diffs += 1;
        }

        if i < 10 {
            println!("Sample {i}: alpha_diff={alpha_diff:.6}, beta_diff={beta_diff:.6}");
        }
    }

    println!(
        "\nDifferent values: alpha={}/{}, beta={}/{}",
        alpha_diffs,
        alpha_chains[0].len(),
        beta_diffs,
        beta_chains[0].len()
    );

    // Most samples should be different between chains
    assert!(
        alpha_diffs > alpha_chains[0].len() * 3 / 4,
        "Alpha trajectories too similar between chains"
    );
    assert!(
        beta_diffs > beta_chains[0].len() * 3 / 4,
        "Beta trajectories too similar between chains"
    );

    println!("\n✓ Trace replay maintains independent randomization across chains");
}
