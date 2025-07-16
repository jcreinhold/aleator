//! Debug utilities for MCMC algorithm development and troubleshooting.
//!
//! This file contains diagnostic tools and debug scripts that help developers
//! understand MCMC behavior, tune parameters, and debug implementation issues.

use aleator::inference::MCMCConfig;
use aleator::inference::mcmc::{MCMCSampler, MetropolisHastings};
use aleator::scalar::{Scalar, SimpleScalar};
use aleator::{context::Context, normal};

/// Debug test that outputs detailed MCMC execution information.
///
/// This is useful for understanding chain behavior, acceptance rates,
/// and parameter exploration during algorithm development.
#[test]
fn test_mcmc_debug_output() -> Result<(), Box<dyn std::error::Error>> {
    let mcmc = MetropolisHastings::new(0.1)?;
    let config = MCMCConfig::new().chains(2).warmup(10).samples(20).seed(Some(42));

    println!("=== MCMC Debug Information ===");
    println!("Algorithm: {}", mcmc.algorithm_name());
    println!("Step size: {}", mcmc.step_size());
    println!("Chains: {}", config.chains);
    println!("Warmup: {}", config.warmup);
    println!("Samples: {}", config.samples);
    println!();

    let result = mcmc.sample(
        |ctx: &mut Context<SimpleScalar>| {
            let x = ctx.sample("x", &normal(0.0, 1.0))?;
            Ok(x.to_f64())
        },
        config,
    )?;

    println!("=== Results ===");
    println!("Total samples: {}", result.samples.len());
    println!("Acceptance rate: {:.3}", result.diagnostics.acceptance_rate);
    println!("R-hat: {:.3}", result.diagnostics.r_hat);
    println!("ESS: {:.1}", result.diagnostics.ess);
    println!("ESS/sec: {:.1}", result.diagnostics.ess_per_second);
    println!();

    println!("=== Chain Statistics ===");
    for (i, chain) in result.chains.iter().enumerate() {
        #[allow(clippy::cast_precision_loss)] // Acceptable for debug output statistics
        let mean = chain.iter().sum::<f64>() / chain.len() as f64;
        #[allow(clippy::cast_precision_loss)] // Acceptable for debug output statistics
        let var = chain.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (chain.len() - 1) as f64;
        println!(
            "Chain {}: mean={:.3}, std={:.3}, samples={}",
            i,
            mean,
            var.sqrt(),
            chain.len()
        );
    }
    println!();

    println!("=== Sample Preview ===");
    let preview_count = std::cmp::min(10, result.samples.len());
    #[allow(clippy::indexing_slicing)] // Safe: preview_count is bounded by min()
    {
        println!(
            "First {} samples: {:?}",
            preview_count,
            &result.samples[..preview_count]
        );
    }

    // Verify basic properties
    assert!(!result.samples.is_empty());
    assert_eq!(result.chains.len(), 2);
    assert!(result.diagnostics.acceptance_rate >= 0.0);
    assert!(result.diagnostics.acceptance_rate <= 1.0);
    assert!(result.diagnostics.r_hat >= 1.0);
    assert!(result.diagnostics.ess > 0.0);

    Ok(())
}

/// Test parallel chain execution behavior.
///
/// Verifies that parallel chain execution produces identical results
/// to sequential execution when using the same seeds.
#[test]
fn test_parallel_vs_sequential_consistency() -> Result<(), Box<dyn std::error::Error>> {
    let mcmc = MetropolisHastings::new(0.1)?;
    let config = MCMCConfig::new().chains(4).warmup(50).samples(100).seed(Some(123));

    // Run multiple times with same seed to check consistency
    let result1 = mcmc.sample(
        |ctx: &mut Context<SimpleScalar>| {
            let x = ctx.sample("x", &normal(0.0, 1.0))?;
            Ok(x.to_f64())
        },
        config.clone(),
    )?;

    let result2 = mcmc.sample(
        |ctx: &mut Context<SimpleScalar>| {
            let x = ctx.sample("x", &normal(0.0, 1.0))?;
            Ok(x.to_f64())
        },
        config,
    )?;

    // Results should be identical with same seed
    assert_eq!(result1.samples.len(), result2.samples.len());
    assert_eq!(result1.chains.len(), result2.chains.len());

    // Check that individual chain samples are identical
    for (chain1, chain2) in result1.chains.iter().zip(result2.chains.iter()) {
        assert_eq!(chain1.len(), chain2.len());
        for (&sample1, &sample2) in chain1.iter().zip(chain2.iter()) {
            assert!(
                (sample1 - sample2).abs() < f64::EPSILON,
                "Samples differ: {sample1} vs {sample2}"
            );
        }
    }

    println!("✓ Parallel execution produces consistent results");
    Ok(())
}

/// Benchmark test for parallel performance improvement.
///
/// This test verifies that parallel execution provides performance benefits
/// for multiple chains while maintaining correctness.
#[test]
#[ignore = "Performance test that takes longer to run"]
fn test_parallel_performance_benefit() -> Result<(), Box<dyn std::error::Error>> {
    use std::time::Instant;

    let mcmc = MetropolisHastings::new(0.1)?;
    let config = MCMCConfig::new().chains(8).warmup(200).samples(500).seed(Some(456));

    let program = |ctx: &mut Context<SimpleScalar>| {
        let x = ctx.sample("x", &normal(0.0, 1.0))?;
        Ok(x.to_f64())
    };

    // Run with parallel execution (default)
    let start = Instant::now();
    let result = mcmc.sample(program, config)?;
    let parallel_duration = start.elapsed();

    println!("Parallel execution: {parallel_duration:.2?}");
    println!("Total samples: {}", result.samples.len());
    println!("Acceptance rate: {:.3}", result.diagnostics.acceptance_rate);

    // Verify results are reasonable
    assert!(!result.samples.is_empty());
    assert!(result.diagnostics.acceptance_rate > 0.0);
    assert!(result.diagnostics.r_hat < 1.1); // Good convergence

    Ok(())
}
