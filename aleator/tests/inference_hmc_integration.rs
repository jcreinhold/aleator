//! Integration tests for Hamiltonian Monte Carlo implementation.

#[cfg(feature = "burn-backend")]
use aleator::inference::MCMCConfig;
#[cfg(feature = "burn-backend")]
use aleator::inference::mcmc::hmc::HMCConfig;
#[cfg(feature = "burn-backend")]
use aleator::inference::mcmc::{MCMCSampler, hmc::HamiltonianMonteCarlo};
#[cfg(feature = "burn-backend")]
use aleator::{Context, beta, normal};
#[cfg(feature = "burn-backend")]
use aleator_core::backend::BurnBackend;
#[cfg(feature = "burn-backend")]
use aleator_core::backend::ComputationBackend;
#[cfg(feature = "burn-backend")]
use approx::{assert_abs_diff_eq, assert_relative_eq};
#[cfg(feature = "burn-backend")]
use burn_autodiff::Autodiff;
#[cfg(feature = "burn-backend")]
use burn_ndarray::NdArray;

#[cfg(feature = "burn-backend")]
type Backend = BurnBackend<Autodiff<NdArray>>;

#[cfg(feature = "burn-backend")]
#[test]
fn test_hmc_normal_distribution() {
    // Test HMC on a standard normal distribution
    let hmc = HamiltonianMonteCarlo::new(HMCConfig::new().step_size(0.3).num_leapfrog_steps(10)).unwrap();

    let config = MCMCConfig::new().chains(4).warmup(500).samples(1000).seed(Some(42));

    let result = hmc
        .sample(
            |ctx: &mut Context<Backend>| {
                let x = ctx.sample("x", &normal(0.0, 1.0))?;
                Ok(Backend::to_f64(&x))
            },
            config,
        )
        .unwrap();

    // Check convergence
    assert!(
        result.diagnostics.r_hat < 1.01,
        "R-hat = {} indicates poor convergence",
        result.diagnostics.r_hat
    );
    assert!(
        result.diagnostics.ess > 400.0,
        "ESS = {} is too low",
        result.diagnostics.ess
    );

    // Check mean and variance
    let mean: f64 = result.samples.iter().sum::<f64>() / result.samples.len() as f64;
    let variance: f64 =
        result.samples.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / (result.samples.len() - 1) as f64;

    // With HMC the mean might be slightly off with limited samples
    assert_abs_diff_eq!(mean, 0.0, epsilon = 0.1);
    assert_relative_eq!(variance, 1.0, epsilon = 0.1);
}

#[cfg(feature = "burn-backend")]
#[test]
#[ignore = "HMC on constrained parameters requires transformation support"]
fn test_hmc_posterior_inference() {
    // Test HMC on a Beta-Bernoulli model
    let hmc = HamiltonianMonteCarlo::new(HMCConfig::new().step_size(0.1).num_leapfrog_steps(5)).unwrap();

    let config = MCMCConfig::new().chains(2).warmup(200).samples(500).seed(Some(123));

    let result = hmc
        .sample(
            |ctx: &mut Context<Backend>| {
                let p = ctx.sample("p", &beta(1.0, 1.0))?; // Uniform prior
                let p_f64 = Backend::to_f64(&p);

                // Observe 7 heads out of 10 flips
                ctx.observe("flip_1", &aleator::bernoulli(p_f64), 1.0)?;
                ctx.observe("flip_2", &aleator::bernoulli(p_f64), 1.0)?;
                ctx.observe("flip_3", &aleator::bernoulli(p_f64), 1.0)?;
                ctx.observe("flip_4", &aleator::bernoulli(p_f64), 0.0)?;
                ctx.observe("flip_5", &aleator::bernoulli(p_f64), 1.0)?;
                ctx.observe("flip_6", &aleator::bernoulli(p_f64), 1.0)?;
                ctx.observe("flip_7", &aleator::bernoulli(p_f64), 0.0)?;
                ctx.observe("flip_8", &aleator::bernoulli(p_f64), 1.0)?;
                ctx.observe("flip_9", &aleator::bernoulli(p_f64), 0.0)?;
                ctx.observe("flip_10", &aleator::bernoulli(p_f64), 1.0)?;

                Ok(p_f64)
            },
            config,
        )
        .unwrap();

    // Posterior should be Beta(8, 4) with mean 8/12 = 0.667
    let posterior_mean: f64 = result.samples.iter().sum::<f64>() / result.samples.len() as f64;
    assert_abs_diff_eq!(posterior_mean, 8.0 / 12.0, epsilon = 0.05);

    // Check convergence
    assert!(result.diagnostics.is_converged(), "HMC did not converge");
}

#[cfg(feature = "burn-backend")]
#[test]
#[ignore = "HMC on constrained parameters requires transformation support"]
fn test_hmc_multimodal_rejection() {
    // Test that HMC properly rejects invalid proposals
    let hmc = HamiltonianMonteCarlo::new(
        HMCConfig::new()
            .step_size(2.0) // Large step size to force rejections
            .num_leapfrog_steps(1),
    )
    .unwrap();

    let config = MCMCConfig::new().chains(1).warmup(50).samples(100).seed(Some(999));

    let result = hmc
        .sample(
            |ctx: &mut Context<Backend>| {
                let x = ctx.sample("x", &beta(0.5, 0.5))?; // U-shaped distribution
                Ok(Backend::to_f64(&x))
            },
            config,
        )
        .unwrap();

    // With large step size, acceptance rate should be lower
    assert!(
        result.diagnostics.acceptance_rate < 0.8,
        "Acceptance rate {} is too high for large step size",
        result.diagnostics.acceptance_rate
    );
}

#[cfg(feature = "burn-backend")]
#[test]
fn test_hmc_deterministic_seeding() {
    // Test that HMC produces reproducible results with fixed seed
    let hmc = HamiltonianMonteCarlo::new(HMCConfig::default()).unwrap();

    let config = MCMCConfig::new().chains(2).warmup(100).samples(200).seed(Some(42));

    let program = |ctx: &mut Context<Backend>| {
        let mu = ctx.sample("mu", &normal(0.0, 10.0))?;
        let mu_f64 = Backend::to_f64(&mu);
        ctx.observe("obs", &normal(mu_f64, 1.0), 3.5)?;
        Ok(mu_f64)
    };

    let result1 = hmc.sample(program, config.clone()).unwrap();
    let result2 = hmc.sample(program, config).unwrap();

    // Results should be identical with same seed
    assert_eq!(result1.samples.len(), result2.samples.len());
    for (s1, s2) in result1.samples.iter().zip(result2.samples.iter()) {
        assert!((s1 - s2).abs() < f64::EPSILON);
    }
}

#[cfg(feature = "burn-backend")]
#[test]
fn test_hmc_step_size_impact() {
    // Test that step size affects performance metrics appropriately
    let small_step = HamiltonianMonteCarlo::new(HMCConfig::new().step_size(0.01).num_leapfrog_steps(100)).unwrap();

    let large_step = HamiltonianMonteCarlo::new(HMCConfig::new().step_size(1.0).num_leapfrog_steps(10)).unwrap();

    let config = MCMCConfig::new().chains(1).warmup(100).samples(200).seed(Some(12345));

    let program = |ctx: &mut Context<Backend>| {
        let x = ctx.sample("x", &normal(0.0, 1.0))?;
        Ok(Backend::to_f64(&x))
    };

    let small_result = small_step.sample(program, config.clone()).unwrap();
    let large_result = large_step.sample(program, config).unwrap();

    // Small step size should have higher acceptance rate
    assert!(
        small_result.diagnostics.acceptance_rate > large_result.diagnostics.acceptance_rate,
        "Small step acceptance {} should be > large step acceptance {}",
        small_result.diagnostics.acceptance_rate,
        large_result.diagnostics.acceptance_rate
    );
}
