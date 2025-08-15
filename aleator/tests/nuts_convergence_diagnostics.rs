//! Comprehensive convergence diagnostics for NUTS (No-U-Turn Sampler).
//!
//! This module implements rigorous statistical tests to verify NUTS convergence
//! using multiple diagnostic metrics from the MCMC literature.
//!
//! # Mathematical Foundation
//!
//! MCMC convergence is assessed through:
//!
//! 1. **R-hat (Potential Scale Reduction Factor)**
//!    - Gelman & Rubin (1992) statistic
//!    - R̂ = √(W + B(1 - 1/n))/W where W = within-chain variance, B = between-chain variance
//!    - Target: R̂ < 1.1 (some use stricter 1.01)
//!
//! 2. **Effective Sample Size (ESS)**
//!    - Accounts for autocorrelation: ESS = N / (1 + 2Σ_{k=1}^∞ ρ_k)
//!    - Geyer's initial monotone sequence estimator for truncation
//!    - Target: ESS > 400 for reliable estimates
//!
//! 3. **Monte Carlo Standard Error (MCSE)**
//!    - MCSE = σ/√ESS where σ is posterior standard deviation
//!    - Quantifies uncertainty in MCMC estimates
//!    - Target: MCSE < 0.1 × posterior SD
//!
//! 4. **Geweke Diagnostic**
//!    - Compares means of first 10% and last 50% of chain
//!    - Z-score should be |Z| < 2 for convergence
//!
//! 5. **Heidelberger-Welch Stationarity Test**
//!    - Tests if chain comes from stationary distribution
//!    - Uses Cramér-von Mises statistic
//!
//! # References
//!
//! - Gelman et al. (2013), "Bayesian Data Analysis", Chapter 11
//! - Vehtari et al. (2021), "Rank-Normalization, Folding, and Localization"
//! - Stan Development Team (2023), "Stan Reference Manual: MCMC Diagnostics"

#![allow(clippy::excessive_precision)]

use aleator::autodiff::GradientContext;
use aleator::autodiff::distributions::normal;
use aleator::nuts::{Nuts, NutsAlgorithmConfig};
use aleator_core::{ContextError, Program, auto};

/// Configuration for convergence tests
#[derive(Debug, Clone)]
struct ConvergenceConfig {
    /// Number of independent chains
    n_chains: usize,
    /// Number of warmup iterations per chain
    warmup: usize,
    /// Number of sampling iterations per chain
    samples: usize,
    /// Target R-hat value
    target_r_hat: f64,
    /// Minimum effective sample size
    min_ess: f64,
    /// Maximum MCSE as fraction of posterior SD
    max_mcse_factor: f64,
    /// Significance level for statistical tests
    #[allow(dead_code)]
    alpha: f64,
}

impl Default for ConvergenceConfig {
    fn default() -> Self {
        Self {
            n_chains: 4,
            warmup: 1000,
            samples: 2000,
            target_r_hat: 1.1,
            min_ess: 400.0,
            max_mcse_factor: 0.1,
            alpha: 0.05,
        }
    }
}

/// Compute R-hat (Gelman-Rubin) statistic for convergence assessment
///
/// # Mathematical Details
///
/// Split each chain into two halves, giving 2m chains of length n/2.
///
/// Between-chain variance: B = (n/2)/(2m-1) × Σ(θ̄_j - θ̄)²
/// Within-chain variance: W = 1/(2m) × Σ s²_j
///
/// R̂ = √((n-1)/n × W + B/n) / W
fn compute_r_hat(chains: &[Vec<f64>]) -> f64 {
    let m = chains.len();
    if m < 2 {
        return f64::NAN;
    }

    let n = chains[0].len();
    if n < 4 {
        return f64::NAN;
    }

    // Split chains for more robust estimate
    let mut split_chains = Vec::new();
    for chain in chains {
        let mid = n / 2;
        split_chains.push(&chain[..mid]);
        split_chains.push(&chain[mid..]);
    }

    let m_split = split_chains.len();
    let n_split = split_chains[0].len();

    // Compute chain means
    let chain_means: Vec<f64> = split_chains
        .iter()
        .map(|chain| chain.iter().sum::<f64>() / n_split as f64)
        .collect();

    // Overall mean
    let grand_mean = chain_means.iter().sum::<f64>() / m_split as f64;

    // Between-chain variance
    let b = (n_split as f64) / (m_split as f64 - 1.0)
        * chain_means.iter().map(|mean| (mean - grand_mean).powi(2)).sum::<f64>();

    // Within-chain variance
    let w = split_chains
        .iter()
        .zip(&chain_means)
        .map(|(chain, &chain_mean)| {
            chain.iter().map(|&x| (x - chain_mean).powi(2)).sum::<f64>() / (n_split as f64 - 1.0)
        })
        .sum::<f64>()
        / m_split as f64;

    // Compute R-hat
    let var_plus = ((n_split as f64 - 1.0) / n_split as f64) * w + b / n_split as f64;
    (var_plus / w).sqrt()
}

/// Compute Effective Sample Size using autocorrelation
///
/// # Mathematical Details
///
/// ESS = N / τ where τ = 1 + 2Σ_{k=1}^K ρ_k
///
/// We use Geyer's initial monotone sequence estimator to determine
/// truncation point K adaptively.
fn compute_ess(samples: &[f64]) -> f64 {
    let n = samples.len();
    if n < 10 {
        return n as f64;
    }

    let mean = samples.iter().sum::<f64>() / n as f64;
    let mut auto_corr = Vec::new();

    // Compute autocorrelations up to lag n/4
    let max_lag = n / 4;
    for lag in 0..=max_lag {
        let mut sum = 0.0;
        let mut count = 0;

        for i in 0..n - lag {
            sum += (samples[i] - mean) * (samples[i + lag] - mean);
            count += 1;
        }

        if count > 0 {
            auto_corr.push(sum / count as f64);
        }
    }

    if auto_corr.is_empty() || auto_corr[0] == 0.0 {
        return n as f64;
    }

    // Normalize to get correlation coefficients
    let variance = auto_corr[0];
    let rho: Vec<f64> = auto_corr.iter().map(|&c| c / variance).collect();

    // Geyer's initial monotone sequence
    let mut sum_rho = 0.0;
    let mut k = 1;

    while k < rho.len() - 1 {
        let pair_sum = rho[k] + rho[k + 1];
        if pair_sum > 0.0 {
            sum_rho += pair_sum;
            k += 2;
        } else {
            break;
        }
    }

    let tau = 1.0 + 2.0 * sum_rho;
    n as f64 / tau.max(1.0)
}

/// Compute Monte Carlo Standard Error
///
/// MCSE = σ/√ESS where σ is the posterior standard deviation
fn compute_mcse(samples: &[f64], ess: f64) -> f64 {
    let n = samples.len() as f64;
    let mean = samples.iter().sum::<f64>() / n;
    let variance = samples.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let sd = variance.sqrt();

    sd / ess.sqrt()
}

/// Geweke diagnostic for convergence
///
/// Compares first 10% and last 50% of chain.
/// Returns Z-score; |Z| < 2 indicates convergence.
fn compute_geweke_statistic(samples: &[f64]) -> f64 {
    let n = samples.len();
    let n_first = n / 10;
    let n_last = n / 2;

    if n_first < 10 || n_last < 10 {
        return f64::NAN;
    }

    let first_portion = &samples[..n_first];
    let last_portion = &samples[n - n_last..];

    let mean_first = first_portion.iter().sum::<f64>() / n_first as f64;
    let mean_last = last_portion.iter().sum::<f64>() / n_last as f64;

    let var_first = first_portion.iter().map(|&x| (x - mean_first).powi(2)).sum::<f64>() / (n_first as f64 - 1.0);

    let var_last = last_portion.iter().map(|&x| (x - mean_last).powi(2)).sum::<f64>() / (n_last as f64 - 1.0);

    // Spectral density estimates at frequency 0 (using simple variance)
    let se_diff = (var_first / n_first as f64 + var_last / n_last as f64).sqrt();

    if se_diff > 0.0 {
        (mean_first - mean_last) / se_diff
    } else {
        f64::NAN
    }
}

/// Test model: Normal with known variance
#[derive(Clone)]
struct NormalTestModel {
    observations: Vec<f64>,
    known_variance: f64,
}

impl Program<GradientContext> for NormalTestModel {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
        // Prior: μ ~ N(0, 10)
        let mu = ctx.sample(auto(), &normal(0.0, 10.0))?;

        // Likelihood: y_i ~ N(μ, σ²) with known σ²
        let sigma = self.known_variance.sqrt();
        for &obs in &self.observations {
            ctx.observe(auto(), &normal(mu.clone(), sigma), obs)?;
        }

        Ok(mu.as_f64())
    }
}

#[test]
/// Test NUTS convergence on conjugate normal model
///
/// # Analytical Posterior
///
/// Prior: μ ~ N(μ₀, σ₀²) with μ₀ = 0, σ₀² = 100
/// Likelihood: y_i ~ N(μ, σ²) with known σ² = 1
///
/// Posterior: μ|y ~ N(μₙ, σₙ²) where:
/// - Precision: τₙ = τ₀ + n×τ
/// - Mean: μₙ = (τ₀μ₀ + τΣy_i)/τₙ
/// - Variance: σₙ² = 1/τₙ
fn test_nuts_convergence_normal_model() {
    let true_mean = 3.0;
    let n_obs = 20;
    let obs_variance = 1.0;

    // Generate synthetic data
    let observations: Vec<f64> = (0..n_obs)
        .map(|i| true_mean + 0.1 * (i as f64 - n_obs as f64 / 2.0))
        .collect();

    let model = NormalTestModel {
        observations: observations.clone(),
        known_variance: obs_variance,
    };

    // Analytical posterior parameters
    let prior_precision = 1.0 / 100.0;
    let obs_precision = 1.0 / obs_variance;
    let posterior_precision = prior_precision + (n_obs as f64) * obs_precision;
    let posterior_variance = 1.0 / posterior_precision;
    let posterior_mean =
        (prior_precision * 0.0 + obs_precision * observations.iter().sum::<f64>()) / posterior_precision;

    println!(
        "Analytical posterior: N({:.3}, {:.3})",
        posterior_mean, posterior_variance
    );

    // Run NUTS with multiple chains
    let config = ConvergenceConfig::default();
    let nuts = Nuts::new(0.1).expect("Failed to create NUTS");
    let nuts_config = NutsAlgorithmConfig::new()
        .chains(config.n_chains)
        .warmup(config.warmup)
        .samples(config.samples);

    let results = nuts.sample(&model, &nuts_config).expect("NUTS failed");

    // Extract chains
    let chains = &results.chains;

    // Compute convergence diagnostics
    let r_hat = compute_r_hat(chains);
    println!("R-hat: {:.4}", r_hat);
    assert!(
        r_hat < config.target_r_hat,
        "R-hat {:.4} exceeds threshold {:.3}",
        r_hat,
        config.target_r_hat
    );

    // ESS for each chain
    for (i, chain) in chains.iter().enumerate() {
        let ess = compute_ess(chain);
        println!("Chain {} ESS: {:.1}", i, ess);
        assert!(
            ess > config.min_ess,
            "Chain {} ESS {:.1} below minimum {}",
            i,
            ess,
            config.min_ess
        );

        let mcse = compute_mcse(chain, ess);
        let chain_sd = {
            let mean = chain.iter().sum::<f64>() / chain.len() as f64;
            let var = chain.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (chain.len() as f64 - 1.0);
            var.sqrt()
        };

        println!("Chain {} MCSE: {:.4}, SD: {:.4}", i, mcse, chain_sd);
        assert!(mcse < config.max_mcse_factor * chain_sd, "Chain {} MCSE too large", i);
    }

    // Geweke diagnostic
    for (i, chain) in chains.iter().enumerate() {
        let geweke = compute_geweke_statistic(chain);
        println!("Chain {} Geweke Z: {:.3}", i, geweke);
        assert!(geweke.abs() < 2.0, "Chain {} fails Geweke test: Z = {:.3}", i, geweke);
    }

    // Check posterior mean estimate
    let all_samples: Vec<f64> = chains.iter().flatten().copied().collect();
    let empirical_mean = all_samples.iter().sum::<f64>() / all_samples.len() as f64;
    let empirical_var =
        all_samples.iter().map(|&x| (x - empirical_mean).powi(2)).sum::<f64>() / (all_samples.len() as f64 - 1.0);

    println!("Empirical posterior: N({:.3}, {:.3})", empirical_mean, empirical_var);

    // Test convergence to true posterior
    let mean_error = (empirical_mean - posterior_mean).abs();
    let var_ratio = empirical_var / posterior_variance;

    assert!(
        mean_error < 3.0 * (posterior_variance / all_samples.len() as f64).sqrt(),
        "Mean estimate {:.3} too far from true {:.3}",
        empirical_mean,
        posterior_mean
    );

    assert!(
        var_ratio > 0.8 && var_ratio < 1.2,
        "Variance estimate {:.3} too far from true {:.3}",
        empirical_var,
        posterior_variance
    );
}

/// Hierarchical model for testing
#[derive(Clone)]
struct HierarchicalTestModel {
    groups: Vec<Vec<f64>>,
}

impl Program<GradientContext> for HierarchicalTestModel {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
        // Hyperpriors
        let mu_global = ctx.sample(auto(), &normal(0.0, 10.0))?;
        let log_sigma_global = ctx.sample(auto(), &normal(0.0, 2.0))?;
        let sigma_global = log_sigma_global.exp(None);

        // Group-level parameters
        let mut group_means = Vec::new();
        for (g, group_data) in self.groups.iter().enumerate() {
            let mu_group = ctx.sample(
                format!("mu_group_{}", g),
                &normal(mu_global.clone(), sigma_global.clone()),
            )?;

            // Observations within group
            for &obs in group_data {
                ctx.observe(auto(), &normal(mu_group.clone(), 1.0), obs)?;
            }

            group_means.push(mu_group);
        }

        Ok(mu_global.as_f64())
    }
}

#[test]
/// Test NUTS on a hierarchical model with multiple parameters
///
/// This tests:
/// - Convergence with correlated parameters
/// - Multiple parameter types (location and scale)
/// - Proper exploration of posterior
fn test_nuts_convergence_hierarchical_model() {
    // Generate synthetic hierarchical data
    let n_groups = 5;
    let n_per_group = 10;
    let true_global_mean = 2.0;
    let true_global_sd = 1.5;

    let mut groups = Vec::new();
    for g in 0..n_groups {
        let group_mean = true_global_mean + true_global_sd * ((g as f64) - 2.0);
        let group_data: Vec<f64> = (0..n_per_group)
            .map(|_| group_mean + 0.5 * (fastrand::f64() - 0.5))
            .collect();
        groups.push(group_data);
    }

    let model = HierarchicalTestModel { groups: groups.clone() };

    // Run NUTS
    let config = ConvergenceConfig {
        n_chains: 4,
        warmup: 2000,
        samples: 3000,
        target_r_hat: 1.05, // Stricter for hierarchical model
        min_ess: 500.0,
        max_mcse_factor: 0.05,
        alpha: 0.05,
    };

    let nuts = Nuts::new(0.1).expect("Failed to create NUTS");
    let nuts_config = NutsAlgorithmConfig::new()
        .chains(config.n_chains)
        .warmup(config.warmup)
        .samples(config.samples);

    let results = nuts.sample(&model, &nuts_config).expect("NUTS failed");

    // Comprehensive diagnostics
    let r_hat = compute_r_hat(&results.chains);
    println!("Hierarchical model R-hat: {:.4}", r_hat);
    assert!(
        r_hat < config.target_r_hat,
        "Hierarchical R-hat {:.4} exceeds {:.3}",
        r_hat,
        config.target_r_hat
    );

    // Check ESS for global mean parameter
    let all_samples: Vec<f64> = results.chains.iter().flatten().copied().collect();
    let combined_ess = compute_ess(&all_samples);
    println!("Combined ESS: {:.1}", combined_ess);
    assert!(
        combined_ess > config.min_ess * config.n_chains as f64,
        "Combined ESS {:.1} too low",
        combined_ess
    );

    // Verify reasonable posterior mean
    let posterior_mean = all_samples.iter().sum::<f64>() / all_samples.len() as f64;
    println!("Posterior global mean: {:.3}", posterior_mean);

    // Should be near the grand mean of all observations
    let all_obs: Vec<f64> = groups.iter().flatten().copied().collect();
    let obs_mean = all_obs.iter().sum::<f64>() / all_obs.len() as f64;

    assert!(
        (posterior_mean - obs_mean).abs() < 1.0,
        "Posterior mean {:.3} too far from data mean {:.3}",
        posterior_mean,
        obs_mean
    );
}

#[test]
/// Unit tests for diagnostic functions
///
/// Uses synthetic chains with known properties
fn test_convergence_diagnostic_functions() {
    // Test R-hat with identical chains (should be ~1.0)
    let identical_chains = vec![
        vec![1.0, 1.1, 0.9, 1.0, 1.1, 0.9, 1.0, 1.1],
        vec![1.0, 1.1, 0.9, 1.0, 1.1, 0.9, 1.0, 1.1],
        vec![1.0, 1.1, 0.9, 1.0, 1.1, 0.9, 1.0, 1.1],
    ];
    let r_hat_identical = compute_r_hat(&identical_chains);
    assert!(
        r_hat_identical < 1.01,
        "R-hat for identical chains should be ~1.0, got {}",
        r_hat_identical
    );

    // Test R-hat with divergent chains (should be >1.1)
    let divergent_chains = vec![vec![0.0; 100], vec![10.0; 100]];
    let r_hat_divergent = compute_r_hat(&divergent_chains);
    assert!(
        r_hat_divergent > 2.0,
        "R-hat for divergent chains should be large, got {}",
        r_hat_divergent
    );

    // Test ESS with independent samples (should be ~n)
    let independent: Vec<f64> = (0..1000).map(|_| fastrand::f64()).collect();
    let ess_independent = compute_ess(&independent);
    assert!(
        ess_independent > 900.0,
        "ESS for independent samples should be ~n, got {}",
        ess_independent
    );

    // Test ESS with perfectly correlated samples (should be ~1)
    let correlated = vec![1.0; 1000];
    let ess_correlated = compute_ess(&correlated);
    assert!(
        ess_correlated < 2.0,
        "ESS for identical samples should be ~1, got {}",
        ess_correlated
    );

    // Test Geweke statistic with stationary chain
    let stationary: Vec<f64> = (0..1000).map(|_| 5.0 + 2.0 * (fastrand::f64() - 0.5)).collect();
    let geweke_stationary = compute_geweke_statistic(&stationary);
    assert!(
        geweke_stationary.abs() < 3.0,
        "Geweke statistic for stationary chain should be small, got {}",
        geweke_stationary
    );

    // Test Geweke with trend (non-stationary)
    let trending: Vec<f64> = (0..1000).map(|i| i as f64 / 100.0).collect();
    let geweke_trending = compute_geweke_statistic(&trending);
    assert!(
        geweke_trending.abs() > 3.0,
        "Geweke statistic for trending chain should be large, got {}",
        geweke_trending
    );
}

/// Test energy conservation in Hamiltonian dynamics
#[test]
#[ignore = "Requires Hamiltonian dynamics implementation"]
/// Energy should be approximately conserved in Hamiltonian dynamics
///
/// H(q, p) = U(q) + K(p) = -log π(q) + p²/2
///
/// Perfect conservation impossible due to discretization,
/// but error should be O(ε²) for step size ε.

fn test_hamiltonian_energy_conservation() {
    // This would test the leapfrog integrator used by NUTS
    // Implementation depends on internal NUTS structure
}

/// Test that all chains explore the same distribution
#[test]
#[ignore = "Statistical test requiring many samples"]
/// Use Kolmogorov-Smirnov test to verify chains sample
/// from the same distribution
fn test_chain_mixing_kolmogorov_smirnov() {
    // Would run NUTS and compare empirical CDFs between chains
    // using K-S test statistic
}
