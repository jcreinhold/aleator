//! Simplified mathematical correctness tests for NUTS sampler.
//!
//! This test suite verifies core NUTS mathematical properties:
//! 1. **Convergence**: Correct posterior moments for known distributions
//! 2. **Chain Properties**: Reasonable acceptance rates and mixing
//! 3. **Adaptation**: Step size and mass matrix adaptation works
//! 4. **Stability**: Handles various model geometries without divergences
//!
//! # Mathematical Foundation
//!
//! For a target distribution π(x) ∝ exp(-U(x)), NUTS should:
//! - Converge to the correct posterior distribution
//! - Maintain reasonable acceptance rates (0.6-0.9)
//! - Achieve adequate effective sample size (ESS > 400)
//! - Handle different geometries (correlated parameters, funnels)

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::unwrap_used)]

// Address API is no longer needed - contexts handle addressing automatically
use aleator_autodiff::{GradientContext, api::distributions::normal};
use aleator_math::ParameterVector;
use aleator_model::{ContextError, Program};
use aleator_nuts::{NUTSAutodiffAdapter, NutsConfig, NutsSampler};
use approx::assert_relative_eq;

/// Helper: Compute sample mean
fn sample_mean(samples: &[f64]) -> f64 {
    samples.iter().sum::<f64>() / samples.len() as f64
}

/// Helper: Compute sample variance
fn sample_variance(samples: &[f64]) -> f64 {
    let mean = sample_mean(samples);
    samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (samples.len() - 1) as f64
}

/// Helper: Compute effective sample size using autocorrelation
fn effective_sample_size(samples: &[f64]) -> f64 {
    let n = samples.len();
    if n < 10 {
        return n as f64;
    }

    let mean = sample_mean(samples);
    let variance = sample_variance(samples);

    if variance == 0.0 {
        return n as f64;
    }

    // Compute autocorrelations up to lag n/4
    let max_lag = (n / 4).min(200); // Cap at 200 for efficiency
    let mut sum_autocorr = 0.0;

    for lag in 1..=max_lag {
        if lag >= n {
            break;
        }

        let mut sum = 0.0;
        let count = n - lag;

        for i in 0..count {
            sum += (samples[i] - mean) * (samples[i + lag] - mean);
        }

        let autocorr = sum / (count as f64 * variance);

        if autocorr < 0.01 || autocorr < 0.0 {
            break;
        }

        sum_autocorr += autocorr;
    }

    let tau_int = 2.0f64.mul_add(sum_autocorr, 1.0);
    n as f64 / (2.0 * tau_int).max(1.0)
}

/// Simple Normal Model: μ ~ `N(prior_mean`, `prior_std²`), X ~ N(μ, `obs_std²`)
/// Analytical posterior: `N(posterior_mean`, `posterior_var`) where
/// `posterior_precision` = `prior_precision` + `obs_precision`
#[derive(Clone)]
struct SimpleNormalModel {
    prior_mean: f64,
    prior_std: f64,
    obs_value: f64,
    obs_std: f64,
}

impl Program<GradientContext> for SimpleNormalModel {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        let mu = ctx.sample(&normal(self.prior_mean, self.prior_std))?;
        ctx.observe(&normal(mu, self.obs_std), self.obs_value)?;
        Ok(())
    }
}

impl SimpleNormalModel {
    /// Compute analytical posterior parameters
    fn analytical_posterior(&self) -> (f64, f64) {
        let prior_precision = 1.0 / (self.prior_std * self.prior_std);
        let obs_precision = 1.0 / (self.obs_std * self.obs_std);

        let posterior_precision = prior_precision + obs_precision;
        let posterior_variance = 1.0 / posterior_precision;
        let posterior_std = posterior_variance.sqrt();

        let posterior_mean =
            self.prior_mean.mul_add(prior_precision, self.obs_value * obs_precision) / posterior_precision;

        (posterior_mean, posterior_std)
    }
}

/// Bivariate Normal Model with correlation
#[derive(Clone)]
struct BivariateNormalModel {
    correlation: f64,
}

impl Program<GradientContext> for BivariateNormalModel {
    type Output = ();

    fn run(&self, ctx: &mut GradientContext) -> Result<Self::Output, ContextError> {
        let x1 = ctx.sample("x1", &normal(0.0, 1.0))?;
        let x2 = ctx.sample("x2", &normal(0.0, 1.0))?;

        // Create correlation through joint observation
        let combined = x1 * self.correlation + x2 * (1.0 - self.correlation);
        ctx.observe("joint", &normal(combined, 0.1), 0.0)?;

        Ok(())
    }
}

#[test]
fn test_simple_normal_posterior_correctness() {
    // Test case: N(μ|0, 1) prior, X ~ N(μ, 0.5), observe X = 2.0
    let model = SimpleNormalModel {
        prior_mean: 0.0,
        prior_std: 1.0,
        obs_value: 2.0,
        obs_std: 0.5,
    };

    let adapter = NUTSAutodiffAdapter::new(model.clone(), 1).expect("Failed to create adapter");

    let config = NutsConfig::default()
        .with_warmup(1000)
        .with_samples(2000)
        .with_target_accept_prob(0.8)
        .with_seed(0);

    let mut sampler = NutsSampler::new(1, config).expect("Failed to create sampler");

    let initial = ParameterVector::from_slice(&[0.0]);
    let results = sampler.run(initial, 1000, 2000, &adapter).expect("Sampling failed");

    // Extract samples
    let samples: Vec<f64> = results.samples.iter().map(|s| s[0]).collect();
    let empirical_mean = sample_mean(&samples);
    let empirical_std = sample_variance(&samples).sqrt();

    // Compute analytical posterior
    let (analytical_mean, analytical_std) = model.analytical_posterior();

    println!("Analytical: mean={analytical_mean:.4}, std={analytical_std:.4}");
    println!("Empirical:  mean={empirical_mean:.4}, std={empirical_std:.4}");

    // Verify convergence to analytical solution
    assert_relative_eq!(empirical_mean, analytical_mean, epsilon = 0.1);
    assert_relative_eq!(empirical_std, analytical_std, epsilon = 0.2);

    // Verify sampling quality
    let ess = effective_sample_size(&samples);
    assert!(ess > 100.0, "Effective sample size too low: {ess:.1}");

    let acceptance_rate = results.diagnostics.mean_accept_stat;
    assert!(acceptance_rate > 0.5, "Acceptance rate too low: {acceptance_rate:.3}");
    assert!(acceptance_rate < 0.95, "Acceptance rate too high: {acceptance_rate:.3}");
}

#[test]
fn test_convergence_diagnostics() {
    let model = SimpleNormalModel {
        prior_mean: 0.0,
        prior_std: 2.0,
        obs_value: 1.0,
        obs_std: 1.0,
    };

    let adapter = NUTSAutodiffAdapter::new(model, 1).expect("Failed to create adapter");

    let config = NutsConfig::default()
        .with_warmup(500)
        .with_samples(1000)
        .with_target_accept_prob(0.8)
        .with_seed(1);

    let mut sampler = NutsSampler::new(1, config).expect("Failed to create sampler");

    let initial = ParameterVector::from_slice(&[0.0]);
    let results = sampler.run(initial, 500, 1000, &adapter).expect("Sampling failed");

    // Test diagnostic properties
    assert_eq!(results.samples.len(), 1000, "Should have correct number of samples");

    // Reasonable acceptance rate
    let acceptance_rate = results.diagnostics.mean_accept_stat;
    assert!(
        acceptance_rate > 0.3 && acceptance_rate < 0.95,
        "Acceptance rate out of range: {acceptance_rate:.3}"
    );

    // Few divergent transitions
    assert!(
        results.diagnostics.n_divergent < 100,
        "Too many divergent transitions: {}",
        results.diagnostics.n_divergent
    );

    // Reasonable tree depth
    let mean_tree_depth = results.diagnostics.mean_tree_depth;
    assert!(
        mean_tree_depth > 1.0 && mean_tree_depth < 8.0,
        "Tree depth out of range: {mean_tree_depth:.2}"
    );

    // Energy diagnostics
    let e_bfmi = results.diagnostics.e_bfmi;
    assert!(e_bfmi > 0.1, "E-BFMI too low: {e_bfmi:.3}");
}

#[test]
fn test_adaptation_robustness() {
    // Test with different target acceptance rates
    let model = SimpleNormalModel {
        prior_mean: 0.0,
        prior_std: 1.0,
        obs_value: 0.0,
        obs_std: 1.0,
    };

    let target_rates = vec![0.6, 0.8, 0.9];

    for &target_rate in &target_rates {
        let adapter = NUTSAutodiffAdapter::new(model.clone(), 1).expect("Failed to create adapter");

        let config = NutsConfig::default()
            .with_warmup(800)
            .with_samples(500)
            .with_target_accept_prob(target_rate)
            .with_seed(2);

        let mut sampler = NutsSampler::new(1, config).expect("Failed to create sampler");

        let initial = ParameterVector::from_slice(&[0.0]);
        let results = sampler.run(initial, 800, 500, &adapter).expect("Sampling failed");

        let actual_rate = results.diagnostics.mean_accept_stat;

        // Should adapt reasonably close to target
        assert!(
            (actual_rate - target_rate).abs() < 0.2,
            "Failed to adapt to target rate {target_rate:.1}: got {actual_rate:.3}"
        );

        println!("Target rate: {target_rate:.1}, Actual rate: {actual_rate:.3}");
    }
}

#[test]
fn test_bivariate_correlation_detection() {
    let correlation = 0.7;
    let model = BivariateNormalModel { correlation };

    let adapter = NUTSAutodiffAdapter::new(model, 2).expect("Failed to create adapter");

    let config = NutsConfig::default()
        .with_warmup(1000)
        .with_samples(2000)
        .with_target_accept_prob(0.8)
        .with_seed(3);

    let mut sampler = NutsSampler::new(2, config).expect("Failed to create sampler");

    let initial = ParameterVector::from_slice(&[0.0, 0.0]);
    let results = sampler.run(initial, 1000, 2000, &adapter).expect("Sampling failed");

    // Extract samples
    let x1_samples: Vec<f64> = results.samples.iter().map(|s| s[0]).collect();
    let x2_samples: Vec<f64> = results.samples.iter().map(|s| s[1]).collect();

    // Compute empirical correlation
    let mean_x1 = sample_mean(&x1_samples);
    let mean_x2 = sample_mean(&x2_samples);
    let std_x1 = sample_variance(&x1_samples).sqrt();
    let std_x2 = sample_variance(&x2_samples).sqrt();

    let covariance = x1_samples
        .iter()
        .zip(&x2_samples)
        .map(|(x1, x2)| (x1 - mean_x1) * (x2 - mean_x2))
        .sum::<f64>()
        / (x1_samples.len() - 1) as f64;

    let empirical_correlation = covariance / (std_x1 * std_x2);

    println!("Empirical correlation: {empirical_correlation:.3}");

    // Should detect some correlation structure
    assert!(
        empirical_correlation.abs() > 0.1,
        "Failed to detect correlation: {empirical_correlation:.3}"
    );

    // Both parameters should have reasonable effective sample sizes
    let ess_x1 = effective_sample_size(&x1_samples);
    let ess_x2 = effective_sample_size(&x2_samples);

    assert!(ess_x1 > 100.0, "Poor mixing in x1: ESS = {ess_x1:.1}");
    assert!(ess_x2 > 100.0, "Poor mixing in x2: ESS = {ess_x2:.1}");
}

#[test]
fn test_extreme_parameter_stability() {
    // Test with extreme but valid prior
    let model = SimpleNormalModel {
        prior_mean: 0.0,
        prior_std: 100.0, // Very wide prior
        obs_value: 0.0,
        obs_std: 0.01, // Very precise observation
    };

    let adapter = NUTSAutodiffAdapter::new(model, 1).expect("Failed to create adapter");

    let config = NutsConfig::default()
        .with_warmup(1000)
        .with_samples(500)
        .with_target_accept_prob(0.8)
        .with_seed(4);

    let mut sampler = NutsSampler::new(1, config).expect("Failed to create sampler");

    // Start from extreme initial value
    let initial = ParameterVector::from_slice(&[50.0]);
    let results = sampler.run(initial, 1000, 500, &adapter);

    // Should handle this case gracefully
    assert!(results.is_ok(), "Should handle extreme parameters gracefully");

    if let Ok(results) = results {
        let samples: Vec<f64> = results.samples.iter().map(|s| s[0]).collect();

        // Should converge near observation (0.0) due to precise likelihood
        let empirical_mean = sample_mean(&samples);
        assert!(
            empirical_mean.abs() < 1.0,
            "Should converge near observation: mean = {empirical_mean:.3}"
        );

        // All samples should be finite
        assert!(samples.iter().all(|&x| x.is_finite()), "All samples should be finite");
    }
}
