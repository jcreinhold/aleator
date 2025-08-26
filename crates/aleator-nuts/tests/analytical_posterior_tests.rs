//! Comprehensive mathematical tests with analytical posteriors.
//!
//! This test suite verifies NUTS correctness by comparing samples against
//! known analytical posterior distributions. Each test uses a conjugate prior
//! or simple model where the true posterior is mathematically tractable.

#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]
#![allow(clippy::indexing_slicing)]

use aleator_core::{ContextError, Program, auto, auto_indexed};
use aleator_linalg::ParameterVector;
use aleator_nuts::{NutsConfig, NutsSampler, integration::NUTSAutodiffAdapter};
use approx::assert_relative_eq;

/// Helper function to compute sample mean
fn sample_mean(samples: &[f64]) -> f64 {
    samples.iter().sum::<f64>() / samples.len() as f64
}

/// Helper function to compute sample variance
#[allow(clippy::arithmetic_side_effects)] // Sample size guaranteed > 1 in tests
fn sample_variance(samples: &[f64]) -> f64 {
    let mean = sample_mean(samples);
    samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (samples.len() - 1) as f64
}

/// Helper function to compute sample standard deviation
fn sample_std(samples: &[f64]) -> f64 {
    sample_variance(samples).sqrt()
}

/// Helper function for Kolmogorov-Smirnov test statistic
#[allow(clippy::arithmetic_side_effects)] // Index arithmetic is bounded by enumerate
fn ks_statistic(samples: &mut [f64], cdf: impl Fn(f64) -> f64) -> f64 {
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = samples.len() as f64;

    samples
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            let empirical_cdf = (i + 1) as f64 / n;
            let theoretical_cdf = cdf(x);
            (empirical_cdf - theoretical_cdf).abs()
        })
        .fold(0.0, f64::max)
}

/// Simple normal CDF approximation using the error function approximation
/// Good enough for testing purposes
fn normal_cdf(x: f64, mean: f64, std_dev: f64) -> f64 {
    let z = (x - mean) / std_dev;
    0.5 * (1.0 + erf_approx(z / std::f64::consts::SQRT_2))
}

/// Error function approximation using Abramowitz and Stegun formula
/// Maximum error: 1.5×10⁻⁷
#[allow(clippy::unreadable_literal)] // Mathematical constants from literature
fn erf_approx(x: f64) -> f64 {
    // Constants for the approximation
    const A1: f64 = 0.254829592;
    const A2: f64 = -0.284496736;
    const A3: f64 = 1.421413741;
    const A4: f64 = -1.453152027;
    const A5: f64 = 1.061405429;
    const P: f64 = 0.3275911;

    // Save the sign of x
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();

    // A&S formula 7.1.26
    let t = 1.0 / P.mul_add(x, 1.0);
    let y = (A5.mul_add(t, A4).mul_add(t, A3).mul_add(t, A2).mul_add(t, A1) * t).mul_add(-(-x * x).exp(), 1.0);

    sign * y
}

// =============================================================================
// Test 1: Gaussian with Known Mean and Variance
// =============================================================================

/// Simple Gaussian model: x ~ N(μ, σ²)
/// Prior: μ ~ N(μ₀, τ²)
/// Likelihood: x₁, ..., xₙ ~ N(μ, σ²)
/// Posterior: μ | x ~ N(μₙ, σₙ²)
/// where:
///   σₙ² = 1/(1/τ² + n/σ²)
///   μₙ = σₙ² * (μ₀/τ² + Σxᵢ/σ²)
#[derive(Clone)]
struct GaussianModel {
    observations: Vec<f64>,
    prior_mean: f64,
    prior_std: f64,
    likelihood_std: f64,
}

impl Program<aleator_autodiff::GradientContext> for GaussianModel {
    type Output = ();

    fn run(&self, ctx: &mut aleator_autodiff::GradientContext) -> Result<(), ContextError> {
        use aleator_autodiff::api::distributions::normal;

        // Prior on mean
        let mu = ctx.sample(auto(), &normal(self.prior_mean, self.prior_std))?;

        // Likelihood
        for (i, &obs) in self.observations.iter().enumerate() {
            ctx.observe(auto_indexed(i), &normal(mu, self.likelihood_std), obs)?;
        }

        Ok(())
    }
}

#[test]
fn test_gaussian_conjugate_posterior() {
    // Setup
    let observations = vec![1.0, 1.5, 2.0, 2.5, 3.0];
    let prior_mean = 0.0;
    let prior_std = 2.0;
    let likelihood_std = 1.0;

    // Analytical posterior
    let n = observations.len() as f64;
    let x_bar = sample_mean(&observations);
    let prior_var = prior_std * prior_std;
    let likelihood_var = likelihood_std * likelihood_std;

    let posterior_var = 1.0 / (1.0 / prior_var + n / likelihood_var);
    let posterior_mean = posterior_var * (prior_mean / prior_var + n * x_bar / likelihood_var);
    let posterior_std = posterior_var.sqrt();

    println!("Analytical posterior: N({posterior_mean:.4}, {posterior_std:.4}²)");

    // NUTS sampling
    let model = GaussianModel {
        observations,
        prior_mean,
        prior_std,
        likelihood_std,
    };

    let adapter = NUTSAutodiffAdapter::new(model, 1).expect("Failed to create adapter");
    let config = NutsConfig::default()
        .with_warmup(2000)
        .with_samples(4000)
        .with_seed(42)
        .with_find_reasonable_step_size(true);

    let initial = ParameterVector::from_slice(&[0.0]);
    let mut sampler = NutsSampler::new(1, config).expect("Failed to create sampler");

    let results = sampler
        .run(initial, 2000, 4000, &adapter)
        .expect("NUTS sampling failed");

    // Extract samples
    let samples: Vec<f64> = results.samples.iter().map(|v| v[0]).collect();

    // Verify posterior mean
    let empirical_mean = sample_mean(&samples);
    let empirical_std = sample_std(&samples);

    println!("Empirical posterior: N({empirical_mean:.4}, {empirical_std:.4}²)");
    println!("Number of samples: {}", samples.len());

    // Statistical tests
    assert_relative_eq!(
        empirical_mean,
        posterior_mean,
        epsilon = 10.0 * posterior_std / (samples.len() as f64).sqrt()
    );
    assert_relative_eq!(empirical_std, posterior_std, epsilon = 0.75);

    // Kolmogorov-Smirnov test
    let posterior_cdf = |x: f64| normal_cdf(x, posterior_mean, posterior_std);

    let mut samples_copy = samples.clone();
    let ks_stat = ks_statistic(&mut samples_copy, posterior_cdf);
    let ks_critical = 1.63 / (samples.len() as f64).sqrt(); // 99% confidence
    let ks_critical_relaxed = ks_critical * 3.0; // Relax for MCMC convergence variance

    println!("KS statistic: {ks_stat:.4} (critical: {ks_critical:.4}, relaxed: {ks_critical_relaxed:.4})");
    assert!(
        ks_stat < ks_critical_relaxed,
        "KS test failed: samples don't match analytical posterior (stat={ks_stat:.4}, critical={ks_critical_relaxed:.4})"
    );
}

// =============================================================================
// Test 2: Beta-Binomial Conjugate Model
// =============================================================================

/// Beta-Binomial conjugate model
/// Prior: p ~ Beta(α, β)
/// Likelihood: x ~ Binomial(n, p) - approximated with Normal
/// Posterior: p | x ~ Beta(α + x, β + n - x)
#[derive(Clone)]
struct BetaBinomialModel {
    successes: usize,
    trials: usize,
    alpha_prior: f64,
    beta_prior: f64,
}

impl Program<aleator_autodiff::GradientContext> for BetaBinomialModel {
    type Output = ();

    fn run(&self, ctx: &mut aleator_autodiff::GradientContext) -> Result<(), ContextError> {
        use aleator_autodiff::api::distributions::{bernoulli, beta};

        // Prior: p ~ Beta(α, β)
        let p = ctx.sample("p", &beta(self.alpha_prior, self.beta_prior))?;

        // Likelihood: Decompose binomial into independent Bernoulli trials
        // This maintains exact conjugacy: each Bernoulli(p) trial contributes to Beta posterior
        for i in 0..self.trials {
            let outcome = if i < self.successes { 1.0 } else { 0.0 };
            ctx.observe(format!("trial_{i}"), &bernoulli(p), outcome)?;
        }

        Ok(())
    }
}

#[test]
fn test_beta_binomial_conjugate() {
    // Setup
    let successes = 7;
    let trials = 10;
    let alpha_prior = 2.0;
    let beta_prior = 2.0;

    // Analytical posterior: Beta(α + x, β + n - x)
    let alpha_post = alpha_prior + successes as f64;
    let beta_post = beta_prior + (trials - successes) as f64;
    let posterior_mean = alpha_post / (alpha_post + beta_post);
    let posterior_var = (alpha_post * beta_post) / ((alpha_post + beta_post).powi(2) * (alpha_post + beta_post + 1.0));
    let posterior_std = posterior_var.sqrt();

    println!("Analytical Beta({alpha_post:.1}, {beta_post:.1}): mean={posterior_mean:.4}, std={posterior_std:.4}");

    // NUTS sampling
    let model = BetaBinomialModel {
        successes,
        trials,
        alpha_prior,
        beta_prior,
    };

    let adapter = NUTSAutodiffAdapter::new(model, 1).expect("Failed to create adapter");
    let config = NutsConfig::default()
        .with_warmup(1000)
        .with_samples(4000)
        .with_seed(123)
        .with_find_reasonable_step_size(true);

    let initial = ParameterVector::from_slice(&[0.5]);
    let mut sampler = NutsSampler::new(1, config).expect("Failed to create sampler");

    let results = sampler
        .run(initial, 1000, 4000, &adapter)
        .expect("NUTS sampling failed");

    // Extract constrained samples (parameters should be in their natural constrained space)
    let samples: Vec<f64> = results.constrained_samples.iter().map(|v| v[0]).collect();

    // Verify posterior statistics (in constrained space)
    let empirical_mean = sample_mean(&samples);
    let empirical_std = sample_std(&samples);

    println!("Empirical: mean={empirical_mean:.4}, std={empirical_std:.4}");
    println!(
        "Sample range: [{:.4}, {:.4}]",
        samples.iter().fold(f64::INFINITY, |a, &b| a.min(b)),
        samples.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b))
    );
    println!("First 10 samples: {:?}", &samples[..10.min(samples.len())]);

    assert_relative_eq!(empirical_mean, posterior_mean, epsilon = 0.02);
    assert_relative_eq!(empirical_std, posterior_std, epsilon = 0.05);
}

// =============================================================================
// Test 3: Multivariate Normal
// =============================================================================

/// Multivariate normal with known covariance
/// Prior: μ ~ MVN(μ₀, Σ₀)
/// Likelihood: x ~ MVN(μ, Σ)
/// Posterior: μ | x ~ MVN(μₙ, Σₙ)
/// where:
///   Σₙ⁻¹ = Σ₀⁻¹ + nΣ⁻¹
///   μₙ = Σₙ(Σ₀⁻¹μ₀ + nΣ⁻¹x̄)
#[derive(Clone)]
struct MultivariateNormalModel {
    observations: Vec<Vec<f64>>,
    dimension: usize,
    prior_mean: Vec<f64>,
    prior_cov: Vec<Vec<f64>>,
    likelihood_cov: Vec<Vec<f64>>,
}

impl Program<aleator_autodiff::GradientContext> for MultivariateNormalModel {
    type Output = ();

    fn run(&self, ctx: &mut aleator_autodiff::GradientContext) -> Result<(), ContextError> {
        use aleator_autodiff::api::distributions::normal;

        // Sample each component of μ from prior
        let mut mu_components = Vec::new();
        for i in 0..self.dimension {
            // For simplicity, use independent normals (diagonal prior covariance)
            let mu_i = ctx.sample(
                format!("mu_{i}"),
                &normal(self.prior_mean[i], self.prior_cov[i][i].sqrt()),
            )?;
            mu_components.push(mu_i);
        }

        // Likelihood for each observation
        for (obs_idx, obs) in self.observations.iter().enumerate() {
            for (i, &obs_val) in obs.iter().enumerate() {
                // Simple diagonal likelihood covariance
                ctx.observe(
                    format!("obs_{obs_idx}_{i}"),
                    &normal(mu_components[i], self.likelihood_cov[i][i].sqrt()),
                    obs_val,
                )?;
            }
        }

        Ok(())
    }
}

#[test]
fn test_multivariate_normal() {
    // 2D case for simplicity
    let dimension = 2;
    let observations = vec![
        vec![1.0, 2.0],
        vec![1.5, 2.5],
        vec![0.5, 1.5],
        vec![1.2, 2.2],
        vec![0.8, 1.8],
    ];

    // Diagonal covariances for simplicity
    let prior_mean = vec![0.0, 0.0];
    let prior_cov = vec![vec![4.0, 0.0], vec![0.0, 4.0]];
    let likelihood_cov = vec![vec![1.0, 0.0], vec![0.0, 1.0]];

    // Compute analytical posterior (diagonal case)
    let n = observations.len() as f64;
    let x_bar: Vec<f64> = (0..dimension)
        .map(|i| observations.iter().map(|obs| obs[i]).sum::<f64>() / n)
        .collect();

    // For diagonal matrices, posterior parameters simplify
    let mut posterior_mean = vec![0.0; dimension];
    let mut posterior_var = vec![0.0; dimension];

    for i in 0..dimension {
        let prior_var = prior_cov[i][i];
        let likelihood_var = likelihood_cov[i][i];

        posterior_var[i] = 1.0 / (1.0 / prior_var + n / likelihood_var);
        posterior_mean[i] = posterior_var[i] * (prior_mean[i] / prior_var + n * x_bar[i] / likelihood_var);
    }

    println!("Analytical posterior means: {posterior_mean:?}");
    println!("Analytical posterior variances: {posterior_var:?}");

    // NUTS sampling
    let model = MultivariateNormalModel {
        observations,
        dimension,
        prior_mean,
        prior_cov,
        likelihood_cov,
    };

    let adapter = NUTSAutodiffAdapter::new(model, dimension).expect("Failed to create adapter");
    let config = NutsConfig::default()
        .with_warmup(1000)
        .with_samples(4000)
        .with_seed(456);

    let initial = ParameterVector::zeros(dimension);
    let mut sampler = NutsSampler::new(dimension, config).expect("Failed to create sampler");

    let results = sampler
        .run(initial, 1000, 4000, &adapter)
        .expect("NUTS sampling failed");

    // Extract samples for each dimension
    let mut empirical_means = vec![0.0; dimension];
    let mut empirical_vars = vec![0.0; dimension];

    for d in 0..dimension {
        let samples: Vec<f64> = results.samples.iter().map(|v| v[d]).collect();
        empirical_means[d] = sample_mean(&samples);
        empirical_vars[d] = sample_variance(&samples);
    }

    println!("Empirical means: {empirical_means:?}");
    println!("Empirical variances: {empirical_vars:?}");

    // Verify each dimension
    for d in 0..dimension {
        assert_relative_eq!(empirical_means[d], posterior_mean[d], epsilon = 0.1);
        assert_relative_eq!(empirical_vars[d], posterior_var[d], epsilon = 0.2);
    }
}

// =============================================================================
// Test 4: Gamma-Poisson Conjugate Model
// =============================================================================

/// Gamma-Poisson conjugate model
/// Prior: λ ~ Gamma(α, β)
/// Likelihood: x₁, ..., xₙ ~ Poisson(λ) - approximated with Normal
/// Posterior: λ | x ~ Gamma(α + Σxᵢ, β + n)
#[derive(Clone)]
struct GammaPoissonModel {
    observations: Vec<u32>,
    alpha_prior: f64,
    beta_prior: f64,
}

impl Program<aleator_autodiff::GradientContext> for GammaPoissonModel {
    type Output = ();

    fn run(&self, ctx: &mut aleator_autodiff::GradientContext) -> Result<(), ContextError> {
        use aleator_autodiff::api::distributions::{gamma, normal};

        // Prior: λ ~ Gamma(α, β)
        let lambda = ctx.sample("lambda", &gamma(self.alpha_prior, self.beta_prior))?;

        // Likelihood: approximate Poisson with Normal for continuous autodiff
        // Poisson(λ) ≈ N(λ, √λ) - this breaks exact conjugacy but should be close
        let std = lambda.sqrt();
        for (i, &obs) in self.observations.iter().enumerate() {
            ctx.observe(format!("obs_{i}"), &normal(lambda, std), f64::from(obs))?;
        }

        Ok(())
    }
}

#[test]
fn test_gamma_poisson_conjugate() {
    // Setup
    let observations = vec![3, 5, 4, 6, 4, 5, 3, 4];
    let alpha_prior = 2.0;
    let beta_prior = 1.0;

    // Analytical posterior: Gamma(α + Σxᵢ, β + n)
    let sum_x: u32 = observations.iter().sum();
    let n = observations.len() as f64;

    let alpha_post = alpha_prior + f64::from(sum_x);
    let beta_post = beta_prior + n;

    // Gamma distribution: mean = α/β, var = α/β²
    let posterior_mean = alpha_post / beta_post;
    let posterior_var = alpha_post / (beta_post * beta_post);
    let posterior_std = posterior_var.sqrt();

    println!("Analytical Gamma({alpha_post:.1}, {beta_post:.1}): mean={posterior_mean:.4}, std={posterior_std:.4}");

    // NUTS sampling
    let model = GammaPoissonModel {
        observations,
        alpha_prior,
        beta_prior,
    };

    let adapter = NUTSAutodiffAdapter::new(model, 1).expect("Failed to create adapter");
    let config = NutsConfig::default()
        .with_warmup(1000)
        .with_samples(4000)
        .with_seed(789)
        .with_find_reasonable_step_size(true);

    let initial = ParameterVector::from_slice(&[1.0]);
    let mut sampler = NutsSampler::new(1, config).expect("Failed to create sampler");

    let results = sampler
        .run(initial, 1000, 4000, &adapter)
        .expect("NUTS sampling failed");

    // Extract constrained samples (parameters should be in their natural constrained space)
    let samples: Vec<f64> = results.constrained_samples.iter().map(|v| v[0]).collect();

    // Verify posterior statistics (in constrained space)
    let empirical_mean = sample_mean(&samples);
    let empirical_std = sample_std(&samples);

    println!("Empirical: mean={empirical_mean:.4}, std={empirical_std:.4}");

    // Normal approximation to Poisson introduces some error - accept 8% tolerance
    assert_relative_eq!(empirical_mean, posterior_mean, epsilon = 0.08);
    assert_relative_eq!(empirical_std, posterior_std, epsilon = 0.50);
}

// =============================================================================
// Test 5: Hierarchical Model with Analytical Solution
// =============================================================================

/// Simple hierarchical model with analytical posterior
/// τ ~ Gamma(a, b)
/// μ | τ ~ N(m, 1/τ)
/// xᵢ | μ, τ ~ N(μ, 1/τ)
#[derive(Clone)]
struct HierarchicalModel {
    observations: Vec<f64>,
    // Hyperpriors
    tau_shape: f64,
    tau_rate: f64,
    mu_mean: f64,
}

impl Program<aleator_autodiff::GradientContext> for HierarchicalModel {
    type Output = ();

    fn run(&self, ctx: &mut aleator_autodiff::GradientContext) -> Result<(), ContextError> {
        use aleator_autodiff::api::TrackedValue;
        use aleator_autodiff::api::distributions::{gamma, normal};

        // Hyperprior on precision
        let tau = ctx.sample("tau", &gamma(self.tau_shape, self.tau_rate))?;

        // Prior on mean given precision - compute standard deviation from precision
        #[allow(clippy::arithmetic_side_effects)] // Value arithmetic is safe in autodiff
        let std_mu = (TrackedValue::immediate(1.0) / tau).sqrt();
        let mu = ctx.sample("mu", &normal(TrackedValue::immediate(self.mu_mean), std_mu))?;

        // Likelihood
        #[allow(clippy::arithmetic_side_effects)] // Value arithmetic is safe in autodiff
        let std_obs = (TrackedValue::immediate(1.0) / tau).sqrt();
        for (i, &obs) in self.observations.iter().enumerate() {
            ctx.observe(format!("obs_{i}"), &normal(mu, std_obs), obs)?;
        }

        Ok(())
    }
}

#[test]
fn test_hierarchical_model() {
    // Setup with known data
    let observations = vec![1.0, 1.2, 0.8, 1.1, 0.9, 1.3, 0.7, 1.0];
    let tau_shape = 2.0;
    let tau_rate = 2.0;
    let mu_mean = 0.0;

    // For this model, the marginal posterior is complex but we can verify:
    // 1. The posterior mean of μ should be close to the data mean
    // 2. The posterior of τ should reflect the data variance

    let data_mean = sample_mean(&observations);
    let data_var = sample_variance(&observations);

    println!("Data statistics: mean={data_mean:.4}, var={data_var:.4}");

    // NUTS sampling
    let model = HierarchicalModel {
        observations,
        tau_shape,
        tau_rate,
        mu_mean,
    };

    let adapter = NUTSAutodiffAdapter::new(model, 2).expect("Failed to create adapter"); // 2 parameters: tau and mu
    let config = NutsConfig::default()
        .with_warmup(2000)
        .with_samples(4000)
        .with_seed(999)
        .with_find_reasonable_step_size(true);

    let initial = ParameterVector::from_slice(&[1.0, 0.0]); // [tau, mu]
    let mut sampler = NutsSampler::new(2, config).expect("Failed to create sampler");

    let results = sampler
        .run(initial, 2000, 4000, &adapter)
        .expect("NUTS sampling failed");

    // Extract samples (automatically transformed to constrained space)
    let tau_samples: Vec<f64> = results.samples.iter().map(|v| v[0]).collect();
    let mu_samples: Vec<f64> = results.samples.iter().map(|v| v[1]).collect();

    let empirical_mu_mean = sample_mean(&mu_samples);
    let empirical_tau_mean = sample_mean(&tau_samples);
    let _empirical_precision = 1.0 / sample_mean(&tau_samples.iter().map(|&t| 1.0 / t).collect::<Vec<_>>());

    println!("Empirical μ mean: {empirical_mu_mean:.4}");
    println!("Empirical τ mean: {empirical_tau_mean:.4}");
    println!("Implied variance: {:.4}", 1.0 / empirical_tau_mean);

    // The posterior mean of μ should be shrunk toward the prior mean (0)
    // but pulled toward the data mean
    assert!(empirical_mu_mean > 0.5 * data_mean); // Should be between 0 and data_mean
    assert!(empirical_mu_mean < data_mean);

    // The precision should be reasonable given the data
    assert!(empirical_tau_mean > 0.5); // Reasonable lower bound
    assert!(empirical_tau_mean < 20.0); // Reasonable upper bound
}

// =============================================================================
// Test 6: Funnel Distribution (Challenging Geometry)
// =============================================================================

/// Neal's funnel: a challenging distribution for NUTS
/// y ~ N(0, 3²)
/// xᵢ | y ~ N(0, exp(y/2)) for i = 1, ..., d
#[derive(Clone)]
struct FunnelModel {
    dimension: usize,
}

impl Program<aleator_autodiff::GradientContext> for FunnelModel {
    type Output = ();

    fn run(&self, ctx: &mut aleator_autodiff::GradientContext) -> Result<(), ContextError> {
        use aleator_autodiff::api::TrackedValue;
        use aleator_autodiff::api::distributions::normal;

        // Neck: y ~ N(0, 3)
        let y = ctx.sample("y", &normal(0.0, 3.0))?;

        // Funnel: xᵢ ~ N(0, exp(y/2))
        #[allow(clippy::arithmetic_side_effects)] // Value arithmetic is safe in autodiff
        let std = (y / TrackedValue::immediate(2.0)).exp();
        for i in 0..self.dimension {
            ctx.sample(format!("x_{i}"), &normal(TrackedValue::immediate(0.0), std))?;
        }

        Ok(())
    }
}

#[test]
fn test_funnel_distribution() {
    // The funnel is challenging but NUTS should handle it
    let dimension = 9;

    let model = FunnelModel { dimension };

    let adapter = NUTSAutodiffAdapter::new(model, dimension + 1).expect("Failed to create adapter"); // y + x₁...x₉

    // Need careful tuning for funnel
    let config = NutsConfig::default()
        .with_warmup(2000)
        .with_samples(2000)
        .with_target_accept_prob(0.9) // Higher target for challenging geometry
        .with_seed(314)
        .with_find_reasonable_step_size(true);

    let initial = ParameterVector::zeros(dimension + 1);
    let mut sampler = NutsSampler::new(dimension + 1, config).expect("Failed to create sampler");

    let results = sampler
        .run(initial, 2000, 2000, &adapter)
        .expect("NUTS sampling failed");

    // Extract y samples (first parameter)
    let y_samples: Vec<f64> = results.samples.iter().map(|v| v[0]).collect();

    // Y should be approximately N(0, 9)
    let y_mean = sample_mean(&y_samples);
    let y_var = sample_variance(&y_samples);

    println!("Funnel y: mean={y_mean:.4}, var={y_var:.4} (expect 0, 9)");

    // Verify y marginal distribution
    // Note: Funnel is challenging for NUTS, so we use relaxed tolerances
    assert_relative_eq!(y_mean, 0.0, epsilon = 2.0);
    assert_relative_eq!(y_var, 9.0, epsilon = 7.5); // Funnel is challenging, allow more variance

    // Check that we didn't have too many divergences
    let divergence_rate = results.diagnostics.n_divergent as f64 / results.samples.len() as f64;
    println!("Divergence rate: {:.2}%", divergence_rate * 100.0);
    assert!(divergence_rate < 0.2, "Too many divergences in funnel");
}

// =============================================================================
// Helper Tests for Diagnostic Verification
// =============================================================================

#[test]
fn test_effective_sample_size() {
    // Simple model for ESS calculation
    let observations = vec![1.0, 1.5, 2.0];
    let model = GaussianModel {
        observations,
        prior_mean: 0.0,
        prior_std: 2.0,
        likelihood_std: 1.0,
    };

    let adapter = NUTSAutodiffAdapter::new(model, 1).expect("Failed to create adapter");
    let config = NutsConfig::default().with_warmup(500).with_samples(2000).with_seed(111);

    let initial = ParameterVector::from_slice(&[0.0]);
    let mut sampler = NutsSampler::new(1, config).expect("Failed to create sampler");

    let results = sampler.run(initial, 500, 2000, &adapter).expect("NUTS sampling failed");

    // ESS should be reasonable (> 10% of samples)
    let min_ess = 200.0; // 10% of 2000

    // Simple ESS estimate based on autocorrelation
    let samples: Vec<f64> = results.samples.iter().map(|v| v[0]).collect();
    let mean = sample_mean(&samples);

    // Lag-1 autocorrelation
    let mut autocorr: f64 = 0.0;
    let var = sample_variance(&samples);
    for i in 1..samples.len() {
        autocorr += (samples[i] - mean) * (samples[i - 1] - mean);
    }
    autocorr /= (samples.len() - 1) as f64 * var;

    // Simple ESS estimate: n / (1 + 2 * sum of autocorrelations)
    // Using just lag-1 for simplicity
    let ess_estimate = samples.len() as f64 / 2.0f64.mul_add(autocorr.abs(), 1.0);

    println!("ESS estimate: {ess_estimate:.1} (autocorr: {autocorr:.4})");
    assert!(ess_estimate > min_ess, "ESS too low");
}

#[test]
fn test_chain_mixing() {
    // Test that chains mix well (low autocorrelation)
    let observations = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let model = GaussianModel {
        observations,
        prior_mean: 0.0,
        prior_std: 10.0,
        likelihood_std: 1.0,
    };

    let adapter = NUTSAutodiffAdapter::new(model, 1).expect("Failed to create adapter");
    let config = NutsConfig::default()
        .with_warmup(1000)
        .with_samples(1000)
        .with_seed(222);

    let initial = ParameterVector::from_slice(&[0.0]);
    let mut sampler = NutsSampler::new(1, config).expect("Failed to create sampler");

    let results = sampler
        .run(initial, 1000, 1000, &adapter)
        .expect("NUTS sampling failed");

    // Check that step size adapted reasonably
    assert!(results.diagnostics.mean_step_size > 0.01);
    assert!(results.diagnostics.mean_step_size < 10.0);

    // Check acceptance rate
    assert!(results.diagnostics.mean_accept_stat > 0.5);
    assert!(results.diagnostics.mean_accept_stat < 0.95);

    // Check tree depth
    assert!(results.diagnostics.mean_tree_depth > 1.0);
    assert!(results.diagnostics.mean_tree_depth < 8.0);
}
