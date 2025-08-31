//! Conjugate prior models with analytical posterior validation.
//!
//! These models have known closed-form posteriors, allowing exact validation
//! of MCMC accuracy. This provides ground truth for convergence assessment.
//!
//! # Why conjugate models?
//!
//! - **Exact validation**: We know the true posterior analytically
//! - **Debugging**: Helps identify subtle bugs in samplers
//! - **Benchmarking**: Tests fundamental operations without approximation error

use aleator_address::{auto, auto_indexed};
use aleator_autodiff::GradientContext;
use aleator_autodiff::api::distributions::{beta, gamma, normal};
use aleator_autodiff::api::values::TrackedValue;
use aleator_math::ParameterVector;
use aleator_mcmc::MCMCContext;
use aleator_model::ContextError;
use aleator_model::Program;

use super::runner::{MhBenchmarkModel, NutsBenchmarkModel};

// ============================================================================
// Beta-Bernoulli Model
// ============================================================================

/// Beta-Bernoulli conjugate model for coin flipping.
///
/// Model: θ ~ Beta(α, β), y_i ~ Bernoulli(θ)
/// Posterior: θ | y ~ Beta(α + Σy_i, β + n - Σy_i)
///
/// # Why this model?
/// - Tests bounded parameters (θ ∈ [0,1])
/// - Common in A/B testing
/// - Simple discrete likelihood with continuous prior
#[derive(Clone)]
pub struct BetaBernoulliModel {
    alpha_prior: f64,
    beta_prior: f64,
    observations: Vec<f64>,
    successes: f64,
    failures: f64,
}

impl BetaBernoulliModel {
    pub fn new(alpha_prior: f64, beta_prior: f64) -> Self {
        // Standard test data: 7 successes, 3 failures
        let observations = vec![1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0];
        let successes = observations.iter().sum();
        let failures = observations.len() as f64 - successes;

        Self {
            alpha_prior,
            beta_prior,
            observations,
            successes,
            failures,
        }
    }

    /// Analytical posterior mean.
    pub fn analytical_mean(&self) -> f64 {
        let alpha_post = self.alpha_prior + self.successes;
        let beta_post = self.beta_prior + self.failures;
        alpha_post / (alpha_post + beta_post)
    }

    /// Analytical posterior variance.
    pub fn analytical_variance(&self) -> f64 {
        let alpha_post = self.alpha_prior + self.successes;
        let beta_post = self.beta_prior + self.failures;
        let n = alpha_post + beta_post;
        (alpha_post * beta_post) / (n * n * (n + 1.0))
    }
}

// NUTS implementation
impl Program<GradientContext> for BetaBernoulliModel {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<TrackedValue, ContextError> {
        // Sample theta from prior
        let theta = ctx.sample(auto(), &beta(self.alpha_prior, self.beta_prior))?;

        // Observe coin flips
        for (i, &y) in self.observations.iter().enumerate() {
            // Bernoulli log-likelihood: y*log(theta) + (1-y)*log(1-theta)
            let log_lik = if y > 0.5 {
                theta.ln()
            } else {
                (TrackedValue::from(1.0) - theta).ln()
            };
            ctx.factor(auto_indexed(i), log_lik)?;
        }

        Ok(theta)
    }
}

impl NutsBenchmarkModel for BetaBernoulliModel {
    type Program = Self;

    fn name(&self) -> &str {
        "beta_bernoulli"
    }

    fn dimension(&self) -> usize {
        1 // Single parameter theta
    }

    fn create_program(&self) -> Self::Program {
        self.clone()
    }

    fn initial_params(&self) -> ParameterVector {
        // Start at prior mean
        let init = self.alpha_prior / (self.alpha_prior + self.beta_prior);
        ParameterVector::from_slice(&[init])
    }
}

// MH implementation
impl MhBenchmarkModel for BetaBernoulliModel {
    fn name(&self) -> &str {
        "beta_bernoulli"
    }

    fn dimension(&self) -> usize {
        1
    }

    fn create_closure(&self) -> Box<dyn Fn(&mut MCMCContext) -> Result<f64, ContextError> + Send + Sync> {
        let model = self.clone();
        Box::new(move |ctx| {
            use aleator_distributions::{bernoulli, beta};

            // Sample theta from prior
            let theta = ctx.sample(auto(), &beta(model.alpha_prior, model.beta_prior))?;

            // Observe coin flips
            for (i, &y) in model.observations.iter().enumerate() {
                ctx.observe(auto_indexed(i), &bernoulli(theta), y)?;
            }

            Ok(theta)
        })
    }

    fn step_size(&self) -> f64 {
        0.1 // Good for bounded [0,1] parameter
    }
}

// ============================================================================
// Normal-Normal Model
// ============================================================================

/// Normal-Normal conjugate model with known variance.
///
/// Model: μ ~ N(μ₀, τ²), y_i ~ N(μ, σ²)
/// Posterior: μ | y ~ N(μ_post, τ_post²)
///
/// # Why this model?
/// - Tests unbounded continuous parameters
/// - Fundamental building block for hierarchical models
/// - Exact Gaussian posterior for validation
#[derive(Clone)]
pub struct NormalNormalModel {
    prior_mean: f64,
    prior_std: f64,
    likelihood_std: f64,
    observations: Vec<f64>,
}

impl Default for NormalNormalModel {
    fn default() -> Self {
        Self::new()
    }
}

impl NormalNormalModel {
    pub fn new() -> Self {
        // Prior: N(0, 10)
        // Likelihood: N(μ, 1)
        // Data: samples around μ=5
        Self {
            prior_mean: 0.0,
            prior_std: 10.0,
            likelihood_std: 1.0,
            observations: vec![4.2, 5.1, 4.8, 5.5, 6.0, 4.9, 5.3, 5.7, 4.6, 5.2],
        }
    }

    /// Analytical posterior mean.
    pub fn analytical_mean(&self) -> f64 {
        let n = self.observations.len() as f64;
        let y_bar = self.observations.iter().sum::<f64>() / n;

        let prior_prec = 1.0 / (self.prior_std * self.prior_std);
        let likelihood_prec = n / (self.likelihood_std * self.likelihood_std);

        let post_prec = prior_prec + likelihood_prec;
        (prior_prec * self.prior_mean + likelihood_prec * y_bar) / post_prec
    }

    /// Analytical posterior variance.
    pub fn analytical_variance(&self) -> f64 {
        let n = self.observations.len() as f64;
        let prior_prec = 1.0 / (self.prior_std * self.prior_std);
        let likelihood_prec = n / (self.likelihood_std * self.likelihood_std);
        1.0 / (prior_prec + likelihood_prec)
    }
}

// NUTS implementation
impl Program<GradientContext> for NormalNormalModel {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<TrackedValue, ContextError> {
        // Sample mu from prior
        let mu = ctx.sample(auto(), &normal(self.prior_mean, self.prior_std))?;

        // Observe data
        for (i, &y) in self.observations.iter().enumerate() {
            ctx.observe(auto_indexed(i), &normal(mu, self.likelihood_std), y)?;
        }

        Ok(mu)
    }
}

impl NutsBenchmarkModel for NormalNormalModel {
    type Program = Self;

    fn name(&self) -> &str {
        "normal_normal"
    }

    fn dimension(&self) -> usize {
        1 // Single parameter mu
    }

    fn create_program(&self) -> Self::Program {
        self.clone()
    }

    fn initial_params(&self) -> ParameterVector {
        ParameterVector::from_slice(&[self.prior_mean])
    }
}

// MH implementation
impl MhBenchmarkModel for NormalNormalModel {
    fn name(&self) -> &str {
        "normal_normal"
    }

    fn dimension(&self) -> usize {
        1
    }

    fn create_closure(&self) -> Box<dyn Fn(&mut MCMCContext) -> Result<f64, ContextError> + Send + Sync> {
        let model = self.clone();
        Box::new(move |ctx| {
            use aleator_distributions::normal;

            // Sample mu from prior
            let mu = ctx.sample(auto(), &normal(model.prior_mean, model.prior_std))?;

            // Observe data
            for (i, &y) in model.observations.iter().enumerate() {
                ctx.observe(auto_indexed(i), &normal(mu, model.likelihood_std), y)?;
            }

            Ok(mu)
        })
    }

    fn step_size(&self) -> f64 {
        // Scale by posterior std for good acceptance
        self.analytical_variance().sqrt() * 0.5
    }
}

// ============================================================================
// Gamma-Exponential Model
// ============================================================================

/// Gamma-Exponential conjugate model.
///
/// Model: λ ~ Gamma(α, β), y_i ~ Exponential(λ)
/// Posterior: λ | y ~ Gamma(α + n, β + Σy_i)
///
/// # Why this model?
/// - Tests positive-constrained parameters
/// - Common in survival analysis
/// - Tests numerical stability with skewed distributions
#[derive(Clone)]
pub struct GammaExponentialModel {
    alpha_prior: f64,
    beta_prior: f64,
    observations: Vec<f64>,
}

impl Default for GammaExponentialModel {
    fn default() -> Self {
        Self::new()
    }
}

impl GammaExponentialModel {
    pub fn new() -> Self {
        // Prior: Gamma(2, 1)
        // Data: exponential with rate ≈ 2
        Self {
            alpha_prior: 2.0,
            beta_prior: 1.0,
            observations: vec![0.3, 0.7, 0.2, 1.1, 0.5, 0.4, 0.8, 0.15, 0.6, 0.9],
        }
    }

    /// Analytical posterior mean.
    pub fn analytical_mean(&self) -> f64 {
        let n = self.observations.len() as f64;
        let sum_y = self.observations.iter().sum::<f64>();
        let alpha_post = self.alpha_prior + n;
        let beta_post = self.beta_prior + sum_y;
        alpha_post / beta_post
    }

    /// Analytical posterior variance.
    pub fn analytical_variance(&self) -> f64 {
        let n = self.observations.len() as f64;
        let sum_y = self.observations.iter().sum::<f64>();
        let alpha_post = self.alpha_prior + n;
        let beta_post = self.beta_prior + sum_y;
        alpha_post / (beta_post * beta_post)
    }
}

// NUTS implementation
impl Program<GradientContext> for GammaExponentialModel {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<TrackedValue, ContextError> {
        // Sample lambda from prior
        let lambda = ctx.sample(auto(), &gamma(self.alpha_prior, self.beta_prior))?;

        // Observe exponential data
        // Exponential(λ) has pdf: λ * exp(-λ * y)
        // Log-likelihood: log(λ) - λ * y
        for (i, &y) in self.observations.iter().enumerate() {
            let log_lik = lambda.ln() - lambda * TrackedValue::from(y);
            ctx.factor(auto_indexed(i), log_lik)?;
        }

        Ok(lambda)
    }
}

impl NutsBenchmarkModel for GammaExponentialModel {
    type Program = Self;

    fn name(&self) -> &str {
        "gamma_exponential"
    }

    fn dimension(&self) -> usize {
        1 // Single parameter lambda
    }

    fn create_program(&self) -> Self::Program {
        self.clone()
    }

    fn initial_params(&self) -> ParameterVector {
        // Start at prior mean
        let init = self.alpha_prior / self.beta_prior;
        ParameterVector::from_slice(&[init])
    }
}

// MH implementation
impl MhBenchmarkModel for GammaExponentialModel {
    fn name(&self) -> &str {
        "gamma_exponential"
    }

    fn dimension(&self) -> usize {
        1
    }

    fn create_closure(&self) -> Box<dyn Fn(&mut MCMCContext) -> Result<f64, ContextError> + Send + Sync> {
        let model = self.clone();
        Box::new(move |ctx| {
            use aleator_distributions::{exponential, gamma};

            // Sample lambda from prior
            let lambda = ctx.sample(auto(), &gamma(model.alpha_prior, model.beta_prior))?;

            // Observe exponential data
            for (i, &y) in model.observations.iter().enumerate() {
                ctx.observe(auto_indexed(i), &exponential(lambda), y)?;
            }

            Ok(lambda)
        })
    }

    fn step_size(&self) -> f64 {
        // Scale by posterior std
        self.analytical_variance().sqrt() * 0.3
    }
}

// ============================================================================
// Factory Functions
// ============================================================================

/// Create all conjugate models for MH benchmarking.
pub fn conjugate_models_mh() -> Vec<Box<dyn MhBenchmarkModel>> {
    vec![
        Box::new(BetaBernoulliModel::new(2.0, 2.0)),
        Box::new(NormalNormalModel::new()),
        Box::new(GammaExponentialModel::new()),
    ]
}
