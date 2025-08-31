//! Standard benchmark models used across PPL evaluations.
//!
//! These models are widely used in the literature for comparing
//! probabilistic programming languages and MCMC samplers.
//!
//! # Why these models?
//!
//! - **Eight Schools**: Classic hierarchical model with funnel geometry
//! - **Logistic Regression**: Tests high-dimensional discrete likelihoods
//! - **Linear Regression**: Tests continuous regression with unknown variance
//! - **Hierarchical Linear**: Tests mixed effects and variance components

use aleator_address::{auto, auto_indexed};
use aleator_autodiff::GradientContext;
use aleator_autodiff::api::distributions::{gamma, normal};
use aleator_autodiff::api::values::TrackedValue;
use aleator_mcmc::MCMCContext;
use aleator_model::{ContextError, Program};
use aleator_nuts::NutsConfig;

use super::runner::{MhBenchmarkModel, NutsBenchmarkModel};

// ============================================================================
// Eight Schools Model
// ============================================================================

/// The famous Eight Schools hierarchical model (Rubin 1981).
///
/// Model: y_j ~ N(θ_j, σ_j), θ_j ~ N(μ, τ)
///
/// # Why this model?
/// - Tests funnel geometry that challenges samplers
/// - Standard benchmark in Stan documentation
/// - Requires non-centered parameterization for efficiency
#[derive(Clone)]
pub struct EightSchoolsModel {
    school_effects: Vec<f64>,
    school_ses: Vec<f64>,
}

impl Default for EightSchoolsModel {
    fn default() -> Self {
        Self::new()
    }
}

impl EightSchoolsModel {
    pub fn new() -> Self {
        // Classic data from Rubin (1981)
        Self {
            school_effects: vec![28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0],
            school_ses: vec![15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0],
        }
    }
}

impl Program<GradientContext> for EightSchoolsModel {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<TrackedValue, ContextError> {
        let n_schools = self.school_effects.len();

        // Population mean - weakly informative prior
        let mu = ctx.sample(auto(), &normal(0.0, 10.0))?;

        // Population scale - half-normal for positivity
        let tau_raw = ctx.sample(auto(), &normal(0.0, 5.0))?;
        let tau = tau_raw.abs();

        // Non-centered parameterization to avoid funnel
        // θ_j = μ + τ * η_j, where η_j ~ N(0, 1)
        for j in 0..n_schools {
            let eta_j = ctx.sample(auto_indexed(j), &normal(0.0, 1.0))?;
            let theta_j = mu + tau * eta_j;

            // Observe school effect
            ctx.observe(
                auto_indexed(100 + j),
                &normal(theta_j, self.school_ses[j]),
                self.school_effects[j],
            )?;
        }

        Ok(mu)
    }
}

impl NutsBenchmarkModel for EightSchoolsModel {
    type Program = Self;

    fn name(&self) -> &str {
        "eight_schools"
    }

    fn dimension(&self) -> usize {
        2 + self.school_effects.len() // mu, tau, and eta for each school
    }

    fn create_program(&self) -> Self::Program {
        self.clone()
    }

    fn adjust_nuts_config(&self, config: &mut NutsConfig) {
        // Eight Schools benefits from longer warmup for the funnel
        config.warmup = 2000;
        config.diagonal_preconditioning_iters = 1000;
    }
}

impl MhBenchmarkModel for EightSchoolsModel {
    fn name(&self) -> &str {
        "eight_schools"
    }

    fn dimension(&self) -> usize {
        2 + self.school_effects.len()
    }

    fn create_closure(&self) -> Box<dyn Fn(&mut MCMCContext) -> Result<f64, ContextError> + Send + Sync> {
        let model = self.clone();
        Box::new(move |ctx| {
            use aleator_distributions::normal;

            let n_schools = model.school_effects.len();

            // Population mean
            let mu = ctx.sample(auto(), &normal(0.0, 10.0))?;

            // Population scale (half-normal)
            let tau_raw = ctx.sample(auto(), &normal(0.0, 5.0))?;
            let tau = tau_raw.abs();

            // Non-centered parameterization
            for j in 0..n_schools {
                let eta_j = ctx.sample(auto_indexed(j), &normal(0.0, 1.0))?;
                let theta_j = mu + tau * eta_j;

                ctx.observe(
                    auto_indexed(100 + j),
                    &normal(theta_j, model.school_ses[j]),
                    model.school_effects[j],
                )?;
            }

            Ok(mu)
        })
    }

    fn step_size(&self) -> f64 {
        0.2 // Conservative for funnel geometry
    }
}

// ============================================================================
// Logistic Regression Model
// ============================================================================

/// Bayesian logistic regression for binary classification.
///
/// Model: y_i ~ Bernoulli(logit⁻¹(α + β'x_i))
///
/// # Why this model?
/// - Tests high-dimensional inference
/// - Non-conjugate with discrete likelihood
/// - Common in machine learning applications
#[derive(Clone)]
pub struct LogisticRegressionModel {
    n_features: usize,
    x_data: Vec<Vec<f64>>,
    y_data: Vec<f64>,
}

impl LogisticRegressionModel {
    pub fn new(n_features: usize) -> Self {
        let n_samples = 100;
        let mut rng = fastrand::Rng::with_seed(42);

        // Generate synthetic data with known structure
        let true_beta: Vec<f64> = (0..n_features)
            .map(|i| if i < 3 { [1.5, -2.0, 0.5][i] } else { 0.0 })
            .collect();
        let true_intercept = 0.5;

        let mut x_data = Vec::new();
        let mut y_data = Vec::new();

        for _ in 0..n_samples {
            // Generate features
            let x: Vec<f64> = (0..n_features).map(|_| rng.f64() * 2.0 - 1.0).collect();

            // Generate outcome
            let logit: f64 = true_intercept + x.iter().zip(&true_beta).map(|(xi, bi)| xi * bi).sum::<f64>();
            let prob = 1.0 / (1.0 + (-logit).exp());
            let y = if rng.f64() < prob { 1.0 } else { 0.0 };

            x_data.push(x);
            y_data.push(y);
        }

        Self {
            n_features,
            x_data,
            y_data,
        }
    }
}

impl Program<GradientContext> for LogisticRegressionModel {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<TrackedValue, ContextError> {
        // Prior on intercept
        let alpha = ctx.sample(auto(), &normal(0.0, 2.0))?;

        // Priors on coefficients
        let mut beta = Vec::new();
        for k in 0..self.n_features {
            let beta_k = ctx.sample(auto_indexed(k), &normal(0.0, 1.0))?;
            beta.push(beta_k);
        }

        // Likelihood
        for (i, (x, &y)) in self.x_data.iter().zip(&self.y_data).enumerate() {
            // Compute logit
            let mut logit = alpha;
            for (k, &x_k) in x.iter().enumerate() {
                logit = logit + beta[k] * TrackedValue::from(x_k);
            }

            // Bernoulli log-likelihood
            let log_lik = TrackedValue::from(y) * logit - (TrackedValue::from(1.0) + logit.exp()).ln();

            ctx.factor(auto_indexed(1000 + i), log_lik)?;
        }

        Ok(alpha)
    }
}

impl NutsBenchmarkModel for LogisticRegressionModel {
    type Program = Self;

    fn name(&self) -> &str {
        "logistic_regression"
    }

    fn dimension(&self) -> usize {
        1 + self.n_features // intercept + coefficients
    }

    fn create_program(&self) -> Self::Program {
        self.clone()
    }
}

impl MhBenchmarkModel for LogisticRegressionModel {
    fn name(&self) -> &str {
        "logistic_regression"
    }

    fn dimension(&self) -> usize {
        1 + self.n_features
    }

    fn create_closure(&self) -> Box<dyn Fn(&mut MCMCContext) -> Result<f64, ContextError> + Send + Sync> {
        let model = self.clone();
        Box::new(move |ctx| {
            use aleator_distributions::{bernoulli, normal};

            // Prior on intercept
            let alpha = ctx.sample(auto(), &normal(0.0, 2.0))?;

            // Priors on coefficients
            let mut beta = Vec::new();
            for k in 0..model.n_features {
                let beta_k = ctx.sample(auto_indexed(k), &normal(0.0, 1.0))?;
                beta.push(beta_k);
            }

            // Likelihood
            for (i, (x, &y)) in model.x_data.iter().zip(&model.y_data).enumerate() {
                // Compute logit
                let mut logit = alpha;
                for (k, &x_k) in x.iter().enumerate() {
                    logit += beta[k] * x_k;
                }

                // Convert to probability
                let p = 1.0 / (1.0 + (-logit).exp());
                ctx.observe(auto_indexed(1000 + i), &bernoulli(p), y)?;
            }

            Ok(alpha)
        })
    }

    fn step_size(&self) -> f64 {
        0.1 / (self.n_features as f64).sqrt() // Scale with dimension
    }
}

// ============================================================================
// Linear Regression Model
// ============================================================================

/// Bayesian linear regression with unknown variance.
///
/// Model: y_i ~ N(α + β'x_i, σ²)
///
/// # Why this model?
/// - Tests joint inference of location and scale
/// - Fundamental building block for many models
/// - Tests numerical stability with varying scales
#[derive(Clone)]
pub struct LinearRegressionModel {
    n_features: usize,
    x_data: Vec<Vec<f64>>,
    y_data: Vec<f64>,
}

impl LinearRegressionModel {
    pub fn new(n_features: usize) -> Self {
        let n_samples = 50;
        let mut rng = fastrand::Rng::with_seed(42);

        // True parameters
        let true_beta: Vec<f64> = (0..n_features)
            .map(|i| if i < 4 { [2.0, -1.5, 0.8, -0.3][i.min(3)] } else { 0.0 })
            .collect();
        let true_intercept = 1.0;
        let true_sigma = 0.5;

        let mut x_data = Vec::new();
        let mut y_data = Vec::new();

        for _ in 0..n_samples {
            let x: Vec<f64> = (0..n_features).map(|_| rng.f64() * 2.0 - 1.0).collect();
            let mean: f64 = true_intercept + x.iter().zip(&true_beta).map(|(xi, bi)| xi * bi).sum::<f64>();
            let y = mean + true_sigma * (rng.f64() * 2.0 - 1.0);

            x_data.push(x);
            y_data.push(y);
        }

        Self {
            n_features,
            x_data,
            y_data,
        }
    }
}

impl Program<GradientContext> for LinearRegressionModel {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<TrackedValue, ContextError> {
        // Prior on intercept
        let alpha = ctx.sample(auto(), &normal(0.0, 10.0))?;

        // Prior on noise standard deviation
        let sigma = ctx.sample(auto(), &gamma(2.0, 2.0))?;

        // Priors on coefficients
        let mut beta = Vec::new();
        for k in 0..self.n_features {
            let beta_k = ctx.sample(auto_indexed(k), &normal(0.0, 5.0))?;
            beta.push(beta_k);
        }

        // Likelihood
        for (i, (x, &y)) in self.x_data.iter().zip(&self.y_data).enumerate() {
            let mut mu = alpha;
            for (k, &x_k) in x.iter().enumerate() {
                mu = mu + beta[k] * TrackedValue::from(x_k);
            }

            ctx.observe(auto_indexed(1000 + i), &normal(mu, sigma), y)?;
        }

        Ok(alpha)
    }
}

impl NutsBenchmarkModel for LinearRegressionModel {
    type Program = Self;

    fn name(&self) -> &str {
        "linear_regression"
    }

    fn dimension(&self) -> usize {
        2 + self.n_features // intercept + sigma + coefficients
    }

    fn create_program(&self) -> Self::Program {
        self.clone()
    }
}

impl MhBenchmarkModel for LinearRegressionModel {
    fn name(&self) -> &str {
        "linear_regression"
    }

    fn dimension(&self) -> usize {
        2 + self.n_features
    }

    fn create_closure(&self) -> Box<dyn Fn(&mut MCMCContext) -> Result<f64, ContextError> + Send + Sync> {
        let model = self.clone();
        Box::new(move |ctx| {
            use aleator_distributions::{gamma, normal};

            // Prior on intercept
            let alpha = ctx.sample(auto(), &normal(0.0, 10.0))?;

            // Prior on noise standard deviation
            let sigma = ctx.sample(auto(), &gamma(2.0, 2.0))?;

            // Priors on coefficients
            let mut beta = Vec::new();
            for k in 0..model.n_features {
                let beta_k = ctx.sample(auto_indexed(k), &normal(0.0, 5.0))?;
                beta.push(beta_k);
            }

            // Likelihood
            for (i, (x, &y)) in model.x_data.iter().zip(&model.y_data).enumerate() {
                let mut mu = alpha;
                for (k, &x_k) in x.iter().enumerate() {
                    mu += beta[k] * x_k;
                }

                ctx.observe(auto_indexed(1000 + i), &normal(mu, sigma), y)?;
            }

            Ok(alpha)
        })
    }
}

// ============================================================================
// Factory Functions
// ============================================================================

/// Create all standard models for MH benchmarking.
pub fn standard_models_mh() -> Vec<Box<dyn MhBenchmarkModel>> {
    vec![
        Box::new(EightSchoolsModel::new()),
        Box::new(LogisticRegressionModel::new(5)),
        Box::new(LogisticRegressionModel::new(10)),
        Box::new(LinearRegressionModel::new(4)),
        Box::new(LinearRegressionModel::new(10)),
    ]
}
