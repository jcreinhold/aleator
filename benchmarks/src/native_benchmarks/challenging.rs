//! Challenging models that stress-test MCMC samplers.
//!
//! These models have difficult posterior geometries that expose sampler
//! weaknesses and test numerical stability.
//!
//! # Why challenging models?
//!
//! - **Neal's Funnel**: Tests adaptation to varying scales
//! - **Banana**: Tests navigation of curved, narrow valleys
//! - **Multimodal**: Tests exploration of disconnected regions

use aleator_address::{auto, auto_indexed};
use aleator_autodiff::GradientContext;
use aleator_autodiff::api::distributions::normal;
use aleator_autodiff::api::values::TrackedValue;
use aleator_mcmc::MCMCContext;
use aleator_model::ContextError;
use aleator_model::Program;
use aleator_nuts::NutsConfig;

use super::runner::{MhBenchmarkModel, NutsBenchmarkModel};

// ============================================================================
// Neal's Funnel
// ============================================================================

/// Neal's Funnel - a challenging hierarchical model with extreme scales.
///
/// Model: v ~ N(0, 3), x_i ~ N(0, exp(v/2))
///
/// # Why this model?
/// - Extreme variation in conditional variances
/// - Tests sampler's ability to adapt to different scales
/// - Requires careful parameterization to avoid divergences
#[derive(Clone)]
pub struct NealsFunnelModel {
    dimension: usize,
}

impl NealsFunnelModel {
    pub fn new(dimension: usize) -> Self {
        Self { dimension }
    }
}

impl Program<GradientContext> for NealsFunnelModel {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<TrackedValue, ContextError> {
        // Variance parameter - controls width of funnel
        let v = ctx.sample(auto(), &normal(0.0, 3.0))?;

        // Conditional parameters with variance depending on v
        let sigma = (v / TrackedValue::from(2.0)).exp();

        for i in 0..(self.dimension - 1) {
            let _x_i = ctx.sample(auto_indexed(i), &normal(0.0, sigma))?;
        }

        Ok(v)
    }
}

impl NutsBenchmarkModel for NealsFunnelModel {
    type Program = Self;

    fn name(&self) -> &str {
        "neals_funnel"
    }

    fn dimension(&self) -> usize {
        self.dimension
    }

    fn create_program(&self) -> Self::Program {
        self.clone()
    }

    fn adjust_nuts_config(&self, config: &mut NutsConfig) {
        // Funnel needs extra care
        config.max_tree_depth = 12; // Allow deeper trees
        config.target_accept_prob = 0.9; // Higher target for stability
        config.diagonal_preconditioning_iters = 1000; // More diagonal adaptation
    }
}

impl MhBenchmarkModel for NealsFunnelModel {
    fn name(&self) -> &str {
        "neals_funnel"
    }

    fn dimension(&self) -> usize {
        self.dimension
    }

    fn create_closure(&self) -> Box<dyn Fn(&mut MCMCContext) -> Result<f64, ContextError> + Send + Sync> {
        let model = self.clone();
        Box::new(move |ctx| {
            use aleator_distributions::normal;

            // Variance parameter
            let v = ctx.sample(auto(), &normal(0.0, 3.0))?;

            // Conditional parameters
            let sigma = (v / 2.0).exp();

            for i in 0..(model.dimension - 1) {
                let _x_i = ctx.sample(auto_indexed(i), &normal(0.0, sigma))?;
            }

            Ok(v)
        })
    }

    fn step_size(&self) -> f64 {
        0.05 // Very small for funnel geometry
    }
}

// ============================================================================
// Banana Distribution (Rosenbrock)
// ============================================================================

/// Banana-shaped distribution based on Rosenbrock function.
///
/// The posterior has a curved, narrow valley that is difficult to navigate.
///
/// # Why this model?
/// - Tests ability to follow curved gradients
/// - Challenges step size adaptation
/// - Common benchmark in optimization literature
#[derive(Clone)]
pub struct BananaModel {
    curvature: f64,
    scale: f64,
}

impl Default for BananaModel {
    fn default() -> Self {
        Self::new()
    }
}

impl BananaModel {
    pub fn new() -> Self {
        Self {
            curvature: 0.1, // Controls how curved the banana is
            scale: 10.0,    // Controls the scale of x1
        }
    }
}

impl Program<GradientContext> for BananaModel {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<TrackedValue, ContextError> {
        // First dimension
        let x1 = ctx.sample(auto(), &normal(0.0, self.scale))?;

        // Second dimension with banana curvature
        // Mean depends on x1: curvature * (x1^2 - scale^2)
        let x1_sq = x1 * x1;
        let mean_x2 = TrackedValue::from(self.curvature) * (x1_sq - TrackedValue::from(self.scale * self.scale));
        let _x2 = ctx.sample(auto(), &normal(mean_x2, 1.0))?;

        Ok(x1)
    }
}

impl NutsBenchmarkModel for BananaModel {
    type Program = Self;

    fn name(&self) -> &str {
        "banana"
    }

    fn dimension(&self) -> usize {
        2
    }

    fn create_program(&self) -> Self::Program {
        self.clone()
    }

    fn adjust_nuts_config(&self, config: &mut NutsConfig) {
        // Banana benefits from dense mass matrix for 2D
        config.use_dense_mass_matrix = true;
        config.diagonal_preconditioning_iters = 500;
    }
}

impl MhBenchmarkModel for BananaModel {
    fn name(&self) -> &str {
        "banana"
    }

    fn dimension(&self) -> usize {
        2
    }

    fn create_closure(&self) -> Box<dyn Fn(&mut MCMCContext) -> Result<f64, ContextError> + Send + Sync> {
        let model = self.clone();
        Box::new(move |ctx| {
            use aleator_distributions::normal;

            // First dimension
            let x1 = ctx.sample(auto(), &normal(0.0, model.scale))?;

            // Second dimension with banana curvature
            let mean_x2 = model.curvature * (x1 * x1 - model.scale * model.scale);
            let _x2 = ctx.sample(auto(), &normal(mean_x2, 1.0))?;

            Ok(x1)
        })
    }

    fn step_size(&self) -> f64 {
        0.1 // Small for narrow valley
    }
}

// ============================================================================
// Multimodal Mixture
// ============================================================================

/// Multimodal mixture of Gaussians.
///
/// Tests the sampler's ability to explore disconnected regions.
///
/// # Why this model?
/// - Multiple separated modes
/// - Tests global exploration
/// - Challenges convergence diagnostics
#[derive(Clone)]
pub struct MultimodalModel {
    n_modes: usize,
    separation: f64,
}

impl Default for MultimodalModel {
    fn default() -> Self {
        Self::new()
    }
}

impl MultimodalModel {
    pub fn new() -> Self {
        Self {
            n_modes: 3,
            separation: 10.0, // Distance between modes
        }
    }
}

impl Program<GradientContext> for MultimodalModel {
    type Output = TrackedValue;

    fn run(&self, ctx: &mut GradientContext) -> Result<TrackedValue, ContextError> {
        // Parameters
        let x = ctx.sample(auto(), &normal(0.0, 15.0))?;
        let y = ctx.sample(auto(), &normal(0.0, 15.0))?;

        // Mixture of Gaussians likelihood
        // p(x,y) ∝ Σ_k exp(-0.5 * ((x - μ_xk)² + (y - μ_yk)²))

        let mut log_probs = Vec::new();

        // Mode 1 at (-sep, 0)
        let dist1_x = x + TrackedValue::from(self.separation);
        let dist1_y = y;
        let log_p1 = -((dist1_x * dist1_x + dist1_y * dist1_y) / TrackedValue::from(2.0));
        log_probs.push(log_p1);

        // Mode 2 at (sep, 0)
        let dist2_x = x - TrackedValue::from(self.separation);
        let dist2_y = y;
        let log_p2 = -((dist2_x * dist2_x + dist2_y * dist2_y) / TrackedValue::from(2.0));
        log_probs.push(log_p2);

        // Mode 3 at (0, sep)
        if self.n_modes > 2 {
            let dist3_x = x;
            let dist3_y = y - TrackedValue::from(self.separation);
            let log_p3 = -((dist3_x * dist3_x + dist3_y * dist3_y) / TrackedValue::from(2.0));
            log_probs.push(log_p3);
        }

        // Log-sum-exp for numerical stability
        let max_log_p = log_probs.iter().fold(log_probs[0], |acc, p| {
            // Simple max without conditionals (both branches evaluated)
            acc + (*p - acc).max(TrackedValue::from(0.0))
        });

        let sum_exp = log_probs
            .iter()
            .fold(TrackedValue::from(0.0), |acc, p| acc + (*p - max_log_p).exp());

        let log_likelihood = max_log_p + sum_exp.ln();

        ctx.factor(auto(), log_likelihood)?;

        Ok(x)
    }
}

impl NutsBenchmarkModel for MultimodalModel {
    type Program = Self;

    fn name(&self) -> &str {
        "multimodal"
    }

    fn dimension(&self) -> usize {
        2
    }

    fn create_program(&self) -> Self::Program {
        self.clone()
    }

    fn adjust_nuts_config(&self, config: &mut NutsConfig) {
        // Multimodal needs very long warmup to find all modes
        config.warmup = 5000;
        config.max_tree_depth = 15; // Allow very deep trees for mode jumping
    }
}

impl MhBenchmarkModel for MultimodalModel {
    fn name(&self) -> &str {
        "multimodal"
    }

    fn dimension(&self) -> usize {
        2
    }

    fn create_closure(&self) -> Box<dyn Fn(&mut MCMCContext) -> Result<f64, ContextError> + Send + Sync> {
        let model = self.clone();
        Box::new(move |ctx| {
            use aleator_distributions::normal;

            // Parameters
            let x = ctx.sample(auto(), &normal(0.0, 15.0))?;
            let y = ctx.sample(auto(), &normal(0.0, 15.0))?;

            // Mixture of Gaussians
            let mut log_probs = Vec::new();

            // Mode 1
            let dist1 = (x + model.separation).powi(2) + y.powi(2);
            log_probs.push(-0.5 * dist1);

            // Mode 2
            let dist2 = (x - model.separation).powi(2) + y.powi(2);
            log_probs.push(-0.5 * dist2);

            // Mode 3
            if model.n_modes > 2 {
                let dist3 = x.powi(2) + (y - model.separation).powi(2);
                log_probs.push(-0.5 * dist3);
            }

            // Log-sum-exp
            let max_log_p = log_probs.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
            let sum_exp: f64 = log_probs.iter().map(|&p| (p - max_log_p).exp()).sum();
            let log_likelihood = max_log_p + sum_exp.ln();

            ctx.factor(auto(), log_likelihood)?;

            Ok(x)
        })
    }

    fn step_size(&self) -> f64 {
        2.0 // Larger for mode jumping
    }
}

// ============================================================================
// Factory Functions
// ============================================================================

/// Create all challenging models for MH benchmarking.
pub fn challenging_models_mh() -> Vec<Box<dyn MhBenchmarkModel>> {
    vec![
        Box::new(NealsFunnelModel::new(10)),
        Box::new(BananaModel::new()),
        Box::new(MultimodalModel::new()),
    ]
}
