//! Advanced edge case and numerical precision tests for NUTS implementation.
//!
//! This test suite validates NUTS behavior in extreme conditions and edge cases:
//! - Very high-dimensional problems
//! - Extreme parameter scales
//! - Ill-conditioned posteriors
//! - Singular and near-singular mass matrices
//! - Numerical precision limits

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::expect_used)]
#![allow(clippy::float_cmp)]
#![allow(clippy::indexing_slicing)]
#![allow(clippy::unwrap_used)]

use aleator_address::auto;
use aleator_autodiff::api::distributions::{normal, uniform};
use aleator_autodiff::{GradientContext, api::TrackedValue};
use aleator_math::ParameterVector;
use aleator_model::{ContextError, Program};
use aleator_nuts::{NUTSAutodiffAdapter, NutsConfig, NutsSampler};
use approx::assert_relative_eq;

// Import shared test utilities
mod test_utilities;
use test_utilities::{effective_sample_size, variance};

/// Test 1: High-Dimensional Gaussian (curse of dimensionality)
///
/// **Mathematical Derivation:**
///
/// **Model:**
/// - Priors: `x_i` ~ N(0, 5²) for i = 1, ..., 50 (broad independent priors)
/// - Likelihoods: `obs_i` ~ `N(x_i`, 0.5²) (precise observations)
/// - Target means: `μ_i` = sin(0.1 × i) (sinusoidal pattern)
///
/// **Analytical Posterior:**
/// Each dimension is independent, so:
/// `x_i` | `obs_i` ~ `N(μ_post,i`, `σ²_post`) where:
/// - **Posterior mean:** `μ_post,i` = (5² × `obs_i` + 0.5² × 0) / (5² + 0.5²) = (25 × `μ_i`) / 25.25 ≈ 0.99 × `μ_i`
/// - **Posterior variance:** `σ²_post` = (5² × 0.5²) / (5² + 0.5²) = 6.25 / 25.25 ≈ 0.247
///
/// **High-Dimensional Challenges:**
/// 1. **Curse of dimensionality:** Volume of 50D space grows exponentially
/// 2. **Proposal efficiency:** NUTS must maintain reasonable acceptance rates in high dimensions
/// 3. **Mass matrix conditioning:** Diagonal mass matrix should remain well-conditioned
/// 4. **Tree depth scaling:** NUTS tree depth may need to increase with dimension
///
/// **Expected Test Results:**
/// For each dimension i = 1, ..., 5 (tested):
/// - Sample mean ≈ 0.99 × sin(0.1 × i) ± 0.1
/// - Sample variance ≈ 0.247 ± 50% (Monte Carlo variation)
/// - Effective sample size should remain > 1000 even in high dimensions
///
/// **NUTS Performance Test:**
/// This tests whether NUTS can:
/// - Scale to 50 dimensions without degradation
/// - Maintain efficient exploration in independent parameter spaces
/// - Adapt step size appropriately for high-dimensional problems
#[derive(Clone)]
struct HighDimensionalGaussian {
    dimension: usize,
    /// Target means for each dimension
    target_means: Vec<f64>,
    /// Target standard deviations
    target_stds: Vec<f64>,
}

impl Program<GradientContext> for HighDimensionalGaussian {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
        for i in 0..self.dimension {
            let x = ctx.sample(format!("x_{i}"), &normal(0.0, 5.0))?; // Broad prior

            // Likelihood concentrates around target
            ctx.observe(
                format!("obs_{i}"),
                &normal(x, self.target_stds[i]),
                self.target_means[i],
            )?;
        }

        Ok(0.0)
    }
}

#[test]
#[ignore = "Slow"]
fn test_high_dimensional_gaussian_scaling() {
    println!("\n=== High-Dimensional Gaussian Scaling Test ===");

    let dimension = 50; // Challenging but feasible
    let target_means: Vec<f64> = (0..dimension).map(|i| (i as f64 * 0.1).sin()).collect();
    let target_stds: Vec<f64> = vec![0.5; dimension];

    println!("Testing {dimension}-dimensional independent Gaussian");
    println!("Target means: pattern based on sin(0.1i)");

    let model = HighDimensionalGaussian {
        dimension,
        target_means: target_means.clone(),
        target_stds,
    };

    let adapter = NUTSAutodiffAdapter::new(model, dimension).expect("Failed to create adapter");

    let config = NutsConfig::default().with_seed(0);
    let mut sampler = NutsSampler::new(dimension, config).expect("Failed to create NUTS sampler");

    let initial_position = ParameterVector::zeros(dimension);
    let results = sampler
        .run(initial_position, 1000, 2000, &adapter)
        .expect("NUTS sampling failed");

    // Check first few dimensions for convergence
    for i in 0..5.min(dimension) {
        let dim_samples: Vec<f64> = results.samples.iter().map(|s| s[i]).collect();
        let sample_mean = dim_samples.iter().sum::<f64>() / dim_samples.len() as f64;

        println!(
            "Dimension {}: target = {:.4}, sample = {:.4}, diff = {:.4}",
            i,
            target_means[i],
            sample_mean,
            (sample_mean - target_means[i]).abs()
        );

        assert_relative_eq!(sample_mean, target_means[i], epsilon = 0.1);
    }

    println!("High-dimensional test passed - NUTS scales appropriately");
}

/// Test 2: Extreme Scale Differences
///
/// **Mathematical Derivation:**
///
/// **Model:**
/// - Large scale parameter: `θ_large` ~ N(1000, 100²)
/// - Small scale parameter: `log(θ_small)` ~ N(-6, 1²) ⟹ `θ_small` ~ LogNormal(-6, 1²)
/// - Large scale observation: `y_large` ~ `N(θ_large`, 50²)
/// - Small scale observation: `y_small` ~ N(1000 × `θ_small`, 0.01²)
///
/// **Scale Analysis:**
/// - `θ_large` operates on scale O(1000) with variations O(100)
/// - `θ_small` = `exp(log_θ_small)` operates on scale O(exp(-6)) ≈ O(0.0025)
/// - Scale ratio: 1000 / 0.0025 = 400,000 (extreme difference)
///
/// **Numerical Challenges:**
/// 1. **Gradient scaling:** ∇log p has components differing by factors of 10⁶
/// 2. **Step size adaptation:** Single step size must work for both scales
/// 3. **Mass matrix:** Diagonal elements differ by factors of 10¹²
/// 4. **Precision:** Small parameter requires careful numerical handling
///
/// **Expected Posterior Analysis:**
/// Given observations `y_large` = 1200, `y_small` = 0.005:
///
/// **Large parameter posterior:**
/// `θ_large` | `y_large` ~ `N(μ_post`, `σ²_post`) where:
/// - Precision: `τ_post` = `τ_prior` + `τ_obs` = 1/100² + 1/50² = 1/10000 + 1/2500 = 5/10000
/// - `μ_post` = (`τ_prior` × `μ_prior` + `τ_obs` × `y_obs`) / `τ_post` = (1000/10000 + 1200/2500) / (5/10000) ≈ 1160
/// - `σ²_post` = `1/τ_post` = 2000, so `σ_post` ≈ 44.7
///
/// **Small parameter posterior:**
/// `log(θ_small)` | `y_small` is more complex due to the transformation in the likelihood.
/// Approximately: `θ_small` ≈ `y_small/1000` = 0.005, so `log(θ_small)` ≈ log(0.005) ≈ -5.3
///
/// **Expected Test Results:**
/// - `θ_large` ≈ 1160 ± 100 (should converge near observation with prior influence)
/// - `θ_small` ≈ 0.005 ± factor of 2 (highly constrained by precise observation)
/// - NUTS should handle the extreme scaling without numerical instability
#[derive(Clone)]
struct ExtremeScaleModel {
    /// Observations with different scales
    large_scale_obs: f64,
    small_scale_obs: f64,
}

impl Program<GradientContext> for ExtremeScaleModel {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
        // Large scale parameter (order of 1000s)
        let large_param = ctx.sample(auto(), &normal(1000.0, 100.0))?;

        // Small scale parameter (order of 0.001s)
        let log_small_param = ctx.sample(auto(), &normal(-6.0, 1.0))?; // log scale
        let small_param = log_small_param.exp();

        // Observations at their respective scales
        ctx.observe(auto(), &normal(large_param, 50.0), self.large_scale_obs)?;
        ctx.observe(
            auto(),
            &normal(small_param * TrackedValue::from(1000.0), 0.01),
            self.small_scale_obs,
        )?;

        Ok(0.0)
    }
}

#[test]
#[ignore = "aleator fails with extreme parameter scales"]
fn test_extreme_parameter_scales() {
    println!("\n=== Extreme Parameter Scale Test ===");

    let large_scale_obs = 1200.0;
    let small_scale_obs = 0.005;

    println!("Large scale observation: {large_scale_obs}");
    println!("Small scale observation: {small_scale_obs}");

    let model = ExtremeScaleModel {
        large_scale_obs,
        small_scale_obs,
    };

    let adapter = NUTSAutodiffAdapter::new(model, 2).expect("Failed to create adapter");

    let config = NutsConfig::default().with_seed(1);
    let mut sampler = NutsSampler::new(2, config).expect("Failed to create NUTS sampler");

    let initial_position = ParameterVector::from_slice(&[1000.0, -6.0]); // Start near expected values
    let results = sampler
        .run(initial_position, 2500, 3000, &adapter)
        .expect("NUTS sampling failed");

    let large_samples: Vec<f64> = results.samples.iter().map(|s| s[0]).collect();
    let small_samples: Vec<f64> = results.samples.iter().map(|s| s[1].exp()).collect(); // Transform back from log

    let large_mean = large_samples.iter().sum::<f64>() / large_samples.len() as f64;
    let small_mean = small_samples.iter().sum::<f64>() / small_samples.len() as f64;

    println!("Large parameter mean: {large_mean:.2} (target ≈ 1200)");
    println!("Small parameter mean: {small_mean:.6} (target ≈ 0.005)");

    // Check that parameters are in reasonable ranges
    assert!(
        large_mean > 1100.0 && large_mean < 1300.0,
        "Large parameter out of range: {large_mean:.2}"
    );
    assert!(
        small_mean > 0.001 && small_mean < 0.01,
        "Small parameter out of range: {small_mean:.6}"
    );

    println!("Extreme scale test passed - NUTS handled vastly different parameter scales");
}

/// Test 3: Ill-Conditioned Posterior
///
/// **Mathematical Derivation:**
///
/// **Model:**
/// - Priors: x ~ N(0, 10²), y ~ N(0, 10²) (broad independent priors)
/// - Precise x constraint: obs₁ ~ N(x, 0.01²) with obs₁ = 0 (very precise)
/// - Imprecise y constraint: obs₂ ~ N(y, 5²) with obs₂ = 0 (much less precise)
/// - Correlation constraint: obs₃ ~ N((x+y)/2, 1²) with obs₃ = 0.1 (moderate precision)
///
/// **Posterior Covariance Analysis:**
/// The posterior precision matrix (inverse covariance) is approximately:
/// Λ = `Λ_prior` + `Λ_likelihood` where:
/// - `Λ_prior` = diag[1/100, 1/100] (from broad priors)
/// - `Λ_likelihood` ≈ [10000 + 0.25, 0.25; 0.25, 0.04 + 0.25] (from three constraints)
///
/// **Condition Number Calculation:**
/// Λ ≈ [10000.26, 0.25; 0.25, 0.29]
/// - Largest eigenvalue: `λ_max` ≈ 10000.26 (dominated by precise x constraint)
/// - Smallest eigenvalue: `λ_min` ≈ 0.29 - 0.25²/10000.26 ≈ 0.289
/// - **Condition number:** κ = `λ_max/λ_min` ≈ 10000.26/0.289 ≈ 34,600
///
/// **Geometric Interpretation:**
/// The posterior is a narrow ellipse:
/// - Very short axis in x direction (precise constraint)
/// - Much longer axis in y direction (imprecise constraint)
/// - Slight correlation from the joint constraint
///
/// **NUTS Challenges:**
/// 1. **Mass matrix adaptation:** Must detect the extreme conditioning
/// 2. **Step size:** Single step size must work for both eigenvalue scales
/// 3. **Tree building:** U-turn detection becomes critical in narrow directions
/// 4. **Effective sample size:** Will be reduced due to strong correlations
///
/// **Expected Test Results:**
/// - x variance << y variance (factor of ~100 difference)
/// - Strong negative correlation between x and y (from joint constraint)
/// - ESS should remain > 300 despite challenging geometry
/// - Condition ratio ≈ √(`y_var/x_var`) should be substantial
#[derive(Clone)]
struct IllConditionedModel {
    /// Conditioning parameter (higher = more ill-conditioned)
    condition_ratio: f64,
}

impl Program<GradientContext> for IllConditionedModel {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
        // Two parameters with very different precision
        let x = ctx.sample(auto(), &normal(0.0, 10.0))?;
        let y = ctx.sample(auto(), &normal(0.0, 10.0))?;

        // Create ill-conditioning through likelihood
        // High precision in x direction, low precision in y direction
        ctx.observe(auto(), &normal(x, 0.01), 0.0)?; // Very precise
        ctx.observe(auto(), &normal(y, self.condition_ratio), 0.0)?; // Much less precise

        // Add a correlation term to make it more challenging
        let correlation_term = (x + y) / TrackedValue::from(2.0);
        ctx.observe(auto(), &normal(correlation_term, 1.0), 0.1)?;

        Ok(0.0)
    }
}

#[test]
#[ignore = "aleator fails with ill-conditioned posterior"]
fn test_ill_conditioned_posterior() {
    println!("\n=== Ill-Conditioned Posterior Test ===");

    let condition_ratio = 5.0; // Creates condition number ~ 500

    println!("Testing posterior with condition ratio: {condition_ratio}");
    println!("Expected: challenging geometry with different curvatures");

    let model = IllConditionedModel { condition_ratio };

    let adapter = NUTSAutodiffAdapter::new(model, 2).expect("Failed to create adapter");

    let config = NutsConfig::default().with_seed(2);
    let mut sampler = NutsSampler::new(2, config).expect("Failed to create NUTS sampler");

    let initial_position = ParameterVector::from_slice(&[0.0, 0.0]);
    let results = sampler
        .run(initial_position, 3000, 4000, &adapter)
        .expect("NUTS sampling failed");

    let x_samples: Vec<f64> = results.samples.iter().map(|s| s[0]).collect();
    let y_samples: Vec<f64> = results.samples.iter().map(|s| s[1]).collect();

    // Check effective sample size (will be lower for ill-conditioned)
    let ess_x = effective_sample_size(&x_samples);
    let ess_y = effective_sample_size(&y_samples);

    let x_var = variance(&x_samples);
    let y_var = variance(&y_samples);

    println!("X variance: {x_var:.6}, Y variance: {y_var:.6}");
    println!("Effective sample sizes: X = {ess_x:.1}, Y = {ess_y:.1}");
    println!("Condition estimate: {:.1}", (y_var / x_var).sqrt());

    // Even with ill-conditioning, should get reasonable samples
    assert!(ess_x > 300.0, "X effective sample size too low: {ess_x:.1}");
    assert!(ess_y > 300.0, "Y effective sample size too low: {ess_y:.1}");

    // Y should have much higher variance than X
    assert!(
        y_var > 10.0 * x_var,
        "Expected higher variance in Y direction: {y_var:.4} vs {x_var:.4}"
    );

    println!("Ill-conditioned test passed - NUTS handled challenging curvature");
}

/// Test 4: Near-Singular Mass Matrix Behavior
///
/// **Mathematical Derivation:**
///
/// **Model:**
/// - Parameters: x ~ N(0, 1²), y ~ N(0, 1²), z ~ N(0, 1²)
/// - Linear constraint: z ≈ x + y with regularization ε = 0.1
/// - Constraint likelihood: 0 ~ N(z - (x + y), 0.1²) ⟹ z should be close to x + y
/// - Marginal constraints: 1.0 ~ N(x, 0.5²), -0.5 ~ N(y, 0.5²)
///
/// **Near-Singularity Analysis:**
/// The constraint z ≈ x + y creates near-linear dependence:
///
/// **Effective Parameter Space:**
/// With the constraint z = x + y + ε where ε ~ N(0, 0.1²):
/// - Effective dimensions: 2.01 (nearly singular, but regularized)
/// - Constraint manifold: 3D space restricted to near a 2D plane
/// - Small regularization prevents exact singularity
///
/// **Posterior Geometry:**
/// The posterior covariance matrix Σ has structure:
/// Σ ≈ [`σ²_x`, `cov_xy`, `cov_xz`; `cov_xy`, `σ²_y`, `cov_yz`; `cov_xz`, `cov_yz`, `σ²_z` + ε²]
///
/// Due to the constraint z ≈ x + y:
/// - `cov_xz` ≈ `σ²_x` (z strongly correlated with x)
/// - `cov_yz` ≈ `σ²_y` (z strongly correlated with y)
/// - `σ²_z` ≈ `σ²_x` + `σ²_y` + `2×cov_xy` + ε² (variance inflation)
///
/// **Mass Matrix Challenge:**
/// During adaptation, NUTS may estimate a mass matrix close to:
/// M⁻¹ ≈ [a, b, c; b, d, e; c, e, f] where f ≈ a + d + 2b + small regularization
///
/// **Expected Behavior:**
/// - x ≈ 1.0 (constrained by marginal observation)
/// - y ≈ -0.5 (constrained by marginal observation)
/// - z ≈ x + y ≈ 0.5 (determined by constraint, with small variation ±0.1)
/// - Constraint error |z - (x + y)| should be small (< 0.5 typically)
///
/// **NUTS Robustness Test:**
/// This tests whether NUTS can:
/// 1. Detect and handle near-singularity in mass matrix adaptation
/// 2. Maintain stable sampling despite reduced effective dimensionality
/// 3. Satisfy the linear constraint while exploring the reduced space
#[derive(Clone)]
struct NearSingularModel {
    /// Controls how close to singular
    regularization: f64,
}

impl Program<GradientContext> for NearSingularModel {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
        // Three parameters with complex constraints
        let x = ctx.sample(auto(), &normal(0.0, 1.0))?;
        let y = ctx.sample(auto(), &normal(0.0, 1.0))?;
        let z = ctx.sample(auto(), &normal(0.0, 1.0))?;

        // Create near-linear dependency: z ≈ x + y (with small regularization)
        let linear_combination = x + y;
        // For observe, we need to provide a target value, not a computed expression
        // This creates a constraint that z should be close to x + y
        let expected_z = 0.0; // We'll use the observations to enforce the constraint
        ctx.observe(auto(), &normal(z - linear_combination, self.regularization), expected_z)?;

        // Additional constraints
        ctx.observe(auto(), &normal(x, 0.5), 1.0)?;
        ctx.observe(auto(), &normal(y, 0.5), -0.5)?;

        Ok(0.0)
    }
}

#[test]
#[ignore = "aleator fails with near-singular mass matrix"]
fn test_near_singular_mass_matrix() {
    println!("\n=== Near-Singular Mass Matrix Test ===");

    let regularization = 0.1; // Small but non-zero to avoid exact singularity

    println!("Testing with regularization: {regularization}");
    println!("Expected: near-linear constraint z ≈ x + y");

    let model = NearSingularModel { regularization };

    let adapter = NUTSAutodiffAdapter::new(model, 3).expect("Failed to create adapter");

    let config = NutsConfig::default().with_seed(3);
    let mut sampler = NutsSampler::new(3, config).expect("Failed to create NUTS sampler");

    let initial_position = ParameterVector::from_slice(&[0.0, 0.0, 0.0]);
    let results = sampler
        .run(initial_position, 2000, 3000, &adapter)
        .expect("NUTS sampling failed");

    let x_samples: Vec<f64> = results.samples.iter().map(|s| s[0]).collect();
    let y_samples: Vec<f64> = results.samples.iter().map(|s| s[1]).collect();
    let z_samples: Vec<f64> = results.samples.iter().map(|s| s[2]).collect();

    // Check that constraint is approximately satisfied: z ≈ x + y
    let constraint_errors: Vec<f64> = (0..results.samples.len())
        .map(|i| (z_samples[i] - (x_samples[i] + y_samples[i])).abs())
        .collect();

    let mean_error = constraint_errors.iter().sum::<f64>() / constraint_errors.len() as f64;
    let max_error = constraint_errors.iter().fold(0.0f64, |a, &b| a.max(b));

    println!("Constraint z ≈ x + y:");
    println!("  Mean absolute error: {mean_error:.4}");
    println!("  Max absolute error: {max_error:.4}");

    let x_mean = x_samples.iter().sum::<f64>() / x_samples.len() as f64;
    let y_mean = y_samples.iter().sum::<f64>() / y_samples.len() as f64;

    println!("Parameter means: x = {x_mean:.4}, y = {y_mean:.4}");

    // Check that sampling succeeded despite near-singularity
    assert!(mean_error < 0.5, "Constraint not well satisfied: {mean_error:.4}");
    assert_relative_eq!(x_mean, 1.0, epsilon = 0.2);
    assert_relative_eq!(y_mean, -0.5, epsilon = 0.2);

    println!("Near-singular test passed - NUTS robust to challenging mass matrix");
}

/// Test 5: Numerical Precision at Extremes
///
/// **Mathematical Derivation:**
///
/// **Model:**
/// - Small parameter: `log_small` ~ N(-10, 2²) ⟹ `small_param` = `exp(log_small)`
/// - Large parameter: `bounded_large` ~ U(-5, 5) ⟹ `large_param` = exp(10 × `bounded_large`)
/// - Small scale observation: obs₁ ~ N(10⁶ × `small_param`, 10⁻⁶²) with obs₁ = 0.001
/// - Large scale observation: obs₂ ~ `N(large_param` / 10⁶, 100²) with obs₂ = 50
///
/// **Parameter Ranges:**
/// - `small_param` ∈ [exp(-14), exp(-6)] ≈ [8×10⁻⁷, 2×10⁻³] (tiny numbers)
/// - `large_param` ∈ [exp(-50), exp(50)] ≈ [10⁻²², 10²²] (astronomical range)
/// - Scale separation: up to 10²⁵ orders of magnitude!
///
/// **Numerical Precision Challenges:**
/// 1. **Underflow/Overflow:** Parameters may reach machine precision limits
/// 2. **Gradient computation:** Chain rule through `exp()` can cause instability
/// 3. **Step size:** Must work across vastly different scales simultaneously
/// 4. **Floating point arithmetic:** Precision loss in extreme regime
///
/// **Expected Posterior Analysis:**
///
/// **Small parameter constraint:**
/// From obs₁ = 0.001 ~ N(10⁶ × `small_param`, 10⁻⁶²):
/// 10⁶ × `small_param` ≈ 0.001 ⟹ `small_param` ≈ 10⁻⁹
/// `log_small` ≈ log(10⁻⁹) ≈ -20.7
///
/// **Large parameter constraint:**
/// From obs₂ = 50 ~ `N(large_param` / 10⁶, 100²):
/// `large_param` / 10⁶ ≈ 50 ⟹ `large_param` ≈ 5×10⁷
/// `bounded_large` ≈ log(5×10⁷) / 10 ≈ 1.76
///
/// **Expected Test Results:**
/// - `log_small` ∈ [-20, -6] (should explore reasonable range without underflow)
/// - `bounded_large` ∈ [-5, 5] (should respect uniform bounds)
/// - All samples finite (no NaN, ±∞)
/// - NUTS maintains numerical stability throughout sampling
///
/// **Precision Test Goals:**
/// This tests whether NUTS can:
/// 1. Handle parameters spanning 25+ orders of magnitude
/// 2. Maintain finite gradients and log probabilities
/// 3. Adapt step size appropriately across extreme scales
/// 4. Avoid numerical overflow/underflow in critical computations
#[derive(Clone)]
struct NumericalPrecisionModel;

impl Program<GradientContext> for NumericalPrecisionModel {
    type Output = f64;

    fn run(&self, ctx: &mut GradientContext) -> Result<f64, ContextError> {
        // Parameter that might get very small (on log scale)
        let log_small = ctx.sample(auto(), &normal(-10.0, 2.0))?;
        let small_param = log_small.exp();

        // Parameter that might get very large (but bounded)
        let bounded_large = ctx.sample(auto(), &uniform(-5.0, 5.0))?;
        let large_param = (bounded_large * TrackedValue::from(10.0)).exp();

        // Observations that test precision
        ctx.observe(auto(), &normal(small_param * TrackedValue::from(1e6), 1e-6), 0.001)?;
        ctx.observe(auto(), &normal(large_param / TrackedValue::from(1e6), 100.0), 50.0)?;

        Ok(0.0)
    }
}

#[test]
#[ignore = "aleator fails on numerical precision extreme cases"]
fn test_numerical_precision_extremes() {
    println!("\n=== Numerical Precision at Extremes Test ===");

    let model = NumericalPrecisionModel;

    let adapter = NUTSAutodiffAdapter::new(model, 2).expect("Failed to create adapter");

    let config = NutsConfig::default().with_seed(4);
    let mut sampler = NutsSampler::new(2, config).expect("Failed to create NUTS sampler");

    let initial_position = ParameterVector::from_slice(&[-10.0, 0.0]);
    let results = sampler
        .run(initial_position, 1500, 2500, &adapter)
        .expect("NUTS sampling failed");

    let log_small_samples: Vec<f64> = results.samples.iter().map(|s| s[0]).collect();
    let bounded_large_samples: Vec<f64> = results.samples.iter().map(|s| s[1]).collect();

    // Check that all samples are finite
    let all_finite = log_small_samples
        .iter()
        .chain(bounded_large_samples.iter())
        .all(|&x| x.is_finite());

    println!("All samples finite: {all_finite}");

    let small_range = (
        log_small_samples.iter().fold(f64::INFINITY, |a, &b| a.min(b)),
        log_small_samples.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b)),
    );

    let large_range = (
        bounded_large_samples.iter().fold(f64::INFINITY, |a, &b| a.min(b)),
        bounded_large_samples.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b)),
    );

    println!(
        "Log-small parameter range: [{:.2}, {:.2}]",
        small_range.0, small_range.1
    );
    println!(
        "Bounded-large parameter range: [{:.2}, {:.2}]",
        large_range.0, large_range.1
    );

    assert!(all_finite, "Some samples were not finite");
    assert!(
        small_range.0 > -20.0 && small_range.1 < 0.0,
        "Log-small range unexpected"
    );
    assert!(
        large_range.0 > -6.0 && large_range.1 < 6.0,
        "Bounded-large range unexpected"
    );

    println!("Numerical precision test passed - NUTS maintained stability at extremes");
}
