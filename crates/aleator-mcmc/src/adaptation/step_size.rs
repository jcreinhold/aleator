//! Automatic tuning for adaptive MCMC.
//!
//! This module provides automatic step size finding, dual averaging adaptation,
//! and smart initialization to maximize MCMC efficiency without manual tuning.

use crate::adaptation::{AdaptiveMode, run_adaptive_chain};
use crate::api::config::MCMCConfig;
use crate::api::error::InferenceError;
use crate::sampling::context::MCMCContext;
use aleator_core::ContextError;
use std::sync::atomic::AtomicUsize;
use tracing::{debug, info, trace};

/// Target acceptance rate for multivariate proposals (Roberts & Rosenthal 2001)
const TARGET_ACCEPTANCE: f64 = 0.234;

/// Tolerance for acceptance rate targeting
#[allow(dead_code)] // Used in acceptance rate validation
const ACCEPTANCE_TOLERANCE: f64 = 0.05;

/// Configuration for automatic tuning
#[derive(Debug, Clone)]
pub struct AutoTuningConfig {
    /// Number of iterations for pilot runs
    pub pilot_iterations: usize,
    /// Minimum step size to try
    pub min_step_size: f64,
    /// Maximum step size to try
    pub max_step_size: f64,
    /// Number of step sizes to try in initial grid search
    pub n_step_sizes: usize,
    /// Whether to use dual averaging
    pub use_dual_averaging: bool,
    /// Dual averaging target acceptance rate
    pub target_acceptance: f64,
    /// Dual averaging shrinkage parameter
    pub shrinkage_target: f64,
    /// Dual averaging relaxation exponent
    pub relaxation_exponent: f64,
}

impl Default for AutoTuningConfig {
    fn default() -> Self {
        Self {
            pilot_iterations: 100,
            min_step_size: 1e-4,
            max_step_size: 10.0,
            n_step_sizes: 5,
            use_dual_averaging: true,
            target_acceptance: TARGET_ACCEPTANCE,
            shrinkage_target: 0.05,    // From Hoffman & Gelman 2014
            relaxation_exponent: 0.75, // From Hoffman & Gelman 2014
        }
    }
}

/// Find optimal initial step size using pilot runs.
///
/// This runs short pilot chains with different step sizes and finds the one
/// that gives acceptance rate closest to the target.
///
/// # Errors
///
/// Returns `InferenceError` if:
/// - Initial program execution fails
/// - No parameters are found in the model
/// - Pilot chain execution fails
/// - No valid step sizes produce reasonable acceptance rates
pub fn find_optimal_step_size<F>(
    program: &F,
    config: &MCMCConfig,
    tuning_config: &AutoTuningConfig,
) -> Result<f64, InferenceError>
where
    F: Fn(&mut MCMCContext) -> Result<f64, ContextError> + Send + Sync,
{
    info!("Starting automatic step size tuning");

    // Create pilot config with short runs
    let pilot_config = MCMCConfig::new()
        .chains(1)
        .warmup(0)
        .samples(tuning_config.pilot_iterations)
        .seed(config.seed);

    // Generate log-spaced step sizes to try
    let log_min = tuning_config.min_step_size.ln();
    let log_max = tuning_config.max_step_size.ln();
    let log_range = log_max - log_min;

    let mut best_step_size = 0.1; // Default fallback
    let mut best_distance = f64::INFINITY;

    for i in 0..tuning_config.n_step_sizes {
        let log_step =
            (i as f64 / tuning_config.n_step_sizes.saturating_sub(1).max(1) as f64).mul_add(log_range, log_min);
        let step_size = log_step.exp();

        trace!("Trying step size: {:.6}", step_size);

        // Run pilot chain
        let adaptive_mode = AdaptiveMode::RAM(None); // Use default RAM for auto-tuning
        let result = run_adaptive_chain(
            program,
            &pilot_config,
            step_size,
            0,
            None::<&AtomicUsize>,
            &adaptive_mode,
        );

        match result {
            Ok((_, _, acceptance_rate)) => {
                let distance = (acceptance_rate - tuning_config.target_acceptance).abs();
                debug!(
                    "Step size {:.6}: acceptance rate {:.3}, distance {:.3}",
                    step_size, acceptance_rate, distance
                );

                if distance < best_distance {
                    best_distance = distance;
                    best_step_size = step_size;
                }

                // Early exit if we're close enough
                if distance < ACCEPTANCE_TOLERANCE {
                    info!("Found near-optimal step size: {:.6}", step_size);
                    return Ok(step_size);
                }
            }
            Err(e) => {
                debug!("Pilot run failed with step size {:.6}: {:?}", step_size, e);
                // Continue trying other step sizes
            }
        }
    }

    // If we didn't find a perfect match, refine using binary search
    if best_distance > ACCEPTANCE_TOLERANCE {
        best_step_size = refine_step_size_binary_search(program, &pilot_config, best_step_size, tuning_config)?;
    }

    info!("Selected initial step size: {:.6}", best_step_size);
    Ok(best_step_size)
}

/// Refine step size using binary search to get closer to target acceptance.
#[allow(dead_code)] // Helper for find_optimal_step_size
fn refine_step_size_binary_search<F>(
    program: &F,
    pilot_config: &MCMCConfig,
    initial_guess: f64,
    tuning_config: &AutoTuningConfig,
) -> Result<f64, InferenceError>
where
    F: Fn(&mut MCMCContext) -> Result<f64, ContextError> + Send + Sync,
{
    let mut low = initial_guess / 4.0;
    let mut high = initial_guess * 4.0;
    let mut best_step = initial_guess;

    // Binary search for better step size
    for _ in 0..5 {
        let mid = f64::midpoint(low, high);

        let adaptive_mode = AdaptiveMode::RAM(None); // Use default RAM for auto-tuning
        let result = run_adaptive_chain(program, pilot_config, mid, 0, None::<&AtomicUsize>, &adaptive_mode);

        if let Ok((_, _, acceptance_rate)) = result {
            if (acceptance_rate - tuning_config.target_acceptance).abs() < ACCEPTANCE_TOLERANCE {
                return Ok(mid);
            }

            if acceptance_rate < tuning_config.target_acceptance {
                // Acceptance too low, decrease step size
                high = mid;
            } else {
                // Acceptance too high, increase step size
                low = mid;
            }
            best_step = mid;
        } else {
            // If it fails, try smaller step size
            high = mid;
        }
    }

    Ok(best_step)
}

/// Simple step size adaptation state for Metropolis-Hastings.
///
/// Uses Robbins-Monro style adaptation to achieve target acceptance rate.
/// This is more appropriate for MH than dual averaging (which is for HMC/NUTS).
#[derive(Debug, Clone)]
#[allow(dead_code)] // Placeholder for dual averaging implementation
pub struct StepSizeAdapter {
    /// Current log step size
    pub log_step_size: f64,
    /// Smoothed log step size
    pub log_step_size_bar: f64,
    /// Accumulated acceptance probabilities
    pub h_bar: f64,
    /// Iteration counter
    pub iteration: usize,
    /// Shrinkage target (log step size to shrink towards)
    pub mu: f64,
    /// Target acceptance rate
    pub delta: f64,
    /// Relaxation exponent
    pub gamma: f64,
    /// Stability parameter
    pub kappa: f64,
    /// Adaptation start iteration
    pub t0: f64,
}

impl StepSizeAdapter {
    /// Create new step size adapter with initial step size.
    pub fn new(initial_step_size: f64, config: &AutoTuningConfig) -> Self {
        let log_step_size = initial_step_size.ln();
        Self {
            log_step_size,
            log_step_size_bar: log_step_size,
            h_bar: 0.0,
            iteration: 0,
            mu: log_step_size, // Center around initial
            delta: config.target_acceptance,
            gamma: 0.66, // Robbins-Monro convergence rate
            kappa: 0.75,
            t0: 10.0, // Stabilization parameter
        }
    }

    /// Update step size based on acceptance probability.
    pub fn update(&mut self, acceptance_prob: f64) {
        self.iteration = self.iteration.saturating_add(1);
        let m = self.iteration as f64;

        // Robbins-Monro style update
        // Learning rate decreases as 1/(iteration + t0)^gamma
        let learning_rate = 1.0 / (m + self.t0).powf(self.gamma);

        // Update based on deviation from target
        let error = acceptance_prob - self.delta;
        self.log_step_size += learning_rate * error;

        // Constrain to reasonable range
        self.log_step_size = self.log_step_size.clamp(-10.0, 2.0);

        // Update smoothed estimate
        let smooth_rate = 1.0 / (m + 1.0).sqrt();
        self.log_step_size_bar = (1.0 - smooth_rate).mul_add(self.log_step_size_bar, smooth_rate * self.log_step_size);
    }

    /// Get current step size.
    pub fn step_size(&self) -> f64 {
        self.log_step_size.exp()
    }

    /// Get final adapted step size (use after warmup).
    pub fn final_step_size(&self) -> f64 {
        self.log_step_size_bar.exp()
    }
}

/// Smart initialization based on initial samples.
///
/// This estimates reasonable starting values for step size and covariance
/// based on a quick analysis of the parameter space.
///
/// # Errors
///
/// Returns `InferenceError` if:
/// - The short initialization chain fails to run
/// - No parameters are found in the results
/// - Parameter variance calculation fails
#[allow(dead_code)] // Advanced initialization strategy
pub fn smart_initialization<F>(program: &F, config: &MCMCConfig) -> Result<(f64, Vec<f64>), InferenceError>
where
    F: Fn(&mut MCMCContext) -> Result<f64, ContextError> + Send + Sync,
{
    info!("Running smart initialization");

    // Run very short chain to estimate scales
    let init_config = MCMCConfig::new().chains(1).warmup(0).samples(50).seed(config.seed);

    let adaptive_mode = AdaptiveMode::RAM(None); // Use default RAM for auto-tuning
    let (_samples, param_samples, _) = run_adaptive_chain(
        program,
        &init_config,
        0.1, // Initial guess
        0,
        None::<&AtomicUsize>,
        &adaptive_mode,
    )?;

    // Estimate scales from samples
    let mut scales = Vec::new();
    for (_, param_vec) in param_samples {
        if param_vec.is_empty() {
            scales.push(1.0);
            continue;
        }

        // Compute standard deviation
        let mean = param_vec.iter().sum::<f64>() / param_vec.len() as f64;
        let variance =
            param_vec.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / param_vec.len().saturating_sub(1).max(1) as f64;
        let scale = variance.sqrt().max(1e-6);
        scales.push(scale);
    }

    // Initial step size based on smallest scale
    let min_scale = scales.iter().copied().fold(f64::INFINITY, f64::min);
    let step_size = 0.1 * min_scale;

    info!(
        "Smart initialization: step_size={:.6}, scales={:?}",
        step_size,
        scales.iter().take(5).collect::<Vec<_>>()
    );

    Ok((step_size, scales))
}

/// Check if warmup should continue based on adaptation stability.
#[allow(dead_code)] // Adaptive warmup extension logic
pub fn should_extend_warmup(acceptance_rates: &[f64], window_size: usize) -> bool {
    if acceptance_rates.len() < (window_size << 1) {
        return false; // Not enough data
    }

    // Compare recent window to previous window
    let n = acceptance_rates.len();
    let recent_start = n.saturating_sub(window_size);
    let previous_start = n.saturating_sub(window_size << 1);

    let recent_mean = acceptance_rates
        .get(recent_start..)
        .map_or(0.5, |slice| slice.iter().sum::<f64>() / window_size as f64);
    let previous_mean = acceptance_rates
        .get(previous_start..recent_start)
        .map_or(0.5, |slice| slice.iter().sum::<f64>() / window_size as f64);

    // Check if still changing significantly
    let change = (recent_mean - previous_mean).abs();
    let unstable = change > 0.02; // 2% change threshold

    if unstable {
        debug!(
            "Warmup unstable: recent acceptance {:.3}, previous {:.3}, change {:.3}",
            recent_mean, previous_mean, change
        );
    }

    unstable
}
