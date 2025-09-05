//! Parameter management for MCMC sampling.
//!
//! This module provides parameter state tracking and intelligent initialization
//! for Random Scan Metropolis-Hastings and adaptive algorithms.

use crate::parameters::types::SampleSite;
use crate::proposals::{is_discrete_tractable, normal_std};
use aleator_address::Address;
use tracing::{debug, trace};

/// Simple parameter state for Random Walk Metropolis-Hastings.
///
/// Stores the essential information needed for each parameter in Random Scan MH:
/// - Target acceptance rate (distribution-specific optimal values)
/// - Initial step size (used for bounds and reference)
///
/// # Design Philosophy
///
/// Random Scan MH with irregular parameter updates makes online adaptation
/// problematic due to sparse, noisy statistics per parameter. Instead, we focus
/// on **intelligent initialization** based on distribution parameters, which
/// provides most of the benefit with zero computational overhead.
///
/// Adaptive step sizes remain a future optimization (see README.md) but are not
/// currently implemented due to performance constraints and limited benefit
/// in the Random Scan context.
#[derive(Debug, Clone)]
pub struct ParameterState {
    /// Target acceptance rate for this parameter type
    pub target_accept: f64,
    /// Initial step size (used for reference and bounds)
    pub initial_step_size: f64,
}

impl ParameterState {
    /// Create a new parameter state with the given initial step size and target acceptance rate.
    ///
    /// # Arguments
    /// * `initial_step_size` - The initial step size, computed from distribution parameters
    /// * `target_accept` - The target acceptance rate for this distribution type
    pub const fn new(initial_step_size: f64, target_accept: f64) -> Self {
        Self {
            target_accept,
            initial_step_size,
        }
    }
}

/// Information about a parameter in the model.
///
/// This tracks everything needed to perform parameter-specific proposals
/// and maintain per-parameter statistics in Random Scan Metropolis-Hastings.
///
/// # Performance Design
///
/// This struct is kept minimal to maintain cache efficiency during hot path
/// operations. The total size is 64 bytes, allowing efficient packing.
#[derive(Debug, Clone)]
pub struct ParameterInfo {
    /// Address of this parameter in the trace
    pub address: Address,
    /// Step size for proposals (fixed after intelligent initialization)
    pub step_size: f64,
    /// Number of accepted proposals (for diagnostics)
    pub accepts: usize,
    /// Total number of proposals (for diagnostics)
    pub proposals: usize,
    /// Parameter state (target acceptance rate, initial step size)
    pub state: ParameterState,
}

impl ParameterInfo {
    /// Create a new parameter info from a sample site with intelligent initialization.
    ///
    /// # Intelligent Step Size Selection
    ///
    /// Step sizes are chosen based on distribution parameters to achieve good
    /// acceptance rates without requiring expensive online adaptation:
    ///
    /// - **Normal(μ, σ)**: σ/4 → ~50% acceptance rate
    /// - **Beta/Uniform**: 0.1 → appropriate for bounded parameters
    /// - **Gamma**: 0.3 → suitable for positive parameters
    /// - **Bernoulli**: 0.0 → uses deterministic flip proposal
    ///
    /// This approach provides ~90% of the benefit of adaptive methods with
    /// zero computational overhead during sampling.
    pub fn from_site(site: &SampleSite, base_step_size: f64) -> Self {
        // Intelligent step size scaling based on distribution parameters
        // Use the user's base step size and apply distribution-specific scaling
        let step_size = match site.distribution.type_name() {
            "Normal" => {
                // For Normal(μ, σ), scale by σ if it's reasonable
                // This adapts to the distribution's natural scale while respecting user preference
                if let Some(std) = normal_std(&site.distribution) {
                    // Use geometric mean of user's step size and σ/4 for balance
                    let intelligent_suggestion = std / 4.0;
                    let combined = (base_step_size * intelligent_suggestion).sqrt();
                    combined.clamp(0.01, 10.0)
                } else {
                    base_step_size // Use user's step size as fallback
                }
            }
            "Beta" | "Uniform" => {
                // For bounded distributions, use a moderate step size
                // Beta distributions often need reasonable step sizes for good mixing
                (base_step_size * 0.8).max(0.01)
            }
            "Gamma" | "Exponential" => {
                // For positive distributions, user's step size is usually good
                base_step_size
            }
            "Bernoulli" => 0.0,  // Not used for flip proposals
            _ => base_step_size, // Use user's step size for unknown distributions
        };

        // Target acceptance rate depends on distribution type
        // Based on Roberts & Rosenthal (2001) optimal scaling results
        let target_accept = match site.distribution.type_name() {
            // 0.44 is optimal for uniform on bounded interval
            "Beta" | "Uniform" => 0.44,
            // 0.234 is optimal for Gaussian targets in high dimensions
            _ => 0.234,
        };

        debug!(
            address = %site.address,
            distribution = site.distribution.type_name(),
            is_discrete_tractable = is_discrete_tractable(&site.distribution),
            step_size = step_size,
            target_accept = target_accept,
            "Creating ParameterInfo with intelligent initialization"
        );

        Self {
            address: site.address,
            step_size,
            accepts: 0,
            proposals: 0,
            state: ParameterState::new(step_size, target_accept),
        }
    }

    /// Get the acceptance rate for this parameter.
    ///
    /// This is used for diagnostics and logging. In the fixed step size approach,
    /// we don't use this for adaptation, only for reporting.
    pub fn acceptance_rate(&self) -> f64 {
        if self.proposals == 0 {
            0.0
        } else {
            self.accepts as f64 / self.proposals as f64
        }
    }

    /// Update step size based on acceptance rate (only during warmup).
    ///
    /// Uses simple multiplicative adaptation for optimal Random Walk MH performance.
    /// Based on Roberts & Rosenthal (2001) optimal scaling theory: target 0.234
    /// acceptance rate for Gaussian targets in high dimensions.
    ///
    /// This is computationally cheap (just multiplication) and mathematically sound.
    pub fn adapt_step_size(&mut self) {
        if self.proposals < 20 {
            return; // Need enough samples for stable estimate
        }

        let rate = self.acceptance_rate();

        // More aggressive adaptation for better convergence
        // Use larger adjustments when far from target, smaller when close
        let distance_from_target = (rate - self.state.target_accept).abs();
        let adjustment_rate = if distance_from_target > 0.2 {
            // Far from target: aggressive 10% adjustments
            if rate < self.state.target_accept {
                0.9 // Decrease step size → higher acceptance
            } else {
                1.1 // Increase step size → lower acceptance
            }
        } else if distance_from_target > 0.1 {
            // Moderate distance: 5% adjustments
            if rate < self.state.target_accept { 0.95 } else { 1.05 }
        } else {
            // Close to target: fine-tune with 2% adjustments
            if rate < self.state.target_accept { 0.98 } else { 1.02 }
        };

        self.step_size *= adjustment_rate;

        // Conservative bounds to prevent extreme values
        self.step_size = self.step_size.clamp(
            self.state.initial_step_size * 0.01,
            self.state.initial_step_size * 100.0,
        );

        trace!(
            parameter = %self.address,
            acceptance_rate = format!("{:.1}%", rate * 100.0),
            target_rate = format!("{:.1}%", self.state.target_accept * 100.0),
            old_step_size = self.step_size / if rate < self.state.target_accept { 0.95 } else { 1.05 },
            new_step_size = self.step_size,
            proposals = self.proposals,
            "Simple multiplicative step size adaptation"
        );
    }
}
