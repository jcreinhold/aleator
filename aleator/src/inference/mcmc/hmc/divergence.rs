//! Divergence detection and tracking for HMC.
//!
//! This module provides structures and functionality for detecting and tracking
//! numerical divergences during HMC sampling. Divergences indicate that the
//! numerical integration has become unstable, often due to step sizes that are
//! too large or regions of high curvature in the posterior.

use aleator_core::backend::ComputeBackend;

/// Information about a divergent transition.
#[derive(Clone, Debug)]
#[allow(dead_code)] // Will be used in future for detailed diagnostics
pub struct DivergenceInfo<B: ComputeBackend> {
    /// The step number where divergence occurred (0-indexed).
    pub step_number: usize,
    /// The energy change that triggered the divergence.
    pub energy_change: B::Scalar,
    /// Position where divergence occurred (unconstrained space).
    pub position: Vec<B::Scalar>,
    /// Momentum at divergence.
    pub momentum: Vec<B::Scalar>,
    /// Whether this was a numerical instability (NaN/Inf) vs energy divergence.
    pub is_numerical: bool,
}

/// Type of divergence detected.
#[derive(Clone, Debug, PartialEq)]
pub enum DivergenceType {
    /// Energy exceeded the maximum allowed divergence threshold.
    EnergyDivergence {
        /// The actual energy change observed.
        energy_change: f64,
        /// The threshold that was exceeded.
        threshold: f64,
    },
    /// Numerical instability detected (NaN or Inf values).
    NumericalInstability {
        /// Description of what became invalid.
        details: String,
    },
}

impl DivergenceType {
    /// Check if this is a numerical instability.
    pub const fn is_numerical(&self) -> bool {
        matches!(self, Self::NumericalInstability { .. })
    }

    /// Get a human-readable description of the divergence.
    pub fn description(&self) -> String {
        match self {
            Self::EnergyDivergence {
                energy_change,
                threshold,
            } => {
                format!("Energy divergence: ΔH = {energy_change:.2} exceeded threshold {threshold:.2}")
            }
            Self::NumericalInstability { details } => {
                format!("Numerical instability: {details}")
            }
        }
    }
}

/// Result of a leapfrog integration that may have diverged.
#[derive(Debug)]
pub enum LeapfrogResult<B: ComputeBackend> {
    /// Integration completed successfully.
    Success(super::PhaseState<B>),
    /// Integration diverged.
    Diverged {
        /// The type of divergence.
        divergence_type: DivergenceType,
        /// The step where divergence occurred.
        step: usize,
        /// The last valid state before divergence (if available).
        last_valid_state: Option<super::PhaseState<B>>,
    },
}

impl<B: ComputeBackend> LeapfrogResult<B> {
    /// Check if the integration diverged.
    pub const fn is_diverged(&self) -> bool {
        matches!(self, Self::Diverged { .. })
    }

    /// Get the divergence type if integration diverged.
    pub const fn divergence_type(&self) -> Option<&DivergenceType> {
        match self {
            Self::Success(_) => None,
            Self::Diverged { divergence_type, .. } => Some(divergence_type),
        }
    }
}
