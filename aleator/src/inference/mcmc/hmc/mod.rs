//! Hamiltonian Monte Carlo (HMC) implementation.
//!
//! This module provides a symplectic leapfrog integrator for HMC and NUTS algorithms.
//! All modules require the burn-backend feature since they depend on GradientBackend.

/// HMC sampler that implements MCMCSampler trait
pub mod sampler;

/// Energy conservation diagnostics for HMC.
#[cfg(feature = "burn-backend")]
pub mod energy;
/// Symplectic leapfrog integrator for Hamiltonian dynamics.
#[cfg(feature = "burn-backend")]
pub mod leapfrog;
/// Mass matrix management for HMC momentum distribution.
#[cfg(feature = "burn-backend")]
pub mod mass_matrix;
/// Phase space state representation for HMC.
#[cfg(feature = "burn-backend")]
pub mod state;

#[cfg(feature = "burn-backend")]
pub use energy::EnergyDiagnostics;
#[cfg(feature = "burn-backend")]
pub use leapfrog::{LeapfrogError, LeapfrogIntegrator};
#[cfg(feature = "burn-backend")]
pub use mass_matrix::{MassMatrix, MassMatrixError};
#[cfg(feature = "burn-backend")]
pub use state::PhaseState;

// HMC sampler and configuration
pub use sampler::{HMCConfig, HamiltonianMonteCarlo};

// Burn-based HMC sampler with automatic differentiation (temporarily disabled)
// #[cfg(feature = "burn-backend")]
// pub mod burn_sampler;
// #[cfg(feature = "burn-backend")]
// pub use burn_sampler::BurnHamiltonianMonteCarlo;
