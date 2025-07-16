//! Hamiltonian Monte Carlo (HMC) implementation.
//!
//! This module provides a symplectic leapfrog integrator for HMC and NUTS algorithms.
//! All modules require the burn-backend feature since they depend on GradientBackend.
/// Energy conservation diagnostics for HMC.
#[cfg(feature = "burn-backend")]
pub mod energy;
/// Gradient computation interface for probabilistic programs.
#[cfg(feature = "burn-backend")]
pub mod gradient;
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
pub use gradient::{GradientComputer, GradientError};
#[cfg(feature = "burn-backend")]
pub use leapfrog::{LeapfrogError, LeapfrogIntegrator};
#[cfg(feature = "burn-backend")]
pub use mass_matrix::{MassMatrix, MassMatrixError};
#[cfg(feature = "burn-backend")]
pub use state::PhaseState;
