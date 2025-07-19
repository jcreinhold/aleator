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
/// Transforming parameter store for HMC with autodiff.
#[cfg(feature = "burn-backend")]
pub mod transforming_parameter_store;
/// Parameter transformations for constrained spaces.
pub mod transforms;

#[cfg(feature = "burn-backend")]
pub use energy::EnergyDiagnostics;
#[cfg(feature = "burn-backend")]
pub use leapfrog::{LeapfrogError, LeapfrogIntegrator};
#[cfg(feature = "burn-backend")]
pub use mass_matrix::{MassMatrix, MassMatrixError};
#[cfg(feature = "burn-backend")]
pub use state::PhaseState;
#[cfg(feature = "burn-backend")]
pub use transforming_parameter_store::{TransformingParameterStore, create_transform_map};

// HMC sampler and configuration
pub use sampler::{HMCConfig, HamiltonianMonteCarlo};
// Parameter transforms
pub use transforms::{IdentityTransform, ParameterTransform};
