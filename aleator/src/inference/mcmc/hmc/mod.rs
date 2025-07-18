//! Hamiltonian Monte Carlo (HMC) implementation.
//!
//! This module provides a symplectic leapfrog integrator for HMC and NUTS algorithms.
//! All modules require the burn-backend feature since they depend on GradientBackend.

/// Program evaluator for parameter extraction and log probability computation
pub mod program_evaluator;

/// Simple program evaluator using parameter injection (foundational solution)
pub mod simple_program_evaluator;

/// Gradient computation trait that works with any backend
pub mod gradient_trait;

/// Simple gradient computer for testing without Burn backend
pub mod simple_gradient;

/// Finite difference gradient computer using parameter injection
pub mod finite_difference_gradient;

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

// Program evaluator and simple gradient are available without burn-backend
pub use finite_difference_gradient::FiniteDifferenceGradient;
pub use gradient_trait::{GradientComputer as GradientComputerTrait, GradientError as GradientErrorTrait};
pub use program_evaluator::{EvaluatorError, ProgramEvaluator};
pub use simple_gradient::SimpleGradientComputer;
pub use simple_program_evaluator::{EvaluatorError as SimpleEvaluatorError, SimpleProgramEvaluator};
