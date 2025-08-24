//! Hamiltonian Monte Carlo dynamics
//!
//! This module contains the physics simulation that powers HMC/NUTS:
//! - Hamiltonian state representation and energy computation
//! - Symplectic leapfrog integration for trajectory simulation
//! - Parameter space transformations (constrained ↔ unconstrained)

pub mod hamiltonian;
pub mod leapfrog;
pub mod transforms;

pub use hamiltonian::{HamiltonianState, LogProbabilityModel, ModelEvaluation};
pub use leapfrog::LeapfrogIntegrator;
pub use transforms::{
    Constrained, Constraint, ExpTransform, IdentityTransform, LowerBoundTransform, SigmoidTransform, Transform,
    TransformRegistry, Unconstrained,
};
