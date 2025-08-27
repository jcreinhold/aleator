//! Unified distribution system for automatic differentiation.
//!
//! This module provides the foundation for connecting all distribution
//! representations across the codebase through a type-safe family system.

pub mod family;

pub use family::{DistributionFamily, DistributionKind};

// Re-export all family types for convenience
pub use family::{
    // Discrete families
    BernoulliFamily,
    BetaFamily,
    BinomialFamily,
    CategoricalFamily,
    CauchyFamily,
    ChiSquareFamily,
    DiscreteUniformFamily,
    ExponentialFamily,
    FDistributionFamily,
    GammaFamily,
    GeometricFamily,
    HalfCauchyFamily,
    InverseGammaFamily,
    LaplaceFamily,
    LogisticFamily,
    LognormalFamily,
    MultinomialFamily,
    NegativeBinomialFamily,
    // Continuous families
    NormalFamily,
    PoissonFamily,
    StudentTFamily,
    UniformFamily,
    WeibullFamily,
};
