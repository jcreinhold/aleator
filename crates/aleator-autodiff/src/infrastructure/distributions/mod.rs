//! Unified distribution system for automatic differentiation.
//!
//! This module provides the foundation for connecting all distribution
//! representations across the codebase through a type-safe family system.

// Use the unified distribution types from aleator-distributions
pub use aleator_distributions::{DistributionFamily, DistributionKind};

// Re-export all family types from aleator-distributions
pub use aleator_distributions::kind::{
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
    LogNormalFamily,
    LogisticFamily,
    NegativeBinomialFamily,
    // Continuous families
    NormalFamily,
    StudentTFamily,
    UniformFamily,
    WeibullFamily,
};
