//! User-facing API for automatic differentiation.
//!
//! This module provides everything users need to write probabilistic models
//! with automatic differentiation support. It includes distributions, values,
//! and execution context.

pub mod config;
pub mod context;
pub mod distributions;
pub mod errors;
pub mod gradient_computer;
pub mod types;
pub mod values;

// Re-export public API items only
pub use config::{ADMode, CompilerConfig};
pub use context::GradientContext;
pub use errors::{AutodiffError, AutodiffResult};
pub use gradient_computer::{GradientComputer, OptimizationReport, OptimizationSuggestions};
pub use types::ComputationResult;
pub use values::TrackedValue;

// Internal items (ExecutionMode, GradientEngine, ForwardModeAlgorithm, ReverseModeAlgorithm)
// are not exposed - users interact only through GradientComputer

// Re-export implemented distribution types
pub use distributions::{
    Bernoulli,
    Beta,
    DiscreteUniform,
    Exponential,
    Gamma,
    Normal,
    Poisson, // discrete
    Uniform, // continuous
};

// Re-export implemented distribution factory functions
pub use distributions::{
    bernoulli,
    beta,
    discrete_uniform,
    exponential,
    flip,
    gamma,
    normal,
    poisson, // discrete
    uniform, // continuous
};

// TODO: Add remaining distributions as they are implemented
// Continuous: Cauchy, ChiSquare, FDistribution, HalfCauchy, InverseGamma,
//            Laplace, Logistic, Lognormal, StudentT, Weibull
// Discrete: Binomial, Categorical, Geometric, NegativeBinomial
