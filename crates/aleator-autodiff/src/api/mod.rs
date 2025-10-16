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

// Re-export continuous distribution types
pub use distributions::{
    Beta, Cauchy, ChiSquare, Exponential, FDistribution, Gamma, HalfCauchy, InverseGamma, Laplace, Logistic, Lognormal,
    Normal, StudentT, Uniform, Weibull,
};

// Re-export continuous distribution factory functions
pub use distributions::{
    beta, cauchy, chi_square, exponential, f_distribution, gamma, half_cauchy, inverse_gamma, laplace, logistic,
    lognormal, normal, student_t, uniform, weibull,
};

// Re-export discrete distribution types
pub use distributions::{Bernoulli, Binomial, Categorical, DiscreteUniform, Geometric, NegativeBinomial};

// Re-export discrete distribution factory functions
pub use distributions::{
    bernoulli, binomial, categorical, discrete_uniform, fair_coin, geometric, negative_binomial, uniform_categorical,
};
