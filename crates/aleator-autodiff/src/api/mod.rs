//! User-facing API for automatic differentiation.
//!
//! This module provides everything users need to write probabilistic models
//! with automatic differentiation support. It includes distributions, values,
//! and execution context.

pub mod context;
pub mod distributions;
pub mod forward_mode;
pub mod gradient_computer;
pub mod reverse_mode;
pub mod types;
pub mod values;

// Re-export commonly used items
pub use context::{ExecutionMode, GradientContext, GradientEngine};
pub use forward_mode::{ForwardModeAlgorithm, ForwardModeBuilder};
pub use gradient_computer::GradientComputer;
pub use reverse_mode::ReverseModeAlgorithm;
pub use types::ComputationResult;
pub use values::TrackedValue;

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
