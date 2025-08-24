//! Continuous probability distributions for IR compilation.

pub mod beta;
pub mod cauchy;
pub mod chi_square;
pub mod exponential;
pub mod f_distribution;
pub mod gamma;
pub mod half_cauchy;
pub mod inverse_gamma;
pub mod laplace;
pub mod logistic;
pub mod lognormal;
pub mod normal;
pub mod student_t;
pub mod uniform;
pub mod weibull;

// Re-export distributions and their compatibility functions
pub use beta::Beta;
pub use cauchy::Cauchy;
pub use chi_square::ChiSquare;
pub use exponential::Exponential;
pub use f_distribution::FDistribution;
pub use gamma::Gamma;
pub use half_cauchy::HalfCauchy;
pub use inverse_gamma::InverseGamma;
pub use laplace::Laplace;
pub use logistic::Logistic;
pub use lognormal::Lognormal;
pub use normal::Normal;
pub use student_t::StudentT;
pub use uniform::Uniform;
pub use weibull::Weibull;
