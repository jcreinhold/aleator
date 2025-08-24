//! Discrete probability distributions for IR compilation.

pub mod bernoulli;
pub mod binomial;
pub mod categorical;
pub mod discrete_uniform;
pub mod geometric;
pub mod multinomial;
pub mod negative_binomial;
pub mod poisson;

// Re-export distributions and their compatibility functions
pub use bernoulli::Bernoulli;
pub use binomial::Binomial;
pub use categorical::Categorical;
pub use discrete_uniform::DiscreteUniform;
pub use geometric::Geometric;
pub use multinomial::Multinomial;
pub use negative_binomial::NegativeBinomial;
pub use poisson::Poisson;
