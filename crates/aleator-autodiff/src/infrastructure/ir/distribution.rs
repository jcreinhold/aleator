//! Distribution types for random variables in the IR.
//!
//! This module provides proper semantic representation of probability
//! distributions, distinguishing them from operations.

use super::NodeId;

/// Probability distribution types.
///
/// These represent random variables, not log-pdf computations.
/// A random variable has a distribution and may be observed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Distribution {
    // Continuous distributions
    /// Normal distribution with mean and standard deviation
    Normal { mean: NodeId, std: NodeId },

    /// Beta distribution with shape parameters
    Beta { alpha: NodeId, beta: NodeId },

    /// Gamma distribution with shape and rate
    Gamma { shape: NodeId, rate: NodeId },

    /// Exponential distribution with rate parameter
    Exponential { rate: NodeId },

    /// Uniform distribution over an interval
    Uniform { low: NodeId, high: NodeId },

    /// Log-normal distribution
    Lognormal { mu: NodeId, sigma: NodeId },

    /// Laplace distribution
    Laplace { location: NodeId, scale: NodeId },

    /// Cauchy distribution
    Cauchy { location: NodeId, scale: NodeId },

    /// Half-Cauchy distribution (positive support)
    HalfCauchy { scale: NodeId },

    /// Inverse Gamma distribution
    InverseGamma { shape: NodeId, scale: NodeId },

    /// Logistic distribution
    Logistic { location: NodeId, scale: NodeId },

    /// Weibull distribution
    Weibull { shape: NodeId, scale: NodeId },

    /// F distribution
    FDistribution { df1: NodeId, df2: NodeId },

    /// Chi-squared distribution
    ChiSquare { df: NodeId },

    /// Student's t-distribution
    StudentT {
        df: NodeId,
        location: NodeId,
        scale: NodeId,
    },

    // Discrete distributions
    /// Bernoulli distribution
    Bernoulli { p: NodeId },

    /// Binomial distribution
    Binomial { n: NodeId, p: NodeId },

    /// Poisson distribution
    Poisson { rate: NodeId },

    /// Categorical distribution (simplified for now)
    Categorical { probs: Vec<NodeId> },

    /// Discrete uniform distribution
    DiscreteUniform { low: NodeId, high: NodeId },

    /// Geometric distribution
    Geometric { p: NodeId },

    /// Negative binomial distribution
    NegativeBinomial { r: NodeId, p: NodeId },
}

impl Distribution {
    /// Get all node IDs referenced by this distribution.
    pub fn inputs(&self) -> Vec<NodeId> {
        match self {
            // Continuous
            Self::Normal { mean, std } => vec![*mean, *std],
            Self::Beta { alpha, beta } => vec![*alpha, *beta],
            Self::Gamma { shape, rate } => vec![*shape, *rate],
            Self::Exponential { rate } => vec![*rate],
            Self::Uniform { low, high } => vec![*low, *high],
            Self::Lognormal { mu, sigma } => vec![*mu, *sigma],
            Self::Laplace { location, scale } => vec![*location, *scale],
            Self::Cauchy { location, scale } => vec![*location, *scale],
            Self::HalfCauchy { scale } => vec![*scale],
            Self::InverseGamma { shape, scale } => vec![*shape, *scale],
            Self::Logistic { location, scale } => vec![*location, *scale],
            Self::Weibull { shape, scale } => vec![*shape, *scale],
            Self::FDistribution { df1, df2 } => vec![*df1, *df2],
            Self::ChiSquare { df } => vec![*df],
            Self::StudentT { df, location, scale } => vec![*df, *location, *scale],

            // Discrete
            Self::Bernoulli { p } => vec![*p],
            Self::Binomial { n, p } => vec![*n, *p],
            Self::Poisson { rate } => vec![*rate],
            Self::Categorical { probs } => probs.clone(),
            Self::DiscreteUniform { low, high } => vec![*low, *high],
            Self::Geometric { p } => vec![*p],
            Self::NegativeBinomial { r, p } => vec![*r, *p],
        }
    }

    /// Check if this is a discrete distribution.
    pub fn is_discrete(&self) -> bool {
        matches!(
            self,
            Self::Bernoulli { .. }
                | Self::Binomial { .. }
                | Self::Poisson { .. }
                | Self::Categorical { .. }
                | Self::DiscreteUniform { .. }
                | Self::Geometric { .. }
                | Self::NegativeBinomial { .. }
        )
    }
}
