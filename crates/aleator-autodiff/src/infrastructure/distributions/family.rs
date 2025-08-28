//! Unified distribution type system that connects all layers.

// Allow dead code while distribution unification is being completed
// These types will be used once the API and JIT layers are fully integrated
#![allow(dead_code)]
//!
//! # Problem We're Solving
//!
//! Previously we had 4+ disconnected representations of distributions:
//! - `ValueDistribution` trait (API layer with Normal, Beta, etc. structs)
//! - `IRDistribution` trait (JIT compiler layer with separate Normal, Beta, etc. structs)
//! - Distribution enum (IR graph representation)
//! - `DistributionType` enum (model signature tracking)
//! - `OpType` operations (`NormalLogPdf`, `BetaLogPdf`, etc.)
//!
//! This created a maintenance nightmare - adding a distribution required
//! updating 4+ places with no compiler help to ensure consistency. Developers
//! had to remember multiple parallel type systems for the same concept.
//!
//! # Solution: Associated Types + Sealed Traits
//!
//! We use Rust's sealed trait pattern to create a closed set of distribution
//! families. Each family has a unique KIND that can be pattern matched.
//! The API and JIT layers reference the same family type through associated
//! types, ensuring they stay in sync at the type system level.
//!
//! This design follows "Simple Made Easy" - we've untangled the complected
//! distribution representations into one simple concept.

/// Sealed module prevents external implementations.
/// This ensures we control all distribution types - no one can add
/// distributions outside our codebase, maintaining consistency.
mod sealed {
    pub trait Sealed {}
}

/// A family of probability distributions with shared structure.
///
/// This trait is the **single source of truth** for what distributions
/// exist in the system. If it's not here, it doesn't exist anywhere.
///
/// # Why a Trait Instead of an Enum?
///
/// We need both:
/// - Type-safe connections (traits with associated types)
/// - Pattern matching capability (enums)
///
/// This trait provides the type safety, while `DistributionKind` provides
/// the pattern matching. Together they give us the best of both worlds.
pub trait DistributionFamily: sealed::Sealed + Send + Sync + 'static {
    /// Unique identifier used for pattern matching throughout the codebase.
    /// This replaces the multiple enum representations we had before.
    const KIND: DistributionKind;

    /// Human-readable parameter names for debugging and documentation.
    /// Must match `PARAM_COUNT` in length.
    ///
    /// Example: Normal has [mean, std]
    const PARAM_NAMES: &'static [&'static str];

    /// Number of parameters this distribution requires.
    /// Used for validation at graph construction time.
    ///
    /// Example: Normal has 2 (mean and std)
    const PARAM_COUNT: usize;

    /// Whether this is a discrete distribution.
    /// Affects optimization passes like marginalization and sufficient statistics.
    const IS_DISCRETE: bool;
}

/// Exhaustive enumeration of all distribution families.
///
/// This enum enables pattern matching while the trait provides
/// the type-safe connection. When you add a distribution here,
/// the compiler will force you to handle it everywhere - no more
/// forgotten implementations!
///
/// # Ordering
///
/// Distributions are grouped by type (continuous then discrete) and
/// ordered by frequency of use for better cache locality in match arms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DistributionKind {
    // ===== Continuous Distributions (15 total) =====
    // Common distributions first for better branch prediction
    /// Normal (Gaussian) - most commonly used
    Normal,
    /// Gamma - common in Bayesian models
    Gamma,
    /// Beta - common for probabilities
    Beta,
    /// Exponential - common for rates/times
    Exponential,
    /// Uniform - common for priors
    Uniform,

    // Less common continuous distributions
    /// Student's t-distribution
    StudentT,
    /// Log-normal distribution
    Lognormal,
    /// Laplace (double exponential)
    Laplace,
    /// Cauchy distribution
    Cauchy,
    /// Half-Cauchy (positive support)
    HalfCauchy,
    /// Chi-squared distribution
    ChiSquare,
    /// F-distribution
    FDistribution,
    /// Inverse Gamma
    InverseGamma,
    /// Logistic distribution
    Logistic,
    /// Weibull distribution
    Weibull,

    // ===== Discrete Distributions (8 total) =====
    // Common distributions first
    /// Bernoulli - binary outcomes
    Bernoulli,
    /// Binomial - sum of Bernoullis
    Binomial,
    /// Poisson - count data
    Poisson,
    /// Categorical - discrete choices
    Categorical,

    // Less common discrete distributions
    /// Discrete uniform
    DiscreteUniform,
    /// Geometric - first success
    Geometric,
    /// Multinomial - generalized binomial
    Multinomial,
    /// Negative binomial
    NegativeBinomial,
}

impl DistributionKind {
    /// Check if this distribution is discrete.
    /// Useful for optimization passes that handle discrete/continuous differently.
    pub fn is_discrete(self) -> bool {
        matches!(
            self,
            Self::Bernoulli
                | Self::Binomial
                | Self::Poisson
                | Self::Categorical
                | Self::DiscreteUniform
                | Self::Geometric
                | Self::Multinomial
                | Self::NegativeBinomial
        )
    }

    /// Get the number of parameters this distribution expects.
    /// Useful for validation without needing the full family type.
    pub fn param_count(self) -> usize {
        match self {
            // Single parameter
            Self::Exponential | Self::ChiSquare | Self::Bernoulli | Self::Poisson | Self::Geometric => 1,

            // Two parameters
            Self::Normal
            | Self::Gamma
            | Self::Beta
            | Self::Uniform
            | Self::Lognormal
            | Self::Laplace
            | Self::Cauchy
            | Self::HalfCauchy
            | Self::InverseGamma
            | Self::Logistic
            | Self::Weibull
            | Self::FDistribution
            | Self::Binomial
            | Self::DiscreteUniform
            | Self::NegativeBinomial => 2,

            // Three parameters
            Self::StudentT => 3,

            // Variable parameters (requires special handling)
            Self::Categorical | Self::Multinomial => 0, // 0 means variable
        }
    }
}

// ============================================================================
// CONTINUOUS DISTRIBUTION FAMILIES
// ============================================================================

/// Normal (Gaussian) distribution family.
pub struct NormalFamily;
impl sealed::Sealed for NormalFamily {}
impl DistributionFamily for NormalFamily {
    const KIND: DistributionKind = DistributionKind::Normal;
    const PARAM_NAMES: &'static [&'static str] = &["mean", "std"];
    const PARAM_COUNT: usize = 2;
    const IS_DISCRETE: bool = false;
}

/// Gamma distribution family.
pub struct GammaFamily;
impl sealed::Sealed for GammaFamily {}
impl DistributionFamily for GammaFamily {
    const KIND: DistributionKind = DistributionKind::Gamma;
    const PARAM_NAMES: &'static [&'static str] = &["shape", "rate"];
    const PARAM_COUNT: usize = 2;
    const IS_DISCRETE: bool = false;
}

/// Beta distribution family.
pub struct BetaFamily;
impl sealed::Sealed for BetaFamily {}
impl DistributionFamily for BetaFamily {
    const KIND: DistributionKind = DistributionKind::Beta;
    const PARAM_NAMES: &'static [&'static str] = &["alpha", "beta"];
    const PARAM_COUNT: usize = 2;
    const IS_DISCRETE: bool = false;
}

/// Exponential distribution family.
pub struct ExponentialFamily;
impl sealed::Sealed for ExponentialFamily {}
impl DistributionFamily for ExponentialFamily {
    const KIND: DistributionKind = DistributionKind::Exponential;
    const PARAM_NAMES: &'static [&'static str] = &["rate"];
    const PARAM_COUNT: usize = 1;
    const IS_DISCRETE: bool = false;
}

/// Uniform distribution family.
pub struct UniformFamily;
impl sealed::Sealed for UniformFamily {}
impl DistributionFamily for UniformFamily {
    const KIND: DistributionKind = DistributionKind::Uniform;
    const PARAM_NAMES: &'static [&'static str] = &["low", "high"];
    const PARAM_COUNT: usize = 2;
    const IS_DISCRETE: bool = false;
}

/// Student's t-distribution family.
pub struct StudentTFamily;
impl sealed::Sealed for StudentTFamily {}
impl DistributionFamily for StudentTFamily {
    const KIND: DistributionKind = DistributionKind::StudentT;
    const PARAM_NAMES: &'static [&'static str] = &["df", "location", "scale"];
    const PARAM_COUNT: usize = 3;
    const IS_DISCRETE: bool = false;
}

/// Log-normal distribution family.
pub struct LognormalFamily;
impl sealed::Sealed for LognormalFamily {}
impl DistributionFamily for LognormalFamily {
    const KIND: DistributionKind = DistributionKind::Lognormal;
    const PARAM_NAMES: &'static [&'static str] = &["mu", "sigma"];
    const PARAM_COUNT: usize = 2;
    const IS_DISCRETE: bool = false;
}

/// Laplace distribution family.
pub struct LaplaceFamily;
impl sealed::Sealed for LaplaceFamily {}
impl DistributionFamily for LaplaceFamily {
    const KIND: DistributionKind = DistributionKind::Laplace;
    const PARAM_NAMES: &'static [&'static str] = &["location", "scale"];
    const PARAM_COUNT: usize = 2;
    const IS_DISCRETE: bool = false;
}

/// Cauchy distribution family.
pub struct CauchyFamily;
impl sealed::Sealed for CauchyFamily {}
impl DistributionFamily for CauchyFamily {
    const KIND: DistributionKind = DistributionKind::Cauchy;
    const PARAM_NAMES: &'static [&'static str] = &["location", "scale"];
    const PARAM_COUNT: usize = 2;
    const IS_DISCRETE: bool = false;
}

/// Half-Cauchy distribution family.
pub struct HalfCauchyFamily;
impl sealed::Sealed for HalfCauchyFamily {}
impl DistributionFamily for HalfCauchyFamily {
    const KIND: DistributionKind = DistributionKind::HalfCauchy;
    const PARAM_NAMES: &'static [&'static str] = &["scale"];
    const PARAM_COUNT: usize = 1; // Note: HalfCauchy only has scale parameter
    const IS_DISCRETE: bool = false;
}

/// Chi-squared distribution family.
pub struct ChiSquareFamily;
impl sealed::Sealed for ChiSquareFamily {}
impl DistributionFamily for ChiSquareFamily {
    const KIND: DistributionKind = DistributionKind::ChiSquare;
    const PARAM_NAMES: &'static [&'static str] = &["df"];
    const PARAM_COUNT: usize = 1;
    const IS_DISCRETE: bool = false;
}

/// F-distribution family.
pub struct FDistributionFamily;
impl sealed::Sealed for FDistributionFamily {}
impl DistributionFamily for FDistributionFamily {
    const KIND: DistributionKind = DistributionKind::FDistribution;
    const PARAM_NAMES: &'static [&'static str] = &["df1", "df2"];
    const PARAM_COUNT: usize = 2;
    const IS_DISCRETE: bool = false;
}

/// Inverse Gamma distribution family.
pub struct InverseGammaFamily;
impl sealed::Sealed for InverseGammaFamily {}
impl DistributionFamily for InverseGammaFamily {
    const KIND: DistributionKind = DistributionKind::InverseGamma;
    const PARAM_NAMES: &'static [&'static str] = &["shape", "scale"];
    const PARAM_COUNT: usize = 2;
    const IS_DISCRETE: bool = false;
}

/// Logistic distribution family.
pub struct LogisticFamily;
impl sealed::Sealed for LogisticFamily {}
impl DistributionFamily for LogisticFamily {
    const KIND: DistributionKind = DistributionKind::Logistic;
    const PARAM_NAMES: &'static [&'static str] = &["location", "scale"];
    const PARAM_COUNT: usize = 2;
    const IS_DISCRETE: bool = false;
}

/// Weibull distribution family.
pub struct WeibullFamily;
impl sealed::Sealed for WeibullFamily {}
impl DistributionFamily for WeibullFamily {
    const KIND: DistributionKind = DistributionKind::Weibull;
    const PARAM_NAMES: &'static [&'static str] = &["shape", "scale"];
    const PARAM_COUNT: usize = 2;
    const IS_DISCRETE: bool = false;
}

// ============================================================================
// DISCRETE DISTRIBUTION FAMILIES
// ============================================================================

/// Bernoulli distribution family.
pub struct BernoulliFamily;
impl sealed::Sealed for BernoulliFamily {}
impl DistributionFamily for BernoulliFamily {
    const KIND: DistributionKind = DistributionKind::Bernoulli;
    const PARAM_NAMES: &'static [&'static str] = &["p"];
    const PARAM_COUNT: usize = 1;
    const IS_DISCRETE: bool = true;
}

/// Binomial distribution family.
pub struct BinomialFamily;
impl sealed::Sealed for BinomialFamily {}
impl DistributionFamily for BinomialFamily {
    const KIND: DistributionKind = DistributionKind::Binomial;
    const PARAM_NAMES: &'static [&'static str] = &["n", "p"];
    const PARAM_COUNT: usize = 2;
    const IS_DISCRETE: bool = true;
}

/// Poisson distribution family.
pub struct PoissonFamily;
impl sealed::Sealed for PoissonFamily {}
impl DistributionFamily for PoissonFamily {
    const KIND: DistributionKind = DistributionKind::Poisson;
    const PARAM_NAMES: &'static [&'static str] = &["rate"];
    const PARAM_COUNT: usize = 1;
    const IS_DISCRETE: bool = true;
}

/// Categorical distribution family.
/// Note: Has variable number of parameters (probabilities).
pub struct CategoricalFamily;
impl sealed::Sealed for CategoricalFamily {}
impl DistributionFamily for CategoricalFamily {
    const KIND: DistributionKind = DistributionKind::Categorical;
    const PARAM_NAMES: &'static [&'static str] = &["probs"]; // Variable number
    const PARAM_COUNT: usize = 0; // 0 indicates variable parameter count
    const IS_DISCRETE: bool = true;
}

/// Discrete uniform distribution family.
pub struct DiscreteUniformFamily;
impl sealed::Sealed for DiscreteUniformFamily {}
impl DistributionFamily for DiscreteUniformFamily {
    const KIND: DistributionKind = DistributionKind::DiscreteUniform;
    const PARAM_NAMES: &'static [&'static str] = &["low", "high"];
    const PARAM_COUNT: usize = 2;
    const IS_DISCRETE: bool = true;
}

/// Geometric distribution family.
pub struct GeometricFamily;
impl sealed::Sealed for GeometricFamily {}
impl DistributionFamily for GeometricFamily {
    const KIND: DistributionKind = DistributionKind::Geometric;
    const PARAM_NAMES: &'static [&'static str] = &["p"];
    const PARAM_COUNT: usize = 1;
    const IS_DISCRETE: bool = true;
}

/// Multinomial distribution family.
/// Note: Has variable number of parameters.
pub struct MultinomialFamily;
impl sealed::Sealed for MultinomialFamily {}
impl DistributionFamily for MultinomialFamily {
    const KIND: DistributionKind = DistributionKind::Multinomial;
    const PARAM_NAMES: &'static [&'static str] = &["n", "probs"]; // Variable probs
    const PARAM_COUNT: usize = 0; // 0 indicates variable parameter count
    const IS_DISCRETE: bool = true;
}

/// Negative binomial distribution family.
pub struct NegativeBinomialFamily;
impl sealed::Sealed for NegativeBinomialFamily {}
impl DistributionFamily for NegativeBinomialFamily {
    const KIND: DistributionKind = DistributionKind::NegativeBinomial;
    const PARAM_NAMES: &'static [&'static str] = &["r", "p"];
    const PARAM_COUNT: usize = 2;
    const IS_DISCRETE: bool = true;
}
