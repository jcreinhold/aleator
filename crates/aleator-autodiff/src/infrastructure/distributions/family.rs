//! Unified distribution type system that connects all layers.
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
//! # Solution: Macro-Generated Sealed Traits
//!
//! We use a declarative macro to generate both the sealed trait pattern and
//! the exhaustive enum from a single source of truth. This eliminates the
//! boilerplate while maintaining type safety and compiler-enforced consistency.
//!
//! The macro generates:
//! - Sealed DistributionFamily trait implementations
//! - DistributionKind enum with all variants
//! - All metadata constants (parameter names, counts, etc.)
//! - Utility methods for pattern matching and validation
//!
//! This design follows "Simple Made Easy" - we've untangled the complected
//! distribution representations into one simple declarative specification.

/// Sealed module prevents external implementations.
/// This ensures we control all distribution types - no one can add
/// distributions outside our codebase, maintaining consistency across layers.
mod sealed {
    pub trait Sealed {}
}

/// Replace expression helper for efficient parameter counting at compile time.
/// This is the recommended approach from the Rust macro community for counting
/// repetitions without creating O(n) recursive expressions.
macro_rules! replace_expr {
    ($_t:tt $sub:expr) => {
        $sub
    };
}

/// Macro that generates the entire distribution type system from a single declaration.
///
/// # Why a Macro?
///
/// The sealed trait pattern requires substantial boilerplate for each distribution:
/// - Sealed trait impl
/// - DistributionFamily impl with 4 associated constants
/// - DistributionKind enum variant
/// - Metadata consistency across all three
///
/// A macro eliminates this boilerplate while maintaining the same type safety.
/// It also acts as executable documentation - the macro invocation below shows
/// every distribution that exists in the system at a glance.
///
/// # Design Rationale
///
/// We use a declarative syntax rather than procedural macro because:
/// - The specification is data, not code - distributions are just metadata
/// - Declarative macros are easier to understand and debug
/// - The generated code is predictable and follows consistent patterns
/// - No external dependencies required (proc macros need syn/quote)
///
/// # Key Design Decisions
///
/// ## Explicit Continuous/Discrete Separation
/// Instead of optional `$(discrete)?` markers, we use explicit `continuous: [...]`
/// and `discrete: [...]` sections. This eliminates the complex conditional array
/// generation that can cause compilation errors when macro expansions result in
/// empty elements with trailing commas (Rust issue #96787).
///
/// ## Array Length Parameter Counting
/// We use `<[()]>::len(&[$(replace_expr!($param ())),*])` instead of recursive
/// counting like `1 + 1 + ... + 0`. This creates O(1) compile-time complexity
/// rather than O(n) and is the recommended approach from Rust macro best practices.
///
/// ## Simple Repetitions Over Nested Logic
/// The macro avoids nested repetitions `$($(...))*` and complex helper macros
/// in favor of straightforward, single-level repetitions that are easy to debug.
macro_rules! define_distributions {
    (
        continuous: [ $( $cont_family:ident => $cont_kind:ident($($cont_param:literal),*) ),* $(,)? ],
        discrete: [ $( $disc_family:ident => $disc_kind:ident($($disc_param:literal),*) ),* $(,)? ]
    ) => {
        // Generate the DistributionKind enum with clean separation
        // This enum enables pattern matching while maintaining sync with the trait system
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub enum DistributionKind {
            $(
                #[doc = concat!("Distribution kind for ", stringify!($cont_kind))]
                $cont_kind,
            )*
            $(
                #[doc = concat!("Distribution kind for ", stringify!($disc_kind))]
                $disc_kind,
            )*
        }

        /// A family of probability distributions with shared structure.
        ///
        /// This trait is the **single source of truth** for what distributions
        /// exist in the system. If it's not declared in the macro below, it doesn't
        /// exist anywhere in the codebase.
        ///
        /// # Why a Trait Instead of Just an Enum?
        ///
        /// We need both capabilities:
        /// - **Type-safe connections**: Traits with associated types let the API and JIT
        ///   layers reference the same family type, ensuring they stay in sync at compile time
        /// - **Pattern matching**: Enums enable exhaustive matching in match statements
        ///
        /// This trait provides the type safety, while `DistributionKind` provides
        /// the pattern matching. The macro generates both from the same specification.
        pub trait DistributionFamily: sealed::Sealed + Send + Sync + 'static {
            /// Unique identifier used for pattern matching throughout the codebase.
            /// This replaces the multiple enum representations we had before.
            const KIND: DistributionKind;

            /// Human-readable parameter names for debugging and documentation.
            /// Length must match `PARAM_COUNT`.
            const PARAM_NAMES: &'static [&'static str];

            /// Number of parameters this distribution requires.
            /// Used for validation at graph construction time.
            const PARAM_COUNT: usize;

            /// Whether this is a discrete distribution.
            /// Affects optimization passes like marginalization and sufficient statistics.
            const IS_DISCRETE: bool;
        }

        impl DistributionKind {
            /// Check if this distribution is discrete - using simple match without helpers
            /// Used by optimization passes that handle discrete/continuous differently.
            pub const fn is_discrete(self) -> bool {
                match self {
                    $( Self::$cont_kind => false, )*
                    $( Self::$disc_kind => true, )*
                }
            }

            /// Get parameter count using efficient array length counting
            /// Used for validation without needing the full family type.
            pub const fn param_count(self) -> usize {
                match self {
                    $(
                        Self::$cont_kind => <[()]>::len(&[$(replace_expr!($cont_param ())),*]),
                    )*
                    $(
                        Self::$disc_kind => <[()]>::len(&[$(replace_expr!($disc_param ())),*]),
                    )*
                }
            }

            /// Get parameter names for this distribution.
            /// Used for error messages and debugging.
            pub const fn param_names(self) -> &'static [&'static str] {
                match self {
                    $( Self::$cont_kind => &[$($cont_param),*], )*
                    $( Self::$disc_kind => &[$($disc_param),*], )*
                }
            }

            /// Get all distribution kinds as a static array.
            /// Useful for iteration and testing that all distributions are handled.
            pub const fn all() -> &'static [Self] {
                &[
                    $( Self::$cont_kind, )*
                    $( Self::$disc_kind, )*
                ]
            }

            /// Get continuous distribution kinds - no complex conditional logic needed
            pub const fn continuous() -> &'static [Self] {
                &[ $( Self::$cont_kind, )* ]
            }

            /// Get discrete distribution kinds - clean separation
            pub const fn discrete() -> &'static [Self] {
                &[ $( Self::$disc_kind, )* ]
            }
        }

        // Generate family implementations for continuous distributions
        $(
            #[doc = concat!("Distribution family for ", stringify!($cont_kind), " distribution.")]
            pub struct $cont_family;

            impl sealed::Sealed for $cont_family {}

            impl DistributionFamily for $cont_family {
                const KIND: DistributionKind = DistributionKind::$cont_kind;
                const PARAM_NAMES: &'static [&'static str] = &[$($cont_param),*];
                const PARAM_COUNT: usize = <[()]>::len(&[$(replace_expr!($cont_param ())),*]);
                const IS_DISCRETE: bool = false;
            }
        )*

        // Generate family implementations for discrete distributions
        $(
            #[doc = concat!("Distribution family for ", stringify!($disc_kind), " distribution.")]
            pub struct $disc_family;

            impl sealed::Sealed for $disc_family {}

            impl DistributionFamily for $disc_family {
                const KIND: DistributionKind = DistributionKind::$disc_kind;
                const PARAM_NAMES: &'static [&'static str] = &[$($disc_param),*];
                const PARAM_COUNT: usize = <[()]>::len(&[$(replace_expr!($disc_param ())),*]);
                const IS_DISCRETE: bool = true;
            }
        )*
    };
}

// ============================================================================
// SINGLE SOURCE OF TRUTH: ALL DISTRIBUTIONS DECLARED HERE
// ============================================================================

// This macro invocation is the **complete specification** of all distributions
// in the system. Adding a distribution here automatically:
// - Creates the DistributionFamily trait impl
// - Adds the variant to DistributionKind enum
// - Generates all required metadata
// - Forces compiler errors in match statements until handled
// - Updates all(), continuous(), and discrete() arrays automatically
//
// The explicit separation into continuous and discrete sections eliminates
// complex conditional logic and ensures clean array generation without
// empty elements or trailing comma issues.
//
// Distributions are ordered by frequency of use for better branch prediction
// in hot code paths.
define_distributions! {
    continuous: [
        // Most common continuous distributions first for cache locality
        NormalFamily => Normal("mean", "std"),
        GammaFamily => Gamma("shape", "rate"),
        BetaFamily => Beta("alpha", "beta"),
        ExponentialFamily => Exponential("rate"),
        UniformFamily => Uniform("low", "high"),

        // Less common continuous distributions
        StudentTFamily => StudentT("df", "location", "scale"),
        LognormalFamily => Lognormal("mu", "sigma"),
        LaplaceFamily => Laplace("location", "scale"),
        CauchyFamily => Cauchy("location", "scale"),
        HalfCauchyFamily => HalfCauchy("scale"),
        ChiSquareFamily => ChiSquare("df"),
        FDistributionFamily => FDistribution("df1", "df2"),
        InverseGammaFamily => InverseGamma("shape", "scale"),
        LogisticFamily => Logistic("location", "scale"),
        WeibullFamily => Weibull("shape", "scale"),
    ],
    discrete: [
        // Common discrete distributions
        BernoulliFamily => Bernoulli("p"),
        BinomialFamily => Binomial("n", "p"),
        PoissonFamily => Poisson("rate"),
        CategoricalFamily => Categorical("probs"),

        // Less common discrete distributions
        DiscreteUniformFamily => DiscreteUniform("low", "high"),
        GeometricFamily => Geometric("p"),
        MultinomialFamily => Multinomial("n", "probs"),
        NegativeBinomialFamily => NegativeBinomial("r", "p"),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_distribution_metadata_consistency() {
        // Verify that all distributions have consistent metadata
        for &kind in DistributionKind::all() {
            let param_names = kind.param_names();
            let param_count = kind.param_count();

            // Parameter count should match parameter names length
            // (except for variable-parameter distributions like Categorical)
            if param_count > 0 {
                assert_eq!(
                    param_names.len(),
                    param_count,
                    "Inconsistent metadata for {:?}: expected {} params, got {} names",
                    kind,
                    param_count,
                    param_names.len()
                );
            }

            // Discrete classification should be consistent
            assert_eq!(
                kind.is_discrete(),
                DistributionKind::discrete().contains(&kind),
                "Inconsistent discrete classification for {:?}",
                kind
            );
        }
    }

    #[test]
    fn test_family_trait_consistency() {
        // Test a few key distributions to ensure Family trait matches DistributionKind
        assert_eq!(NormalFamily::KIND, DistributionKind::Normal);
        assert_eq!(NormalFamily::PARAM_COUNT, 2);
        assert_eq!(NormalFamily::PARAM_NAMES, &["mean", "std"]);
        assert!(!NormalFamily::IS_DISCRETE);

        assert_eq!(BernoulliFamily::KIND, DistributionKind::Bernoulli);
        assert_eq!(BernoulliFamily::PARAM_COUNT, 1);
        assert_eq!(BernoulliFamily::PARAM_NAMES, &["p"]);
        assert!(BernoulliFamily::IS_DISCRETE);
    }

    #[test]
    fn test_generated_arrays() {
        // Test that generated arrays contain the expected distributions
        let all = DistributionKind::all();
        let continuous = DistributionKind::continuous();
        let discrete = DistributionKind::discrete();

        // All arrays should contain only unique elements
        assert_eq!(all.len(), 23); // Total number of distributions

        // Continuous + discrete should equal all
        assert_eq!(continuous.len() + discrete.len(), all.len());

        // No overlap between continuous and discrete
        for &cont in continuous {
            assert!(!cont.is_discrete());
            assert!(!discrete.contains(&cont));
        }

        for &disc in discrete {
            assert!(disc.is_discrete());
            assert!(!continuous.contains(&disc));
        }
    }

    #[test]
    fn test_exhaustive_matching() {
        // This test ensures that adding a new distribution will cause a compile error
        // until it's handled in all match statements
        for &kind in DistributionKind::all() {
            let _description = match kind {
                DistributionKind::Normal => "Gaussian distribution",
                DistributionKind::Gamma => "Gamma distribution",
                DistributionKind::Beta => "Beta distribution",
                DistributionKind::Exponential => "Exponential distribution",
                DistributionKind::Uniform => "Uniform distribution",
                DistributionKind::StudentT => "Student's t-distribution",
                DistributionKind::Lognormal => "Log-normal distribution",
                DistributionKind::Laplace => "Laplace distribution",
                DistributionKind::Cauchy => "Cauchy distribution",
                DistributionKind::HalfCauchy => "Half-Cauchy distribution",
                DistributionKind::ChiSquare => "Chi-squared distribution",
                DistributionKind::FDistribution => "F-distribution",
                DistributionKind::InverseGamma => "Inverse Gamma distribution",
                DistributionKind::Logistic => "Logistic distribution",
                DistributionKind::Weibull => "Weibull distribution",
                DistributionKind::Bernoulli => "Bernoulli distribution",
                DistributionKind::Binomial => "Binomial distribution",
                DistributionKind::Poisson => "Poisson distribution",
                DistributionKind::Categorical => "Categorical distribution",
                DistributionKind::DiscreteUniform => "Discrete uniform distribution",
                DistributionKind::Geometric => "Geometric distribution",
                DistributionKind::Multinomial => "Multinomial distribution",
                DistributionKind::NegativeBinomial => "Negative binomial distribution",
            };
        }
    }
}
