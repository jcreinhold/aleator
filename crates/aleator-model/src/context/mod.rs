//! Execution context for probabilistic programming with counterfactual inference.
//!
//! This module implements the complete mathematical foundation described in the
//! semantic requirements document. It provides a practical realization of the
//! R/I/P/G framework that enables both standard probabilistic programming and
//! advanced causal reasoning with Pearl's do-operator.
//!
//! # Mathematical Foundation
//!
//! The execution context maintains four fundamental mappings that correspond
//! directly to the mathematical framework:
//!
//! - **R**: `Name → Float` - Persistent randomness mapping
//! - **I**: `Name ⇀ Float` - Interventions mapping (partial function)
//! - **P**: `(R, I) → ℝ` - Probability density function
//! - **G**: `(R, I, Name) → ℝ` - Gradient mapping (optional)
//!
//! These mappings satisfy five crucial properties that ensure mathematical
//! correctness for both probabilistic inference and counterfactual reasoning.
//!
//! # Design Philosophy
//!
//! This implementation embraces three key design principles:
//!
//! ## Float-Only Values
//! All random variables are constrained to float types (f64 specifically), eliminating
//! the complexity of type erasure while maintaining full expressiveness. Even
//! discrete outcomes work naturally: booleans as 0.0/1.0, categorical as indices.
//!
//! ## Dual-Access Pattern
//! Values are accessible both by semantic name (for mathematical operations)
//! and by address (for performance-critical MCMC replay). This enables both
//! correctness and efficiency without compromise.
//!
//! ## Compositional Architecture
//! The functionality is split across focused modules, each implementing one
//! aspect of the mathematical framework. Extension traits provide advanced
//! capabilities without cluttering the core interface.
//!
//! # Architecture Overview
//!
//! ```text
//! ┌─────────────────┐    ┌─────────────────┐
//! │    Context      │    │ GradientCap.    │
//! │   (Core Trait)  │    │   (Optional)    │
//! └─────┬───────────┘    └─────────┬───────┘
//!       │                          │
//!       ▼                          ▼
//! ┌─────────────────────────────────────────┐
//! │           ExecutionContext              │
//! │  ┌─────────────┐  ┌─────────────────┐   │
//! │  │ Randomness  │  │  Interventions  │   │
//! │  │     (R)     │  │       (I)       │   │
//! │  └─────────────┘  └─────────────────┘   │
//! │  ┌─────────────────────────────────────┐│
//! │  │     Address System (Performance)    ││
//! │  └─────────────────────────────────────┘│
//! └─────────────────────────────────────────┘
//!           ▲                    ▲
//!           │                    │
//! ┌─────────────────┐  ┌─────────────────┐
//! │ Interventional  │  │   Gradients     │
//! │ (Extension)     │  │ (Extension)     │
//! └─────────────────┘  └─────────────────┘
//! ```
//!
//! # Usage Patterns
//!
//! ## Basic Probabilistic Programming
//!
//! ```rust
//! use aleator_model::context::{StandardContext, Context};
//! use aleator_distributions::Normal;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let mut ctx = StandardContext::no_gradients();
//!
//! // Sample from prior
//! let mu = ctx.sample_named("mu", &Normal::new(0.0, 1.0))?;
//! let sigma = ctx.sample_named("sigma", &Normal::new(1.0, 0.5))?;
//!
//! // Observe data
//! ctx.observe(&Normal::new(mu, sigma), 2.3)?;
//! ctx.observe(&Normal::new(mu, sigma), 1.8)?;
//!
//! // Get log probability
//! let log_prob = ctx.log_probability();
//! println!("Log probability: {}", log_prob);
//! # Ok(())
//! # }
//! ```
//!
//! ## Counterfactual Reasoning
//!
//! ```rust
//! use aleator_model::context::{StandardContext, Context, Interventional};
//! use aleator_distributions::Bernoulli;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let mut ctx = StandardContext::no_gradients();
//!
//! // Factual world: treatment affects outcome
//! let treatment = ctx.sample_named("treatment", &Bernoulli::new(0.5))?;
//! let outcome_prob = if treatment > 0.5 { 0.8 } else { 0.3 };
//! let outcome = ctx.sample_named("outcome", &Bernoulli::new(outcome_prob))?;
//!
//! // Counterfactual: what if no treatment?
//! let mut cf_ctx = ctx.fork_counterfactual();
//! cf_ctx.intervene("treatment", 0.0); // do(treatment = false)
//!
//! // Query counterfactual outcome...
//! # Ok(())
//! # }
//! ```
//!
//! ## Gradient-Based Inference
//!
//! ```rust
//! use aleator_model::context::{ExecutionContext, Context, Gradients};
//! // Note: Actual gradient implementation would go here
//! // This example shows the interface structure
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! // Create context with gradient capability
//! // let mut ctx = ExecutionContext::with_gradients(SomeGradientImpl::new());
//! //
//! // // Sample continuous variables
//! // let theta = ctx.sample_named("theta", &Normal::new(0.0, 1.0))?;
//! //
//! // // Get gradient for NUTS or VI
//! // let grad = ctx.gradient("theta");
//! # Ok(())
//! # }
//! ```
//!
//! # Module Organization
//!
//! - [`traits`]: Core trait definitions (`Context`, `GradientCapability`)
//! - [`storage`]: R and I mapping implementations (`Randomness`, `Interventions`)
//! - [`gradient`]: Gradient capability implementations (`NoGradients`)
//! - [`execution`]: Main context implementation (`ExecutionContext`)
//! - [`extensions`]: Extension traits (`Interventional`, `Gradients`)
//!
//! # Performance Characteristics
//!
//! The implementation is designed for high-performance inference:
//!
//! - **Zero-cost gradients**: When disabled, gradient infrastructure has no runtime overhead
//! - **Efficient replay**: Address-based storage enables fast MCMC chain execution
//! - **Cache-friendly**: Data structures optimized for common access patterns
//! - **Minimal allocations**: Float-only values avoid boxing and dynamic dispatch
//!
//! # Mathematical Correctness
//!
//! The implementation satisfies all five properties from the semantic requirements:
//!
//! 1. **Randomness Persistence**: R(name) remains fixed once sampled
//! 2. **Intervention Priority**: I(name) overrides R(name) when present
//! 3. **Probability Factorization**: P accumulates correctly across operations
//! 4. **Gradient Computability**: G(R, I, name) available for continuous variables
//! 5. **Counterfactual Consistency**: Fork preserves R while resetting I and P

pub mod execution;
pub mod extensions;
pub mod gradient;
pub mod storage;
pub mod traits;

// Re-export core types for ergonomic API
pub use execution::ExecutionContext;
pub use extensions::{Gradients, Interventional};
pub use gradient::NoGradients;
pub use storage::{Interventions, Randomness};
pub use traits::{Context, GradientCapability};

#[cfg(test)]
mod tests {
    use super::*;
    use aleator_distributions::{Bernoulli, Normal};

    #[test]
    fn test_basic_sampling() -> Result<(), Box<dyn std::error::Error>> {
        let mut ctx = ExecutionContext::<NoGradients>::default();

        // Sample a value
        let value = ctx.sample_named("test", &Normal::new(0.0, 1.0))?;

        // Should be able to retrieve the same value
        assert_eq!(ctx.get_value("test"), Some(value));

        // Log probability should be non-zero
        assert!(ctx.log_probability().is_finite());

        Ok(())
    }

    #[test]
    fn test_randomness_persistence() -> Result<(), Box<dyn std::error::Error>> {
        let mut ctx = ExecutionContext::<NoGradients>::default();

        // Sample twice with the same name - should get the same value
        let value1 = ctx.sample_named("persistent", &Normal::new(0.0, 1.0))?;
        let value2 = ctx.sample_named("persistent", &Normal::new(10.0, 2.0))?; // Different dist, same name

        #[allow(clippy::float_cmp)] // Exact equality required for persistence property verification
        {
            assert_eq!(value1, value2);
        }

        Ok(())
    }

    #[test]
    fn test_intervention_priority() -> Result<(), Box<dyn std::error::Error>> {
        let mut ctx = ExecutionContext::<NoGradients>::default();

        // First, sample naturally
        let _natural = ctx.sample_named("var", &Normal::new(0.0, 1.0))?;

        // Then intervene
        ctx.intervene("var", 42.0);

        // Should get intervened value, not natural one
        assert_eq!(ctx.get_value("var"), Some(42.0));

        Ok(())
    }

    #[test]
    fn test_counterfactual_forking() -> Result<(), Box<dyn std::error::Error>> {
        let mut ctx = ExecutionContext::<NoGradients>::default();

        // Sample in original context
        let original_value = ctx.sample_named("shared", &Normal::new(0.0, 1.0))?;

        // Fork for counterfactual
        let cf_ctx = ctx.fork_counterfactual();

        // Should preserve randomness
        assert_eq!(cf_ctx.get_value("shared"), Some(original_value));

        // Should reset probability
        #[allow(clippy::float_cmp)] // Exact zero check required for probability reset verification
        {
            assert_eq!(cf_ctx.log_probability(), 0.0);
        }

        Ok(())
    }

    #[test]
    fn test_observation_updates_probability() -> Result<(), Box<dyn std::error::Error>> {
        let mut ctx = ExecutionContext::<NoGradients>::default();

        let prob_before = ctx.log_probability();

        // Observe some data
        ctx.observe(&Normal::new(0.0, 1.0), 1.5)?;

        let prob_after = ctx.log_probability();

        // Probability should have changed
        #[allow(clippy::float_cmp)] // Need to verify probability changed from initial state
        {
            assert_ne!(prob_before, prob_after);
        }
        assert!(prob_after.is_finite());

        Ok(())
    }

    #[test]
    fn test_discrete_as_floats() -> Result<(), Box<dyn std::error::Error>> {
        let mut ctx = ExecutionContext::<NoGradients>::default();

        // Sample boolean as float
        let coin = ctx.sample_named("coin", &Bernoulli::new(0.5))?;

        // Should be 0.0 or 1.0
        #[allow(clippy::float_cmp)] // Exact discrete values required for boolean outcome verification
        {
            assert!(coin == 0.0 || coin == 1.0);
        }

        Ok(())
    }
}
