//! Float-constrained mathematical foundation for probabilistic programming.
//!
//! This crate implements the complete R/I/P/G mathematical framework from the
//! semantic requirements document:
//!
//! - **R**: `Name → Float` - Persistent randomness mapping
//! - **I**: `Name ⇀ Float` - Interventions mapping (partial function)
//! - **P**: `(R, I) → ℝ` - Probability density function
//! - **G**: `(R, I, Name) → ℝ` - Gradient mapping (optional)
//!
//! # Design Philosophy
//!
//! ## Float-Only Values
//! By constraining all values to float types (f32, f64), we eliminate type
//! erasure complexity while maintaining full mathematical expressiveness.
//! Even discrete outcomes work naturally as floats.
//!
//! ## Dual-Access Pattern
//! Values are accessible by both semantic name (for mathematical operations)
//! and address (for performance-critical MCMC replay), enabling both
//! correctness and efficiency.
//!
//! ## Compositional Architecture
//! Core functionality is implemented through focused traits and modules,
//! with extension traits providing advanced capabilities without cluttering
//! the basic interface.
//!
//! # Quick Start
//!
//! ```rust
//! use aleator_model::{StandardContext, Context};
//! use aleator_distributions::Normal;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let mut ctx = StandardContext::no_gradients();
//!
//! // Sample from distributions
//! let x = ctx.sample_named("x", &Normal::new(0.0, 1.0))?;
//!
//! // Observe data
//! ctx.observe(&Normal::new(x, 0.5), 1.2)?;
//!
//! // Get log probability
//! println!("Log probability: {}", ctx.log_probability());
//! # Ok(())
//! # }
//! ```

// Core modules organized by mathematical concepts
pub mod context;
pub mod error;
pub mod macros;
pub mod program;

// Re-export core types for ergonomic API
pub use context::{
    CompactContext,     // f32 without gradients
    Context,            // Core trait
    ExecutionContext,   // Main implementation
    GradientCapability, // Gradient abstraction
    Gradients,          // Gradient extension trait
    Interventional,     // Counterfactual extension trait
    Interventions,      // I mapping storage
    NoGradients,        // No-gradient implementation
    Randomness,         // R mapping storage
    StandardContext,    // f64 without gradients
};
pub use error::ContextError;
pub use program::Program;
