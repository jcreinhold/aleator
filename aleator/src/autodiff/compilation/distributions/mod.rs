//! Distribution-specific Cranelift IR generation.
//!
//! ## Design Philosophy
//!
//! Following "Simple Made Easy" principles, each distribution is implemented
//! as a separate module with a consistent interface. This approach:
//!
//! - **Separates concerns**: Each distribution handles only its own math
//! - **Enables composition**: Distributions can be combined without interdependencies  
//! - **Simplifies testing**: Each distribution can be tested in isolation
//! - **Reduces complexity**: No giant switch statements or method monoliths
//!
//! ## Module Organization
//!
//! Each distribution module provides:
//! - `compile_log_prob(builder, x, params) -> Result<Value, AutodiffError>`
//! - Parameter validation and error handling
//! - Mathematical implementation using Cranelift IR primitives
//!
//! ## Performance Considerations
//!
//! All implementations use only basic Cranelift primitives (add, mul, etc.) to avoid
//! complex transcendental function dependencies. Some distributions use approximations
//! for mathematical functions like `log` and `exp` when exact implementation would
//! require external library calls.

pub mod bernoulli;
pub mod beta;
pub mod gamma;
pub mod math_utils;
pub mod normal;
pub mod uniform;
