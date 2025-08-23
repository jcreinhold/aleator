//! Reverse-mode automatic differentiation.
//!
//! # Why Reverse Mode
//!
//! We chose reverse mode for NUTS sampling because it computes gradients of a 
//! scalar log-probability with respect to many parameters in a single backward
//! pass. Forward mode would require one pass per parameter, making it O(n)
//! times slower for n parameters.
//!
//! # Design Decisions
//!
//! We accumulate gradients in a HashMap rather than pre-allocating arrays
//! because computation graphs often have sparse connectivity. This trades
//! minor allocation overhead for avoiding large zero-filled arrays and
//! simplifies handling of dynamic graph structures.
//!
//! # When to Use
//!
//! - MCMC sampling (many parameters → scalar log-probability)
//! - Maximum likelihood estimation (many parameters → scalar likelihood)
//! - Neural network training (many weights → scalar loss)

pub mod accumulate;
pub mod backward_pass;
pub mod forward_pass;
pub mod observations;
pub mod samples;

// Re-export the main functions for easy access
pub use accumulate::{accumulate_gradient, emit_chain_rule_product};
pub use backward_pass::emit_backward_pass;
pub use forward_pass::emit_operation;
pub use observations::*;
pub use samples::*;
