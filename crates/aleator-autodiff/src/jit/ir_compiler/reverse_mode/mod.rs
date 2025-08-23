//! Reverse-mode automatic differentiation implementation.
//!
//! This module implements reverse-mode AD (also known as backpropagation) which
//! efficiently computes gradients when there are many parameters and few outputs.
//! This is the most common case in machine learning and statistical inference.
//!
//! # Algorithm
//!
//! Reverse-mode AD operates in two phases:
//! 1. **Forward Pass** (`forward_pass.rs`): Compute function values for all operations
//! 2. **Backward Pass** (`backward_pass.rs`): Propagate gradients backward through the graph
//!
//! # Module Organization
//!
//! - `forward_pass`: Value computation and IR generation for forward evaluation
//! - `backward_pass`: Gradient computation and IR generation for derivative calculation
//!
//! This organization mirrors the conceptual separation of the reverse-mode algorithm
//! while keeping both phases co-located for maintainability.

pub mod backward_pass;
pub mod forward_pass;

// Re-export the main functions for easy access
pub use backward_pass::emit_backward_pass;
pub use forward_pass::emit_operation;
