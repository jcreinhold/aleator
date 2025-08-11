//! Backward pass (gradient) compilation modules.
//!
//! This module contains all the specialized gradient computation handlers
//! for backward pass compilation, organized by instruction category.

pub mod arithmetic_grad;
pub mod distributions_grad;
pub mod forward_values;
pub mod functions_grad;
pub mod special_grad;
pub mod sufficient_stats_grad;

// Re-export the main gradient compilation items for convenient access
pub use arithmetic_grad::{compile_arithmetic_gradient, is_arithmetic_gradient_instruction};
pub use distributions_grad::{compile_distribution_gradient, is_distribution_gradient_instruction};
pub use forward_values::compute_and_store_forward_values;
pub use functions_grad::{compile_function_gradient, is_function_gradient_instruction};
pub use special_grad::{compile_special_gradient, is_special_gradient_instruction};
pub use sufficient_stats_grad::{compile_sufficient_stats_gradient, is_sufficient_stats_gradient_instruction};
