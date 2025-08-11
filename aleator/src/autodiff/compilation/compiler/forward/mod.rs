//! Forward pass compilation modules.
//!
//! This module contains all the specialized instruction handlers for
//! forward pass compilation, organized by instruction category.

pub mod arithmetic;
pub mod codegen_utils;
pub mod distributions;
pub mod functions;
pub mod memory;
pub mod special;
pub mod sufficient_stats;

// Re-export the main compilation items for convenient access
pub use arithmetic::{compile_arithmetic_instruction, is_arithmetic_instruction};
pub use distributions::{compile_distribution_instruction, is_distribution_instruction};
pub use functions::{compile_function_instruction, is_function_instruction};
pub use memory::{compile_memory_instruction, is_memory_instruction};
pub use special::{compile_special_instruction, is_special_instruction};
pub use sufficient_stats::{compile_sufficient_stats_instruction, is_sufficient_stats_instruction};
