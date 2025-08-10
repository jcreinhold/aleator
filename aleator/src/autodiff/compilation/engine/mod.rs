//! Automatic differentiation engine using reverse-mode AD.
//!
//! This module implements the core automatic differentiation algorithm that
//! eliminates manual gradient implementation. It automatically computes gradients
//! via the chain rule, providing mathematical guarantees of correctness.
//!
//! ## Module Organization
//!
//! - `core.rs`: Main `AutoDiffEngine` implementation and backward pass logic
//! - `adjoint_storage.rs`: Gradient accumulation storage
//! - `gradient_math.rs`: Pure gradient computation formulas

mod adjoint_storage;
mod core;
pub mod gradient_math;

pub use self::core::AutoDiffEngine;
