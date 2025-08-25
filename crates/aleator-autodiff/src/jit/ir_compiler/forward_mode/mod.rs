//! Forward-mode automatic differentiation implementation.
//!
//! This module implements forward-mode AD, which computes directional derivatives
//! by propagating them forward through the computation graph. Unlike reverse mode
//! which computes all gradients in one pass, forward mode requires one pass per
//! parameter.
//!
//! # Design Rationale
//!
//! We chose a modular design that separates concerns:
//! - `directional`: Computes single directional derivatives
//! - `full_gradient`: Orchestrates multiple directional computations
//! - `constraints`: Handles parameter constraint transformations
//!
//! This separation allows us to test each component independently and makes
//! the constraint handling explicit, avoiding the bugs that plagued earlier
//! attempts where constraints were ignored.

mod constraints;
mod directional;
mod full_gradient;

pub use full_gradient::emit_forward_mode_full_gradient;
