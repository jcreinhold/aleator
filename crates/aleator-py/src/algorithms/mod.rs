//! Algorithm implementations
//!
//! Each algorithm is a complete vertical slice with no cross-dependencies.
//! This ensures clean separation of concerns and independent evolution.

pub mod metropolis_hastings;
pub mod nuts;
pub mod smc;
