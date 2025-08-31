//! Zero-allocation address system for Aleator probabilistic programming.
//!
//! This crate provides an efficient parameter addressing system with string
//! interning to eliminate allocation overhead in hot paths while maintaining
//! a simple API.
//!
//! ## Core Features
//!
//! - **`Address`**: Zero-allocation parameter identification
//! - **`auto()`**: Compile-time unique addresses with zero runtime cost
//! - **`auto_indexed()`**: Compile-time base with runtime indexing
//! - **String interning**: Efficient reuse of string addresses
//!
//! ## Design Principles
//!
//! This crate focuses exclusively on efficient parameter addressing, using
//! string interning and compile-time techniques to achieve near-zero overhead
//! for parameter identification in probabilistic models.

pub mod address;

// Re-export core types at the crate root
pub use address::{Address, AddressId, IntoAddress, auto, auto_indexed};

// Re-export interning utilities
pub use address::{clear_intern_pool, get_address_string, intern_stats, intern_string, register_static_address};

/// Prelude for common imports.
pub mod prelude {
    pub use crate::{Address, IntoAddress, auto, auto_indexed};
}
