//! Minimal addressing system for Aleator probabilistic programming.
//!
//! This crate provides a simple, efficient way to identify parameters in
//! probabilistic models with automatic loop handling.
//!
//! ## Usage
//!
//! ```rust,ignore
//! use aleator_address::{Address, here};
//!
//! // Automatic addresses with execution counting
//! let x = here(); // Unique address for this call site
//!
//! // Loops are handled automatically!
//! for i in 0..100 {
//!     let addr = here(); // Unique address per iteration
//! }
//!
//! // Convert from strings and tuples when needed
//! let theta: Address = "theta".into();
//! let param: Address = ("param", 42).into();
//! ```

mod address;

// Minimal public API - only what users need
pub use address::{Address, here};
