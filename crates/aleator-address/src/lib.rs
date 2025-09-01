//! Internal addressing system for Aleator.
//!
//! This crate is an implementation detail. Users interact with parameters
//! by name through the Context API, never with addresses directly.
//!
//! ## Design Philosophy
//!
//! Addresses provide deterministic execution tracking for inference algorithms,
//! while parameter names provide intuitive result access for users. These are
//! separate concerns:
//!
//! - **Names**: Human-readable identifiers for result retrieval
//! - **Addresses**: Deterministic execution tracking for MCMC replay
//!
//! Users should NEVER see or manipulate addresses directly. All parameter
//! access should be through names via the Context trait methods.

#![doc(hidden)] // Hide from public docs

mod address;

// Internal API - only for use by aleator crates
// These are pub so other aleator crates can use them, but doc(hidden)
// prevents them from appearing in public documentation
#[doc(hidden)]
pub use address::{Address, AddressCounter, SiteType};
