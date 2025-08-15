//! Memory management for automatic differentiation.
//!
//! This module provides high-performance memory pooling for Value temporaries,
//! inspired by game development frame allocators and HFT lock-free pools.
//!
//! # Design Philosophy
//!
//! Following "Simple Made Easy" principles:
//! - **Simple**: Arena has ONE job - fast temporary allocation
//! - **Not Complected**: Memory management separate from autodiff logic
//! - **Deep Module**: Complex pooling hidden behind simple API
//!
//! # Architecture
//!
//! Thread-local arena allocator with:
//! - Zero overhead for Immediate values (stay on stack)
//! - Bump allocation for Node values (O(1) allocation)
//! - Bulk deallocation after gradient computation (O(1) reset)
//! - Generation tracking to catch use-after-reset bugs

pub mod arena;
pub mod value_pool;

pub use arena::{ArenaScope, ValueArena};
pub use value_pool::{PoolScope, PooledValue, ValuePool};
