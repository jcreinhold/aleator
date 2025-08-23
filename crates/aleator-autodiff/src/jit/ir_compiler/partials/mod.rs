//! Partial derivatives for automatic differentiation.
//!
//! # Why Share Partials Between Modes
//!
//! We extract partial derivatives into a shared module because the mathematics
//! is identical for both forward and reverse mode - only the propagation
//! direction differs. This design ensures mathematical consistency and eliminates
//! duplicate code that could diverge over time.
//!
//! # Design Trade-offs
//!
//! We prioritized mathematical correctness over minor performance gains from
//! mode-specific optimizations. The shared code improves cache utilization
//! and makes it impossible to fix gradient bugs in only one mode.
//!
//! # Module Structure
//!
//! This is a "deep module" - simple interface hiding mathematical complexity:
//! - Each function computes ∂f/∂x for one operation
//! - Returns partials in consistent order (documented per function)
//! - No mode-specific logic or state

pub mod continuous;
pub mod discrete;
pub mod operations;
pub mod transforms;
