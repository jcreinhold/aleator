//! NUTS sampler integration for automatic differentiation.
//!
//! This module provides complete integration with the NUTS sampler,
//! including adapters and bridge code for seamless gradient computation.

pub mod adapter;
pub mod bridge;
pub mod program_recorder;

// Re-export main NUTS integration types
pub use adapter::{InvisibleAutodiffAdapter, NUTSAutodiffAdapter};
pub use bridge::{NUTSAdapter, create_nuts_adapter_from_lazy_program};
pub use program_recorder::{record_program_to_graph, record_program_to_trace, record_program_with_dimension};
