//! Integration adapters for NUTS and Python bindings.
//!
//! This module contains the essential adapters needed to connect
//! the graph-based autodiff to external components.

pub mod lazy_program_converter;
pub mod nuts_adapter;
pub mod program_recorder;
pub mod python_bridge;

// Core exports for NUTS
pub use program_recorder::{TracingContext, record_program_to_graph, record_program_with_dimension};

// Keep these for potential Python binding needs
pub use lazy_program_converter::LazyProgramConverter;
pub use nuts_adapter::{NUTSAdapter, create_nuts_adapter_from_lazy_program};
pub use python_bridge::{LazyProgramToGraph, PythonOperation};

// Compatibility alias
pub use record_program_to_graph as record_program_to_trace;
