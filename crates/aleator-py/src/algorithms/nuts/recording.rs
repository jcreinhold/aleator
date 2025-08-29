//! NUTS recording context for symbolic model execution.
//!
//! This module provides a Rust-side recording system that captures
//! model operations during the callback phase, then converts them
//! to `LazyProgram` format for JIT compilation.

use crate::internal::lazy_program::{DistSpec, LazyProgram, Operation};
use fxhash::FxHashMap;

/// Context for recording NUTS model operations during callback execution.
pub struct NUTSRecordingContext {
    /// Recorded sampling and observation operations
    operations: Vec<Operation>,

    /// Current parameter index counter
    param_counter: usize,

    /// Mapping from parameter names to indices for deduplication
    param_names: FxHashMap<String, usize>,
}

impl NUTSRecordingContext {
    /// Create a new recording context
    pub fn new() -> Self {
        Self {
            operations: Vec::new(),
            param_counter: 0,
            param_names: FxHashMap::default(),
        }
    }

    /// Record a sampling operation and return symbolic parameter
    #[allow(clippy::arithmetic_side_effects)] // Allow arithmetic side effects for parameter index incrementing
    pub fn record_sample(&mut self, name: &str, dist_spec: DistSpec) -> SymbolicParameter {
        // Check for duplicate parameter names
        if let Some(&existing_idx) = self.param_names.get(name) {
            return SymbolicParameter::new(name, existing_idx);
        }

        let param_idx = self.param_counter;
        self.param_counter += 1;
        self.param_names.insert(name.to_string(), param_idx);

        self.operations.push(Operation::Sample {
            name: name.to_string(),
            distribution: dist_spec,
            param_idx,
        });

        SymbolicParameter::new(name, param_idx)
    }

    /// Record an observation operation
    pub fn record_observe(&mut self, name: &str, dist_spec: DistSpec, value: f64) {
        self.operations.push(Operation::Observe {
            name: name.to_string(),
            distribution: dist_spec,
            value,
        });
    }

    /// Convert recorded operations to `LazyProgram`
    pub fn into_lazy_program(self) -> LazyProgram {
        LazyProgram::new(self.operations, self.param_counter)
    }
}

impl Default for NUTSRecordingContext {
    fn default() -> Self {
        Self::new()
    }
}

/// Represents a symbolic parameter during NUTS recording
#[derive(Clone, Debug)]
pub struct SymbolicParameter {
    name: String,
    index: usize,
}

impl SymbolicParameter {
    /// Create a new symbolic parameter
    pub fn new(name: &str, index: usize) -> Self {
        Self {
            name: name.to_string(),
            index,
        }
    }

    /// Get parameter name
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Get parameter index
    pub fn index(&self) -> usize {
        self.index
    }
}
