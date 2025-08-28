//! Core types for the intermediate representation.
//!
//! This module defines the fundamental types used throughout the IR,
//! including node identifiers, constraints, operations, and distributions.

use std::fmt;

/// Unique identifier for nodes in the computation graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExprId(pub usize);

impl fmt::Display for ExprId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Node({})", self.0)
    }
}

/// Constraint types for parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Constraint {
    /// No constraint - parameter lives in ℝ
    Unconstrained,
    /// Positive constraint - parameter lives in (0, ∞)
    /// Applied via exp transform: τ = exp(u)
    Positive,
    /// Unit interval constraint - parameter lives in (0, 1)
    /// Applied via sigmoid transform: p = 1/(1 + exp(-u))
    UnitInterval,
}
