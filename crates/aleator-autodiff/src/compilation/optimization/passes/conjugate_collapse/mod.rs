//! Everything about conjugate prior-posterior collapse.
//!
//! This module contains all logic related to detecting and collapsing
//! conjugate prior-likelihood pairs into analytical posteriors.

mod patterns;
mod transforms;

pub use patterns::ConjugateCollapsePass;
