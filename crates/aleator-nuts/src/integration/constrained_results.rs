//! Results wrapper that handles constrained/unconstrained parameter transformation.
//!
//! NUTS internally works in unconstrained space for numerical stability,
//! but users expect samples in constrained space. This module provides
//! a wrapper that automatically handles the transformation.

use super::NUTSAutodiffAdapter;
use crate::trajectory::sampler::{NutsDiagnostics, NutsSampleInfo, NutsSamplingResults};
use aleator_autodiff::GradientContext;
use aleator_core::Program;
use aleator_linalg::ParameterVector;

/// Sampling results with automatic constraint transformation.
///
/// This wrapper ensures that samples are returned in the appropriate space
/// (constrained by default) while maintaining access to unconstrained samples
/// when needed for diagnostic purposes.
pub struct ConstrainedSamplingResults<P: Program<GradientContext> + Clone + Send + Sync + 'static> {
    /// The raw results in unconstrained space
    raw_results: NutsSamplingResults,
    /// The adapter with constraint information
    adapter: NUTSAutodiffAdapter<P>,
}

impl<P: Program<GradientContext> + Clone + Send + Sync + 'static> ConstrainedSamplingResults<P> {
    /// Create a new constrained results wrapper.
    pub fn new(raw_results: NutsSamplingResults, adapter: NUTSAutodiffAdapter<P>) -> Self {
        Self { raw_results, adapter }
    }

    /// Get samples in constrained space (the default and expected behavior).
    ///
    /// These are the actual parameter values in the model's natural space.
    pub fn samples(&self) -> Vec<ParameterVector> {
        self.adapter.transform_to_constrained(&self.raw_results.samples)
    }

    /// Get samples in unconstrained space (for diagnostic purposes).
    ///
    /// These are the raw samples from NUTS in the transformed space.
    pub fn unconstrained_samples(&self) -> &[ParameterVector] {
        &self.raw_results.samples
    }

    /// Get sample information (tree depth, divergences, etc.).
    pub fn sample_info(&self) -> &[NutsSampleInfo] {
        &self.raw_results.sample_info
    }

    /// Get the final adapted step size.
    pub fn final_step_size(&self) -> f64 {
        self.raw_results.final_step_size
    }

    /// Get sampling diagnostics.
    pub fn diagnostics(&self) -> &NutsDiagnostics {
        &self.raw_results.diagnostics
    }

    /// Get the number of samples.
    pub fn num_samples(&self) -> usize {
        self.raw_results.samples.len()
    }

    /// Convert to raw unconstrained results (consumes self).
    pub fn into_raw(self) -> NutsSamplingResults {
        self.raw_results
    }

    /// Get a reference to the raw results.
    pub fn raw(&self) -> &NutsSamplingResults {
        &self.raw_results
    }
}
