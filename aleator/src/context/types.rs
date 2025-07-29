//! Common types used across the context module.

use crate::address::Address;

/// A single sample site in the execution trace.
///
/// Represents either a sampled parameter or an observed data point.
#[derive(Clone, Debug)]
pub struct SampleSite {
    /// The address of this sample site.
    pub address: Address,

    /// The sampled or observed value.
    pub value: f64,

    /// Log probability of the value under its distribution.
    pub log_prob: f64,

    /// Name of the distribution type.
    /// Uses `&'static str` to eliminate ~200ns string allocation overhead per sample.
    pub distribution_type: &'static str,

    /// Whether this site was observed (vs sampled).
    pub is_observed: bool,
}

/// Delta object for transaction-based trace modifications in MCMC proposals.
///
/// This structure captures the minimal state needed to rollback a parameter change,
/// enabling O(1) in-place modifications instead of O(N) trace cloning.
///
/// # Why This Design
/// MCMC proposal evaluation requires changing one parameter, evaluating the program,
/// then either keeping or discarding the change. The delta approach modifies the
/// original trace in-place and can rollback if needed.
#[derive(Debug, Clone)]
pub struct ProposalDelta {
    /// Address of the parameter being modified
    pub address: Address,
    /// Original parameter value before proposal
    pub old_value: f64,
    /// Original log probability of the parameter before proposal
    pub old_log_prob: f64,
    /// Total log probability of the trace before proposal
    pub old_total_log_prob: f64,
}
